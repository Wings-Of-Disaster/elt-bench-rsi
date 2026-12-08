"""Thin adapters around the pinned Tinker Cookbook renderer, rollout and trainer."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import chz
import tinker
from tinker_cookbook import model_info, renderers, tokenizer_utils
from tinker_cookbook.rl import train
from tinker_cookbook.rl.types import Env, EnvGroupBuilder, InitialObservationOverflow, RLDataset, RLDatasetBuilder, StepResult, StopReason

from .environment import ELTEnvironment, SYSTEM_PROMPT
from .experience import ExperienceSnapshot, ExperienceStore, reads, writes
from .task import load_fixture, load_official
from .warehouse import DuckDBWarehouse, warehouse_factory, check_warehouse_credentials
from .model_actions import decode_model_action, native_reply_id


def renderer_for_tool_protocol(model, requested=None):
    """Qwen3 tool-only default avoids spending the action budget on thinking."""
    if requested:
        return requested
    recommended = model_info.get_recommended_renderer_name(model)
    return 'qwen3_disable_thinking' if recommended == 'qwen3' else recommended


class TinkerELTEnv(Env):
    def __init__(self, core, renderer, trace_dir: str, context_tokens=32768,
                 experience_snapshot=None):
        self.core, self.renderer = core, renderer
        self.context_tokens = context_tokens
        self.trace_path = str(Path(trace_dir) / f"{core.task.name}-{uuid4().hex}.json")
        self.experience_snapshot = experience_snapshot or ExperienceSnapshot()
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT + self.experience_snapshot.prompt()},
                         {"role": "user", "content": json.dumps(core.initial())}]

    def observation(self):
        return self.renderer.build_generation_prompt(self.messages)

    async def initial_observation(self):
        observation = self.observation()
        if observation.length > self.context_tokens:
            return InitialObservationOverflow(0.0, {"stop/max_tokens": 1})
        return observation, self.renderer.get_stop_sequences()

    async def step(self, action, *, extra=None):
        message, termination = self.renderer.parse_response(action)
        self.messages.append(message)
        try:
            if extra and extra.get("stop_reason") == "length":
                raise ValueError("Response was truncated; provide shorter JSON")
            action_obj = decode_model_action(message)
        except (ValueError, TypeError):
            # Malformed actions consume the same step budget as valid tools.
            action_obj = {"tool": "invalid", "args": {}}
        result = await asyncio.to_thread(self.core.step, action_obj)
        reply = {"role": "user", "content": json.dumps(result.observation, default=str)}
        call_id = native_reply_id(message)
        if call_id is not None:
            reply.update(role="tool", tool_call_id=call_id)
        self.messages.append(reply)
        observation = self.observation()
        if not result.done and observation.length > self.context_tokens:
            result.done, result.reward = True, 0.0
            result.metrics["stop/context_overflow"] = 1
        self.core.dump(self.trace_path)
        return StepResult(reward=result.reward, episode_done=result.done,
                          next_observation=observation,
                          next_stop_condition=self.renderer.get_stop_sequences(), metrics=result.metrics)


class ELTGroup(EnvGroupBuilder):
    def __init__(self, task, model, renderer_name, destination, group_size, trace_dir, max_turns,
                 *, experience_store=None, experience_mode="off", experience_limit=6,
                 split="train"):
        self.task, self.model, self.renderer_name = task, model, renderer_name
        self.destination, self.group_size = destination, group_size
        self.trace_dir, self.max_turns = trace_dir, max_turns
        self.envs = []
        self.cleanup_failures = []
        self.experience_store, self.experience_mode = experience_store, experience_mode
        self.experience_limit, self.split = experience_limit, split
        reads(experience_mode)  # Validate modes before any rollout/API call.
        self.snapshot = ExperienceSnapshot()
        self.group_id, self.experience_committed = None, False

    async def make_envs(self):
        if self.envs:
            raise RuntimeError("Clean up the previous group before reusing its builder")
        # Cookbook evaluations shallow-copy group builders. Assign a fresh
        # list before the first await so evaluations never share live envs.
        self.envs = []
        self.group_id, self.experience_committed = uuid4().hex, False
        # Freeze ONCE, before any sibling starts. A later concurrent group's
        # commit cannot modify any existing member's prompt or context.
        self.snapshot = (await asyncio.to_thread(self.experience_store.snapshot, limit=self.experience_limit)
                         if self.split == "train" and self.experience_store and reads(self.experience_mode)
                         else ExperienceSnapshot())
        renderer = renderers.get_renderer(self.renderer_name, tokenizer_utils.get_tokenizer(self.model))
        factory = DuckDBWarehouse if self.destination == "duckdb" else warehouse_factory(self.destination)
        # Each group member owns an independent warehouse and extraction broker.
        try:
            for _ in range(self.group_size):
                core = await asyncio.to_thread(ELTEnvironment, self.task, factory, max_steps=self.max_turns)
                # Own the core before prompt construction can fail. Cleanup can
                # then retain and retry it even if the renderer never finishes.
                self.envs.append(SimpleNamespace(core=core))
                self.envs[-1] = TinkerELTEnv(core, renderer, self.trace_dir,
                                            experience_snapshot=self.snapshot)
        except Exception:
            # Initialization can fail halfway through a paid warehouse group.
            # Do not leave earlier members' schemas alive until process exit.
            await self.cleanup()
            raise
        return self.envs

    async def compute_group_rewards(self, trajectory_group, env_group):
        # Cookbook calls this only AFTER all trajectories have completed. Memory
        # changes no reward; unsuccessful/aborted cleanup never admits experience.
        admitted = 0
        if (self.split == "train" and self.experience_store and writes(self.experience_mode)
                and not self.experience_committed):
            # Cancellation cannot stop a verifier already running in a thread.
            # Its late certificate must not admit a limit-stopped trajectory.
            completed = [env.core for trajectory, env in zip(trajectory_group, env_group, strict=True)
                         if trajectory.stop_reason == StopReason.COMPLETED]
            admitted = await asyncio.to_thread(self.experience_store.commit_group,
                                               completed, self.group_id,
                                               split=self.split)
            self.experience_committed = True
        return [(0.0, {"experience/frozen_revision": self.snapshot.revision,
                        "experience/prompt_lessons": len(self.snapshot.lessons),
                        "experience/group_verified_admissions": admitted})
                for _ in trajectory_group]

    async def cleanup(self):
        owned = list(self.envs)
        results = await asyncio.gather(*(asyncio.to_thread(env.core.close) for env in owned), return_exceptions=True)
        self.envs = []
        self.cleanup_failures = []
        for env, result in zip(owned, results, strict=True):
            if isinstance(result, BaseException):
                self.envs.append(env)
                details = getattr(env.core, "cleanup_failures", None)
                self.cleanup_failures.extend(details or [{
                    "namespace": getattr(getattr(env.core, "warehouse", None), "namespace", "unknown"),
                    "error_type": type(result).__name__,
                }])
        if self.envs:
            names = ", ".join(item["namespace"] for item in self.cleanup_failures)
            raise RuntimeError("Warehouse cleanup incomplete: " + names) from None

    def logging_tags(self):
        return ["elt", self.destination, self.task.name]


class Dataset(RLDataset):
    def __init__(self, groups, batch_size):
        self.groups, self.batch_size = groups, batch_size

    def __len__(self):
        return (len(self.groups) + self.batch_size - 1) // self.batch_size

    def get_batch(self, index):
        return self.groups[index*self.batch_size:(index+1)*self.batch_size]


@chz.chz
class Builder(RLDatasetBuilder):
    fixture: str | None
    benchmark_root: str | None
    gold_root: str | None
    task_names: tuple[str, ...]
    heldout_tasks: tuple[str, ...]
    model: str
    renderer_name: str
    destination: str
    group_size: int
    batch_size: int
    trace_dir: str
    max_turns: int = 64
    experience_mode: str = "off"
    experience_path: str | None = None
    experience_limit: int = 6

    async def __call__(self):
        if set(self.task_names) & set(self.heldout_tasks):
            raise ValueError("Training and held-out official task IDs overlap")
        if self.fixture:
            if self.heldout_tasks:
                raise ValueError("Fixture diagnostics do not define official held-out tasks")
            if self.destination != "duckdb":
                raise ValueError("Fixture runs use DuckDB")
            tasks, heldout = [load_fixture(self.fixture)], []
        else:
            if self.destination not in ("snowflake", "motherduck"):
                raise ValueError("Official training requires a cloud warehouse destination")
            if not self.benchmark_root or not self.gold_root or not self.task_names:
                raise ValueError("Official training requires benchmark_root, gold_root and task_names")
            tasks = [load_official(self.benchmark_root, n, self.gold_root, destination=self.destination) for n in self.task_names]
            heldout = [load_official(self.benchmark_root, n, self.gold_root, destination=self.destination) for n in self.heldout_tasks]
        reads(self.experience_mode)
        store = (ExperienceStore(self.experience_path, [t.name for t in tasks],
                                 heldout_tasks=[t.name for t in heldout])
                 if self.experience_mode != "off" and self.experience_path else None)
        if self.experience_mode != "off" and store is None:
            raise ValueError("An experience path is required when experience is enabled")
        def dataset(items, split):
            return Dataset([ELTGroup(t, self.model, self.renderer_name, self.destination,
                                     self.group_size, self.trace_dir, self.max_turns,
                                     experience_store=store if split == "train" else None,
                                     experience_mode=self.experience_mode if split == "train" else "off",
                                     experience_limit=self.experience_limit, split=split)
                            for t in items], self.batch_size)
        print(json.dumps({"train_tasks": [t.name for t in tasks],
                          "heldout_tasks": [t.name for t in heldout],
                          "groups_per_pass": len(tasks), "group_size": self.group_size,
                          "fixture_diagnostic": bool(self.fixture)}))
        return dataset(tasks, "train"), dataset(heldout, "heldout") if heldout else None


def build_training_config(args):
    """Construct and validate the actual upstream configuration without API calls."""
    renderer_name = renderer_for_tool_protocol(args.model, args.renderer)
    builder = Builder(fixture=args.fixture, benchmark_root=args.benchmark_root,
                      gold_root=args.gold_root, task_names=tuple(args.tasks),
                      heldout_tasks=tuple(args.heldout_tasks), model=args.model,
                      renderer_name=renderer_name, destination=args.destination,
                      group_size=args.group_size, batch_size=args.batch_size,
                      trace_dir=str(Path(args.output).resolve() / "execution_traces"), max_turns=args.max_turns,
                      experience_mode=getattr(args, "experience_mode", "off"),
                      experience_path=str(Path(getattr(args, "experience_bank", None)
                                               or Path(args.output) / "experience_bank.json").resolve()),
                      experience_limit=getattr(args, "experience_limit", 6))
    return train.Config(model_name=args.model, recipe_name="elt_bench_rlvr",
                          renderer_name=renderer_name, dataset_builder=builder,
                          learning_rate=args.learning_rate, max_tokens=args.max_tokens,
                          log_path=str(Path(args.output).resolve()), max_steps=args.steps,
                          num_epochs=args.epochs, eval_every=1 if args.heldout_tasks else 0,
                          save_every=1, lora_rank=16, num_groups_to_log=args.batch_size,
                          rollout_json_export=True,
                          async_config=train.AsyncConfig(groups_per_batch=args.batch_size,
                                                         sampling_steps_ahead=0))


def check_credentials(destination):
    import os
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("Missing environment variable: TINKER_API_KEY")
    check_warehouse_credentials(destination)


async def run_training(args):
    check_credentials(args.destination)
    await train.main(build_training_config(args))


async def run_model_rollout(args):
    """Generate a real model trajectory with Cookbook's production rollout loop."""
    from tinker_cookbook.completers import TinkerTokenCompleter
    from tinker_cookbook.rl.rollouts import do_single_rollout
    check_credentials(args.destination)
    if args.fixture:
        task = load_fixture(args.fixture)
    else:
        if args.destination not in ("snowflake", "motherduck") or len(args.tasks) != 1:
            raise ValueError("Official model rollout requires one cloud warehouse task")
        task = load_official(args.benchmark_root, args.tasks[0], args.gold_root, destination=args.destination)
    renderer_name = renderer_for_tool_protocol(args.model, args.renderer)
    mode = getattr(args, "experience_mode", "off")
    store = (ExperienceStore(getattr(args, "experience_bank", None)
                             or Path(args.output) / "experience_bank.json", [task.name])
             if mode != "off" else None)
    group = ELTGroup(task, args.model, renderer_name, args.destination, 1,
                     str(Path(args.output).resolve() / "execution_traces"), args.max_turns,
                     experience_store=store, experience_mode=mode,
                     experience_limit=getattr(args, "experience_limit", 6))
    service = tinker.ServiceClient()
    sampler = await service.create_sampling_client(base_model=args.model)
    try:
        env = (await group.make_envs())[0]
        trajectory = await do_single_rollout(TinkerTokenCompleter(sampler, max_tokens=args.max_tokens), env)
        memory_results = await group.compute_group_rewards([trajectory], [env])
        summary = {"task": task.name, "official": task.metadata.get("official", False),
                   "destination": args.destination, "model": args.model,
                   "reward": sum(t.reward for t in trajectory.transitions),
                   "turns": len(trajectory.transitions), "stop_reason": trajectory.stop_reason,
                   "fresh_replay_verified": env.core.verified_submission,
                   "final_execution_metrics": (trajectory.transitions[-1].metrics
                                                if trajectory.transitions else {}),
                   "trace": env.trace_path,
                   "experience": memory_results[0][1]}
        Path(args.output).mkdir(parents=True, exist_ok=True)
        (Path(args.output) / "rollout_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary))
    finally:
        await group.cleanup()
