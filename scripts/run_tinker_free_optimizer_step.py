#!/usr/bin/env python3
"""One execution-reward RL update on the fixed free Tinker model.

Run with the pinned training environment, for example:
  python scripts/run_tinker_free_optimizer_step.py --execute --key-file /private/key

No network operation or credential-file read occurs on import or without
--execute. Each execution creates a new directory and never resumes training.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
RENDERER = "tml_v0"
ROOT = Path(__file__).resolve().parents[1]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def numeric_metrics(response: Any) -> dict[str, float]:
    # Never serialize an exception, HTTP request, headers, client or credentials.
    return {str(k): float(v) for k, v in (getattr(response, "metrics", None) or {}).items()
            if isinstance(v, (int, float)) and math.isfinite(v)}


class Evidence:
    def __init__(self, directory: Path, *, mode: str = "tinker_network"):
        self.directory, self.mode = directory, mode
        self.events: list[dict[str, Any]] = []
        self.pending: list[RecordedFuture] = []

    def write(self, name: str, value: Any) -> None:
        target = self.directory / name
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temporary.replace(target)

    def event(self, name: str, **fields: Any) -> None:
        row = {"at": now(), "event": name, **fields}
        self.events.append(row)
        with (self.directory / "api_events.jsonl").open("a") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def count(self, name: str) -> int:
        return sum(row["event"] == name for row in self.events)

    async def drain(self) -> None:
        # If forward/backward fails after optim_step was queued, collect its
        # existing future. Never issue a replacement optimizer request.
        await asyncio.gather(*(future.wait() for future in self.pending), return_exceptions=True)


class RecordedFuture:
    def __init__(self, future: Any, operation: str, evidence: Evidence, expected: type):
        self.future, self.operation, self.evidence = future, operation, evidence
        self.expected, self.call_id = expected, uuid4().hex
        self.task: asyncio.Task | None = None
        evidence.pending.append(self)
        evidence.event(operation + "_submitted", call_id=self.call_id)

    async def _consume(self):
        try:
            response = await self.future
            if not isinstance(response, self.expected):
                raise TypeError("Unexpected SDK response type")
        except BaseException as exc:
            fields = {"call_id": self.call_id, "error_type": type(exc).__name__}
            status = getattr(exc, "status_code", None)
            if isinstance(status, int):
                fields["http_status"] = status
            self.evidence.event(self.operation + "_failed", **fields)
            raise
        self.evidence.event(self.operation + "_acknowledged", call_id=self.call_id,
                            response_type=type(response).__name__, metrics=numeric_metrics(response))
        return response

    async def wait(self):
        if self.task is None:
            self.task = asyncio.create_task(self._consume())
        return await asyncio.shield(self.task)

    def __await__(self):
        return self.wait().__await__()


class RecordedTrainingClient:
    """The two methods Cookbook train_step needs; cap logical optimizer calls at one."""
    def __init__(self, client: Any, evidence: Evidence):
        self.client, self.evidence = client, evidence
        self.optimizer_calls_started = 0

    def forward_backward(self, data, **kwargs):
        import tinker
        return RecordedFuture(self.client.forward_backward(data, **kwargs), "forward_backward",
                              self.evidence, tinker.ForwardBackwardOutput)

    def optim_step(self, params):
        import tinker
        if self.optimizer_calls_started:
            raise RuntimeError("Only one optimizer call is permitted")
        self.optimizer_calls_started += 1
        self.evidence.event("optim_step_call_started")
        return RecordedFuture(self.client.optim_step(params), "optim_step",
                              self.evidence, tinker.OptimStepResponse)


def training_manifest(data) -> dict[str, Any]:
    import torch
    rows = []
    for datum in data:
        if any(not torch.isfinite(tensor.to_torch()).all()
               for tensor in datum.loss_fn_inputs.values()):
            raise ValueError("Training inputs contain nonfinite values")
        inputs = {name: tensor.to_torch().tolist()
                  for name, tensor in datum.loss_fn_inputs.items()}
        advantages = datum.loss_fn_inputs["advantages"].to_torch()
        rows.append({"sha256": digest({"input": datum.model_input.to_ints(), "loss": inputs}),
                     "input_tokens": datum.model_input.length,
                     "nonzero_advantage_tokens": int((advantages != 0).sum().item()),
                     "provenance_spans": len(datum.loss_fn_input_spans or [])})
    return {"datums": rows, "datum_count": len(rows),
            "input_tokens": sum(row["input_tokens"] for row in rows),
            "nonzero_advantage_tokens": sum(row["nonzero_advantage_tokens"] for row in rows)}


def accepted(evidence: Evidence, manifest: dict[str, Any], rewards: list[float]) -> bool:
    return (evidence.mode == "tinker_network" and len(set(rewards)) > 1
            and manifest["datum_count"] > 0 and manifest["nonzero_advantage_tokens"] > 0
            and evidence.count("forward_backward_submitted") == 1
            and evidence.count("forward_backward_acknowledged") == 1
            and evidence.count("optim_step_submitted") == 1
            and evidence.count("optim_step_acknowledged") == 1
            and evidence.count("optim_step_call_started") == 1
            and not any(row["event"].endswith("_failed") for row in evidence.events))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--execute", action="store_true", help="Explicitly enable network training")
    result.add_argument("--key-file", type=Path, help="Optional plain-text key file; never sourced")
    result.add_argument("--output-root", type=Path, default=ROOT / "artifacts/tinker_free_optimizer_step")
    result.add_argument("--fixture", type=Path, default=ROOT / "fixtures/orders.json")
    result.add_argument("--group-size", type=int, default=4)
    result.add_argument("--rollout-groups", type=int, default=1,
                        help="Bounded sampling groups; stop after first nonconstant-reward group")
    result.add_argument("--max-turns", type=int, default=16)
    result.add_argument("--max-tokens", type=int, default=2048)
    result.add_argument("--learning-rate", type=float, default=1e-5)
    return result


def check_arguments(args) -> None:
    if not (2 <= args.group_size <= 16 and 1 <= args.rollout_groups <= 8
            and 1 <= args.max_turns <= 128 and 1 <= args.max_tokens <= 8192
            and 0 < args.learning_rate <= 1e-3):
        raise ValueError("Invalid bounded sampling or learning-rate arguments")
    if not math.isfinite(args.learning_rate) or not args.fixture.is_file():
        raise ValueError("Missing fixture or nonfinite learning rate")


async def run(args, evidence: Evidence) -> dict[str, Any]:
    import tinker
    from elt_rlvr.tinker_recipe import build_training_config
    from tinker_cookbook.completers import TinkerTokenCompleter
    from tinker_cookbook.rl.data_processing import assemble_training_data, compute_advantages
    from tinker_cookbook.rl.rollouts import do_group_rollout
    from tinker_cookbook.rl.train import train_step

    config_args = SimpleNamespace(model=MODEL, renderer=RENDERER, fixture=str(args.fixture.resolve()),
        benchmark_root=None, gold_root=None, tasks=[], heldout_tasks=[], destination="duckdb",
        group_size=args.group_size, batch_size=1, max_turns=args.max_turns,
        max_tokens=args.max_tokens, learning_rate=args.learning_rate, steps=1, epochs=1,
        experience_mode="off", experience_bank=None, experience_limit=6,
        output=str(evidence.directory))
    config = build_training_config(config_args)
    if config.model_name != MODEL or not MODEL.endswith(":free") or config.max_steps != 1:
        raise RuntimeError("Fixed free-model configuration changed")
    # Deliberately do not call train.main: it auto-resumes and persists checkpoints.
    # The service default endpoint is used; no paid-model fallback exists.
    record = {"run_id": evidence.directory.name, "started_at": now(), "requested_model": MODEL,
              "evidence_mode": evidence.mode,
              "renderer": RENDERER, "configured_max_steps": 1, "num_substeps": 1,
              "fixture_diagnostic": True, "official_ELT_Bench_task": False,
              "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "persistent_checkpoints_requested": 0, "ephemeral_sampling_snapshots_requested": 0,
              "max_rollout_groups": args.rollout_groups, "group_size": args.group_size,
              "accepted": False, "status": "starting", "actual_optimizer_steps": 0}
    evidence.write("receipt.json", record)
    try:
        dataset, _ = await config.dataset_builder()
        group = dataset.get_batch(0)[0]
        with tinker.ServiceClient(display_name="elt-free-single-step-" + evidence.directory.name) as service:
            client = await service.create_lora_training_client(MODEL, rank=16)
            info = client.get_info()  # Cached SDK info, no extra network call.
            record["training_model_id"] = info.model_id
            record["server_model_name"] = info.model_data.model_name
            if info.model_data.model_name.split(":", 1)[0] != MODEL.split(":", 1)[0]:
                raise RuntimeError("Server returned a different base model")
            record["ephemeral_sampling_snapshots_requested"] = 1
            sampler = await client.save_weights_and_get_sampling_client(
                record_stability_info=True, kind="snapshot")
            policy = TinkerTokenCompleter(sampler, max_tokens=args.max_tokens,
                                          context_window=32768)
            record["status"] = "sampling"
            evidence.write("receipt.json", record)
            for attempt in range(args.rollout_groups):
                group.trace_dir = str(evidence.directory / f"execution_traces_{attempt}")
                trajectories = await do_group_rollout(group, policy,
                    strategy=config.effective_rollout_strategy(), termination=config.effective_termination())
                rewards = trajectories.get_total_rewards()
                advantages = compute_advantages([trajectories])
                rows = []
                for trajectory, reward in zip(trajectories.trajectories_G, rewards, strict=True):
                    rows.append({"reward": reward, "stop_reason": trajectory.stop_reason,
                        "transitions": [{"tokens": turn.ac.tokens, "logprobs": turn.ac.logprobs,
                            "sequence_id": turn.ac.sequence_id, "prompt_tokens": turn.ob.length,
                            "reward": turn.reward, "metrics": turn.metrics,
                            "episode_done": turn.episode_done} for turn in trajectory.transitions]})
                evidence.write(f"rollouts_{attempt}.json", {"source": "TinkerTokenCompleter",
                    "execution_rewards": rewards, "advantages": advantages[0].tolist(),
                    "trajectories": rows})
                record["last_rollout_group"] = attempt
                record["execution_rewards"] = rewards
                if not bool(advantages[0].ne(0).any()):
                    record["status"] = "zero_advantage_not_accepted"
                    evidence.write("receipt.json", record)
                    continue
                data, _ = assemble_training_data([trajectories], advantages, include_provenance=True)
                manifest = training_manifest(data)
                evidence.write("training_manifest.json", manifest)
                record["training_data"] = manifest
                if not manifest["nonzero_advantage_tokens"]:
                    record["status"] = "no_training_tokens_not_accepted"
                    break
                recorded = RecordedTrainingClient(client, evidence)
                metrics: dict[str, Any] = {}
                try:
                    logprobs = await train_step(data, recorded, args.learning_rate,
                        num_substeps=1, loss_fn="stable_reinforce", metrics=metrics)
                finally:
                    await evidence.drain()
                record["forward_backward_output_datums"] = len(logprobs)
                if len(logprobs) != manifest["datum_count"]:
                    raise ValueError("Forward/backward datum count mismatch")
                record["optimizer_metrics"] = metrics
                record["accepted"] = accepted(evidence, manifest, rewards)
                record["optimizer_acknowledgements"] = evidence.count("optim_step_acknowledged")
                record["actual_optimizer_steps"] = (record["optimizer_acknowledgements"]
                    if evidence.mode == "tinker_network" else 0)
                record["status"] = "optimizer_step_accepted" if record["accepted"] else "not_accepted"
                break
    except BaseException as exc:
        record["status"] = "failed_or_uncertain"
        record["error_type"] = type(exc).__name__
        status = getattr(exc, "status_code", None)
        if isinstance(status, int):
            record["http_status"] = status
        record["optimizer_acknowledgements"] = evidence.count("optim_step_acknowledged")
        record["actual_optimizer_steps"] = (record["optimizer_acknowledgements"]
            if evidence.mode == "tinker_network" else 0)
        raise
    finally:
        record["finished_at"] = now()
        record["api_acknowledgements"] = evidence.events
        evidence.write("receipt.json", record)
    return record


def main() -> int:
    args = parser().parse_args()
    check_arguments(args)
    if not args.execute:
        print(json.dumps({"status": "not_executed", "model": MODEL,
                          "network_calls": 0, "hint": "Use --execute only after authorization"}))
        return 0
    # Explicit key-file option only. Never evaluate shell code or print a key.
    if args.key_file:
        key = args.key_file.read_text().strip().strip("\"'")
        if not re.fullmatch(r"[A-Za-z0-9_.-]{16,}", key):
            raise ValueError("Unsupported plain-text credential format")
        os.environ["TINKER_API_KEY"] = key
        del key
    if not os.environ.get("TINKER_API_KEY"):
        raise ValueError("TINKER_API_KEY is required")
    os.umask(0o077)
    args.output_root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="step-", dir=args.output_root.resolve()))
    evidence = Evidence(directory)
    # Suppress library HTTP/exception logging; our own safe receipt contains
    # error type and numeric HTTP status only, never request headers or bodies.
    logging.disable(logging.CRITICAL)
    try:
        record = asyncio.run(run(args, evidence))
    except BaseException as exc:
        print(json.dumps({"status": "failed_or_uncertain", "error_type": type(exc).__name__,
                          "receipt": str(directory / "receipt.json")}))
        return 3
    print(json.dumps({"status": record["status"], "accepted": record["accepted"],
                      "actual_optimizer_steps": record["actual_optimizer_steps"],
                      "receipt": str(directory / "receipt.json")}))
    return 0 if record["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
