from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .environment import ELTEnvironment
from .experience import MODES, ExperienceSnapshot, ExperienceStore, reads, writes
from .task import load_fixture, load_official
from .warehouse import warehouse_factory


def main():
    parser = argparse.ArgumentParser(description="ELT-Bench execution-graded environments")
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="Check local live-run prerequisites without any network calls")
    doctor.add_argument("--benchmark-root", default="vendor/ELT-Bench")
    doctor.add_argument("--gold-root", default="vendor/ground_truth/gt_snowflake")
    doctor.add_argument("--tasks", nargs="+", default=["books"])
    doctor.add_argument("--destination", choices=["duckdb", "snowflake", "motherduck"], default="snowflake")
    doctor.add_argument("--backend", choices=["tinker", "local"], default="tinker")
    doctor.add_argument("--output", help="Optional JSON readiness report")
    replay = sub.add_parser("replay", help="Replay JSON tool actions and grade the submitted pipeline")
    training = sub.add_parser("train", help="Run the real Tinker Cookbook RL loop; incurs API charges")
    rollout = sub.add_parser("rollout", help="Generate a real model rollout using Tinker; incurs API charges")
    chat = sub.add_parser("chat-rollout", help="Use an explicitly selected local/remote chat endpoint without Tinker")
    for child in (replay, training, rollout, chat):
        child.add_argument("--fixture")
        child.add_argument("--benchmark-root")
        child.add_argument("--gold-root")
        child.add_argument("--tasks", nargs="+", default=[])
        child.add_argument("--destination", choices=["duckdb", "snowflake", "motherduck"], default="duckdb")
        child.add_argument("--max-turns", type=int, default=64)
        child.add_argument("--output", default="runs/diagnostic")
        child.add_argument("--experience-mode", choices=MODES, default="off",
                           help="Verifier-gated tool experience ablation (default: off)")
        child.add_argument("--experience-bank",
                           help="Local bank path, default <output>/experience_bank.json")
        child.add_argument("--experience-limit", type=int, choices=range(1, 10), default=6)
    replay.add_argument("--actions", required=True)
    for child in (training, rollout):
        child.add_argument("--model", required=True)
        child.add_argument("--renderer")
        child.add_argument("--max-tokens", type=int, default=2048)
    chat.add_argument("--model", required=True)
    chat.add_argument("--base-url", required=True, help="Explicit endpoint base, e.g. http://127.0.0.1:8000/v1")
    chat.add_argument("--api-key-env", default="ELT_CHAT_API_KEY")
    chat.add_argument("--request-timeout", type=float, default=60)
    chat.add_argument("--max-tokens", type=int, default=2048)
    chat.add_argument("--temperature", type=float, default=0)
    chat.add_argument("--max-context-bytes", type=int, default=131072)
    training.add_argument("--steps", type=int, default=1)
    training.add_argument("--epochs", type=int, default=1)
    training.add_argument("--group-size", type=int, default=4)
    training.add_argument("--batch-size", type=int, default=1)
    training.add_argument("--learning-rate", type=float, default=1e-5)
    training.add_argument("--heldout-tasks", nargs="*", default=[])
    args = parser.parse_args()
    if args.command == "doctor":
        from .preflight import readiness
        report = readiness(args.benchmark_root, args.gold_root, args.tasks,
                           destination=args.destination, backend=args.backend)
        if args.output:
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        if not report["local_prerequisites_present"]:
            raise SystemExit(2)
        return
    if args.max_turns <= 0:
        parser.error("max-turns must be positive")
    if args.command == "chat-rollout":
        if min(args.request_timeout, args.max_tokens, args.max_context_bytes) <= 0:
            parser.error("request-timeout, max-tokens and max-context-bytes must be positive")
        from .chat_rollout import run_chat_rollout
        run_chat_rollout(args)
        return
    if args.command in ("train", "rollout"):
        if args.max_tokens <= 0:
            parser.error("max-tokens must be positive")
        if args.fixture and args.destination != "duckdb":
            parser.error("Fixture runs require --destination duckdb")
        if args.fixture and args.tasks:
            parser.error("Choose fixture or official tasks, not both")
    if args.command == "train":
        if min(args.steps, args.epochs, args.group_size, args.batch_size) <= 0:
            parser.error("steps, epochs, group-size and batch-size must be positive")
        if args.learning_rate <= 0:
            parser.error("learning-rate must be positive")
    if args.command == "train":
        from .tinker_recipe import run_training
        asyncio.run(run_training(args))
        return
    if args.command == "rollout":
        from .tinker_recipe import run_model_rollout
        asyncio.run(run_model_rollout(args))
        return
    if args.fixture:
        if args.destination != "duckdb":
            parser.error("Local fixture requires --destination duckdb")
        task = load_fixture(args.fixture)
    else:
        if args.destination not in ("snowflake", "motherduck") or len(args.tasks) != 1 or not args.benchmark_root or not args.gold_root:
            parser.error("Official replay requires a cloud destination, one task, benchmark-root and gold-root")
        task = load_official(args.benchmark_root, args.tasks[0], args.gold_root, destination=args.destination)
    factory = warehouse_factory(args.destination)
    env = ELTEnvironment(task, factory, max_steps=args.max_turns)
    # Scripted replays are a separate diagnostic namespace, never silently
    # imported into a model-training bank.
    store = (ExperienceStore(args.experience_bank or Path(args.output) / "experience_bank.json",
                             [task.name], origin="scripted-diagnostic")
             if args.experience_mode != "off" else None)
    snapshot = store.snapshot(limit=args.experience_limit) if store and reads(args.experience_mode) else ExperienceSnapshot()
    try:
        if store:
            print(json.dumps({"experience_frozen_revision": snapshot.revision,
                              "experience_prompt": snapshot.prompt(), "scripted_diagnostic": True}))
        for action in json.loads(Path(args.actions).read_text()):
            result = env.step(action)
            print(json.dumps({"observation": result.observation, "reward": result.reward,
                              "done": result.done}, default=str))
            if result.done:
                break
        if not env.done:
            raise RuntimeError("Action file ended without submit or episode termination")
        env.dump(Path(args.output) / "replay.json")
        if store and writes(args.experience_mode):
            from uuid import uuid4
            count = store.commit_group([env], uuid4().hex)
            print(json.dumps({"experience_verified_admissions": count,
                              "scripted_diagnostic": True}))
    finally:
        env.close()


if __name__ == "__main__":
    main()
