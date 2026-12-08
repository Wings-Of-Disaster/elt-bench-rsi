#!/usr/bin/env python3
"""Run a real local-model teaching-selection pilot on one explicitly chosen GPU.

No paid API calls, DLC submission, or official Snowflake task claims.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from elt_rlvr.curriculum_tasks import FAMILIES, curriculum_panel, make_curriculum_task, split_manifest, task_digest
from elt_rlvr.local_train import LocalPolicy, close, collect
from elt_rlvr.teaching_trials import (TrialBudget, bundle_from_episode, digest,
                                     compare_researchers, run_four_trials, save_bundle,
                                     update_researcher)
from elt_rlvr.teaching_validation import version_contract_challenges, validate_teaching_pipeline


def checkpoint_identity(model_path):
    files = sorted(model_path.glob("*.safetensors"))
    if not files or not (model_path / "config.json").is_file():
        raise ValueError("Local checkpoint weights/config missing")
    h = hashlib.sha256()
    for path in [model_path / "config.json", *files]:
        h.update(path.name.encode())
        with path.open("rb") as stream:
            while chunk := stream.read(8 * 1024 * 1024):
                h.update(chunk)
    return h.hexdigest()


def compact_contract_feedback(report):
    failures = [row for row in report['challenges'] if not row['fresh_replay_verified']]
    witnessed = [row for row in failures if row.get('training_witness')]
    if not witnessed:
        return 'The previous TRAIN check failed. Recheck the complete task contract.\n'
    row = witnessed[0]
    if row['training_witness'].get('source_split') != 'train':
        raise ValueError('Only TRAIN counterexamples may guide teacher revision')
    return ('A previous model attempt failed on this TRAIN input/output example. '
            'Solve the current task independently and satisfy its complete contract. '
            'No previous SQL is provided.\n' + json.dumps({
                'mode': row['challenge_mode'], 'witness': row['training_witness']}, default=str) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path("/root/models/Qwen3-8B"))
    p.add_argument("--tokens-per-slot", type=int, default=4096)
    p.add_argument("--updates-per-slot", type=int, default=2)
    p.add_argument("--per-family", type=int, default=8)
    p.add_argument("--probe-per-family", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--memory-fraction", type=float, default=.5)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--researcher-learning-rate", type=float, default=1e-5)
    p.add_argument("--researcher-steps-per-state", type=int, default=1)
    p.add_argument("--researcher-training-arms", nargs="*", choices=("00", "AB"), default=[])
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--teaching-attempts", type=int, default=6,
                   help="Bounded model sampling attempts per verified training bundle")
    p.add_argument("--exclude-failed-teaching-actions", action="store_true",
                   help="Supervise successful-episode actions only when the tool call succeeded")
    p.add_argument("--state-conditioning-diagnostic", action="store_true",
                   help="Measure action quality after swapping only capability-profile features")
    p.add_argument("--teaching-contract-checks", action="store_true",
                   help="Admit teaching only after execution on independent training contract cases")
    p.add_argument("--teaching-only", action="store_true",
                   help="Stop after model-generated teaching admission; no learner/researcher updates")
    p.add_argument("--teacher-thinking", action="store_true",
                   help="Enable Qwen reasoning only for teacher generation, with a recorded larger inference budget")
    p.add_argument('--teacher-feedback-style', choices=('full', 'compact'), default='full')
    p.add_argument('--teacher-feedback-from', type=Path,
                   help='Optional prior failed TRAIN contract reports; never a model checkpoint or evaluation pool')
    p.add_argument("--researcher-only-from", type=Path)
    p.add_argument("--calibrate-menu-prior", action="store_true")
    p.add_argument("--menu-temperature", type=float, default=1.0)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--fresh-state-fitness", action="store_true",
                   help="Run two additional real four-arm groups from A0/0B child checkpoints")
    args = p.parse_args()
    if min(args.per_family, args.probe_per_family, args.batch_size, args.max_turns,
           args.max_tokens, args.teaching_attempts, args.researcher_steps_per_state) < 1:
        p.error("Positive counts required")
    if len(set(args.researcher_training_arms)) != len(args.researcher_training_arms):
        p.error("Distinct research training arms required")
    if not 0 < args.memory_fraction <= 1:
        p.error("Memory fraction must be in (0,1]")
    budget = TrialBudget(args.tokens_per_slot, args.updates_per_slot, args.learning_rate)
    budget.validate()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    training = [make_curriculum_task("version_status", "train", 11 + i, variant=v)
                for i, v in enumerate(("A", "B", "ordinary"))]
    panels = {"train": training,
              "training_probe": curriculum_panel("training_probe", args.probe_per_family),
              "inner_dev": curriculum_panel("inner_dev", args.per_family),
              "research_dev": curriculum_panel("research_dev", args.per_family),
              "final_audit": curriculum_panel("final_audit", args.per_family)}
    manifest = split_manifest(panels)
    manifest.update(model_path=str(args.model.resolve()), official=False, tinker_calls=0,
                    phases_executed=[], budget=vars(budget), seed=args.seed,
                    evaluation_batch_size=args.batch_size,
                    researcher_training_arms=args.researcher_training_arms,
                    researcher_steps_per_state=args.researcher_steps_per_state,
                    exclude_failed_teaching_actions=args.exclude_failed_teaching_actions,
                    state_conditioning_diagnostic=args.state_conditioning_diagnostic,
                    teaching_contract_checks=args.teaching_contract_checks,
                    teaching_only=args.teaching_only,
                    teacher_thinking=args.teacher_thinking,
                    teacher_feedback_style=args.teacher_feedback_style,
                    teacher_feedback_from=str(args.teacher_feedback_from.resolve()) if args.teacher_feedback_from else None,
                    teaching_attempt_limit=args.teaching_attempts,
                    researcher_only_from=str(args.researcher_only_from.resolve()) if args.researcher_only_from else None,
                    calibrated_menu_policy=args.calibrate_menu_prior, menu_temperature=args.menu_temperature,
                    isolation_note="New table names/row instances; fixed column schemas and semantic families. No operator-family holdout claim.")
    if args.teaching_contract_checks:
        manifest["training_admission_challenges"] = {
            role: [{"task_id": challenge.name, "task_sha256": task_digest(challenge),
                    "mode": challenge.metadata["challenge_mode"], "split": "train"}
                   for challenge in version_contract_challenges(task)]
            for role, task in zip(("A", "B", "O"), training)}
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if args.prepare_only:
        print(json.dumps({"status": "prepared_no_model_calls", "manifest": str(manifest_path),
                          "tasks": {k: len(v) for k, v in panels.items()}}))
        return
    selected = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not selected or "," in selected:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one available GPU before running")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    base_hash = checkpoint_identity(args.model)

    class BoundLocalPolicy(LocalPolicy):
        def parameter_digest(self):
            return digest({"frozen_base_sha256": base_hash, "adapter_sha256": super().parameter_digest()})

    policy = BoundLocalPolicy(str(args.model), memory_fraction=args.memory_fraction, seed=args.seed)
    parent_hash = policy.parameter_digest()
    initial_researcher = policy.state()
    if args.researcher_only_from:
        from elt_rlvr.cached_research import run_cached_researcher
        run_cached_researcher(
            policy, args.researcher_only_from, output, manifest, base_hash=base_hash, seed=args.seed,
            learning_rate=args.researcher_learning_rate, steps_per_state=args.researcher_steps_per_state,
            calibrate_menu_prior=args.calibrate_menu_prior, menu_temperature=args.menu_temperature,
            state_conditioning_diagnostic=args.state_conditioning_diagnostic)
        return
    kwargs = dict(max_turns=args.max_turns, max_tokens=args.max_tokens,
                  context_tokens=4096, seed=args.seed)

    def evaluate(tasks, directory):
        rows = []
        for start in range(0, len(tasks), args.batch_size):
            episodes, batch_rows = collect(policy, tasks[start:start + args.batch_size],
                                           directory / str(start), sample=False, **kwargs)
            try:
                rows.extend(batch_rows)
            finally:
                close(episodes)
        return rows

    bundles, teaching_attempts, teaching_admission = {}, {}, {}
    policy.enable_thinking = args.teacher_thinking
    for role_index, (role, task) in enumerate(zip(("A", "B", "O"), training)):
        challenges = version_contract_challenges(task) if args.teaching_contract_checks else []
        failure_feedback = ""
        if args.teacher_feedback_from:
            prior = args.teacher_feedback_from / f'teaching_contract_{role}.json'
            if prior.exists():
                reports = json.loads(prior.read_text())
                failed = [r for r in reports if not r['admitted']]
                if failed:
                    if failed[-1]['source_task_sha256'] != task_digest(task):
                        raise ValueError('Prior counterexample belongs to a different training task')
                    failure_feedback = compact_contract_feedback(failed[-1])
        admission_history = []
        attempt_history = []
        for attempt in range(args.teaching_attempts):
            sampling = {**kwargs, "seed": args.seed + role_index * 1009 + attempt * 7919}
            if args.teacher_thinking:
                sampling.update(max_tokens=2048, context_tokens=8192, allow_reasoning=True)
            if challenges:
                sampling["system_suffix"] = (
                    "\nTeaching admission also executes your pipeline on independent TRAINING fixtures. "
                    "They follow this same task contract and include mixed paid/cancelled/refunded states, "
                    "ties within a revision, event IDs independent of revision order, entity-local event IDs, "
                    "and repeated historical records. Implement the complete stated rule. "
                    "The checks do not provide a reference SQL solution.\n" + failure_feedback)
            episodes, _ = collect(policy, [task],
                                  output / "teaching_rollouts" / role / str(attempt),
                                  sample=True, **sampling)
            try:
                episode = episodes[0]
                attempt_record = {
                    "attempt": attempt + 1, "original_fresh_replay_verified": episode.core.verified_submission,
                    "original_task_reward": episode.task_reward, "stop": episode.stop,
                    "generated_actions": len(episode.samples),
                    "generated_completion_tokens": sum(len(s["completion"]) for s in episode.samples),
                    "admitted": False}
                attempt_history.append(attempt_record)
                attempt_path = output / f"teaching_attempts_{role}.json"
                attempt_path.write_text(json.dumps(attempt_history, indent=2) + "\n")
                if (episode.core.verified_submission and episode.task_reward == 1
                        and episode.stop == "completed"):
                    if challenges:
                        report = validate_teaching_pipeline(task, episode.core.pipeline, challenges)
                        attempt_record["contract_challenges_passed"] = report["passed"]
                        attempt_record["contract_challenge_count"] = report["challenge_count"]
                        attempt_path.write_text(json.dumps(attempt_history, indent=2) + "\n")
                        admission_history.append({"attempt": attempt + 1, **report})
                        (output / f"teaching_contract_{role}.json").write_text(
                            json.dumps(admission_history, indent=2) + "\n")
                        if not report["admitted"]:
                            failed = [r["challenge_mode"] for r in report["challenges"]
                                      if not r["fresh_replay_verified"]]
                            previous = [op["sql"] for op in episode.core.pipeline if "sql" in op]
                            failure_feedback = (
                                "Your previous generated pipeline passed the original fixture but failed "
                                "these independent training checks: " + json.dumps(failed) + ".\n"
                                "Previous pipeline SQL that you generated: " + json.dumps(previous) +
                                "\nConcrete TRAIN counterexamples, including your observed output: " +
                                json.dumps([{"mode": r["challenge_mode"],
                                             "witness": r.get("training_witness"),
                                             "execution_errors": r["execution_errors"]}
                                            for r in report["challenges"]
                                            if not r["fresh_replay_verified"]], default=str) +
                                "\nUse this execution feedback to revise your next pipeline.\n")
                            if args.teacher_feedback_style == 'compact':
                                failure_feedback = compact_contract_feedback(report)
                            print(json.dumps({"event": "teaching_contract_rejected", "role": role,
                                              "attempt": attempt + 1, "failed_modes": failed}), flush=True)
                            continue
                    bundles[role] = bundle_from_episode(
                        episode, role, parent_hash,
                        exclude_failed_actions=args.exclude_failed_teaching_actions,
                        tool_tokenizer=policy.tokenizer if args.teacher_thinking else None)
                    save_bundle(bundles[role], output / f"bundle_{role}.json")
                    attempt_record["admitted"] = True
                    attempt_path.write_text(json.dumps(attempt_history, indent=2) + "\n")
                    teaching_attempts[role] = attempt + 1
                    teaching_admission[role] = {
                        "generated_actions": len(episode.samples),
                        "tool_error_actions": sum("error" in t["observation"] for t in episode.core.trace),
                        "supervised_actions": len(bundles[role].samples),
                        "supervised_completion_tokens": sum(len(c) for _, c in bundles[role].samples),
                        "exclude_failed_actions": args.exclude_failed_teaching_actions,
                        "supervised_final_tool_json_only": args.teacher_thinking,
                        "fresh_replay_verified": episode.core.verified_submission,
                        "contract_challenges_passed": len(challenges),
                    }
                    break
            finally:
                close(episodes)
        if role not in bundles:
            raise RuntimeError(f"No verified model-generated {role} bundle after bounded attempts")
    manifest["teaching_attempts"] = teaching_attempts
    policy.enable_thinking = False
    (output / "teaching_admission.json").write_text(json.dumps(teaching_admission, indent=2) + "\n")
    if args.teaching_only:
        manifest["phases_executed"] = ["teaching_rollouts", "training_contract_admission"]
        manifest["learner_optimizer_steps"] = 0
        manifest["researcher_optimizer_steps"] = 0
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps({"event": "teaching_admission_complete", "roles": list(bundles),
                          "learner_optimizer_steps": 0, "researcher_optimizer_steps": 0}), flush=True)
        return
    probe_rows = evaluate(panels["training_probe"], output / "training_probe")
    probe_by_task = {r["task"]: r for r in probe_rows}
    counts, successes = [], []
    for family in FAMILIES:
        group = [t for t in panels["training_probe"] if t.metadata["family"] == family]
        counts.append(len(group))
        successes.append(sum(probe_by_task[t.name]["fresh_replay_verified"] for t in group))
    state = {"checkpoint_sha256": parent_hash, "probe_sha256": digest(probe_rows),
             "probe_split": "training_probe", "families": list(FAMILIES),
             "successes": successes, "counts": counts}
    (output / "research_state.json").write_text(json.dumps(state, indent=2) + "\n")
    result = run_four_trials(policy, bundles,
                             lambda _, directory: evaluate(panels["inner_dev"], directory),
                             digest(manifest["panels"]["inner_dev"]), digest(state),
                             output / "trials", budget=budget, seed=args.seed)
    research_training = [(state, result)]
    for arm in args.researcher_training_arms:
        folder = output / "researcher_training_states" / arm
        folder.mkdir(parents=True)
        learner = policy.torch.load(output / "trials" / arm / "solver_state.pt",
                                    map_location="cpu", weights_only=True)
        policy.restore(learner)
        rows = evaluate(panels["training_probe"], folder / "training_probe")
        by_task = {r["task"]: r for r in rows}
        successes = [sum(by_task[t.name]["fresh_replay_verified"]
                         for t in panels["training_probe"] if t.metadata["family"] == family)
                     for family in FAMILIES]
        extra_state = {**state, "checkpoint_sha256": policy.parameter_digest(),
                       "probe_sha256": digest(rows), "successes": successes}
        (folder / "research_state.json").write_text(json.dumps(extra_state, indent=2) + "\n")
        extra_group = run_four_trials(policy, bundles,
                                     lambda _, directory: evaluate(panels["inner_dev"], directory),
                                     digest(manifest["panels"]["inner_dev"]), digest(extra_state),
                                     folder / "trials", budget=budget, seed=args.seed)
        research_training.append((extra_state, extra_group))
    # Researcher starts separately from the same base/initial adapter. Inner
    # solver child updates do not leak into researcher weights.
    policy.restore(initial_researcher)
    researcher = update_researcher(policy, research_training,
                                   learning_rate=args.researcher_learning_rate,
                                   steps_per_state=args.researcher_steps_per_state,
                                   calibrate_menu_prior=args.calibrate_menu_prior,
                                   menu_temperature=args.menu_temperature)
    candidate_researcher = policy.state()
    policy.model.save_pretrained(output / "researcher_candidate")
    (output / "researcher_update.json").write_text(json.dumps(researcher, indent=2) + "\n")
    manifest["phases_executed"] = ["teaching_rollouts", "training_probe", "four_inner_trials", "researcher_update"]
    manifest["base_checkpoint_sha256"] = base_hash
    manifest["research_dev_evaluated"] = False
    manifest["final_audit_evaluated"] = False
    if args.fresh_state_fitness:
        fresh_groups = []
        for arm in ("A0", "0B"):
            folder = output / "fresh_state_fitness" / arm
            folder.mkdir(parents=True)
            solver_state = policy.torch.load(output / "trials" / arm / "solver_state.pt",
                                             map_location="cpu", weights_only=True)
            policy.restore(solver_state)
            rows = evaluate(panels["training_probe"], folder / "training_probe")
            by_task = {r["task"]: r for r in rows}
            fresh_successes = [sum(by_task[t.name]["fresh_replay_verified"]
                                    for t in panels["training_probe"] if t.metadata["family"] == f)
                               for f in FAMILIES]
            fresh_state = {**state, "checkpoint_sha256": policy.parameter_digest(),
                           "probe_sha256": digest(rows), "successes": fresh_successes}
            (folder / "research_state.json").write_text(json.dumps(fresh_state, indent=2) + "\n")
            group = run_four_trials(policy, bundles,
                                    lambda _, directory: evaluate(panels["research_dev"], directory),
                                    digest(manifest["panels"]["research_dev"]), digest(fresh_state),
                                    folder / "trials", budget=budget, seed=args.seed)
            fresh_groups.append((fresh_state, group))
        fitness = compare_researchers(policy, initial_researcher, candidate_researcher,
                                       fresh_groups, training_state_hashes={digest(s) for s, _ in research_training},
                                       state_conditioning_diagnostic=args.state_conditioning_diagnostic,
                                       calibrate_menu_prior=args.calibrate_menu_prior,
                                       menu_temperature=args.menu_temperature)
        policy.restore(candidate_researcher)
        (output / "researcher_fitness.json").write_text(json.dumps(fitness, indent=2) + "\n")
        manifest["phases_executed"].append("fresh_state_researcher_comparison")
        manifest["research_dev_evaluated"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": "local_pilot_complete", "interaction": result["interaction"],
                      "researcher_optimizer_steps": researcher["optimizer_steps"],
                      "researcher_promoted": False, "official_snowflake_rollout": False,
                      "tinker_optimizer_steps": 0}))


if __name__ == "__main__":
    main()
