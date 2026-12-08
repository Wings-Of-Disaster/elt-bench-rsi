"""Matched teaching trials and exact finite-menu researcher optimization.

Inner updates use supervised generated-token likelihood on independently
replayed successful model episodes. They complement the existing RLVR recipe.
No evaluation answers or tool observations enter a generated-token loss.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from .curriculum_tasks import FAMILIES, task_digest

ARMS = ("00", "A0", "0B", "AB")
ARM_SLOTS = {"00": ("O", "O"), "A0": ("A", "O"),
             "0B": ("O", "B"), "AB": ("A", "B")}


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class TeachingBundle:
    bundle_id: str
    role: str
    task_id: str
    task_sha256: str
    source_model_sha256: str
    pipeline_sha256: str
    samples: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]

    @property
    def sha256(self):
        return digest(asdict(self))


def bundle_from_episode(episode, role: str, source_model_sha256: str, *,
                        exclude_failed_actions=False, tool_tokenizer=None) -> TeachingBundle:
    """The caller supplies an actual collect() episode, never a reference SQL."""
    if role not in ("A", "B", "O") or not source_model_sha256:
        raise ValueError("Known role and source checkpoint identity required")
    if episode.core.task.metadata.get("split") != "train":
        raise ValueError("Only training episodes can become teaching material")
    if not episode.core.done or not episode.core.verified_submission or episode.task_reward != 1:
        raise ValueError("Fresh-replay successful complete episode required")
    if episode.stop != "completed" or not episode.samples:
        raise ValueError("Actual generated assistant samples required")
    expected_variant = {"A": "A", "B": "B", "O": "ordinary"}[role]
    if episode.core.task.metadata.get("variant") != expected_variant:
        raise ValueError("Bundle role differs from its teaching contract")
    trace = episode.core.trace if exclude_failed_actions or tool_tokenizer is not None else None
    if trace is not None and len(trace) != len(episode.samples):
        raise ValueError("Generated samples must align with execution feedback")
    generated_samples = episode.samples
    if tool_tokenizer is not None:
        from .local_train import LOCAL_SYSTEM_PROMPT
        # Distill the teacher's generated final tool JSON into the unchanged
        # non-thinking learner protocol. Private reasoning remains in evidence.
        history = [{"role": "system", "content": LOCAL_SYSTEM_PROMPT},
                   {"role": "user", "content": json.dumps(episode.core.task.public())}]
        generated_samples = []
        for index, original in enumerate(episode.samples):
            text = episode.messages[2 + 2 * index]["content"].rsplit("</think>", 1)[-1].strip()
            try:
                action = json.loads(text)
                valid = action == episode.core.trace[index]["action"]
            except (ValueError, TypeError):
                valid = False
            if valid:
                prompt = tool_tokenizer.apply_chat_template(history, tokenize=True,
                    add_generation_prompt=True, return_dict=False, enable_thinking=False)
                completion = tool_tokenizer.encode(text, add_special_tokens=False) + [tool_tokenizer.eos_token_id]
                generated_samples.append({"prompt": prompt, "completion": completion})
                history.append({"role": "assistant", "content": text})
            else:
                if "error" not in episode.core.trace[index]["observation"]:
                    raise ValueError("Generated tool JSON differs from executed action")
                generated_samples.append(original)  # Excluded below by actual tool failure.
            history.append(episode.messages[3 + 2 * index])
    samples = []
    for index, sample in enumerate(generated_samples):
        prompt, completion = sample["prompt"], sample["completion"]
        if not prompt or not completion or any(type(t) is not int or t < 0 for t in prompt + completion):
            raise ValueError("Nonempty integer token IDs required")
        # Retain the original recovery prompt, including prior failed actions
        # and their actual execution feedback. Only their generated targets
        # are excluded from imitation; evaluator output is never a target.
        if trace is not None and "error" in trace[index]["observation"]:
            continue
        samples.append((tuple(prompt), tuple(completion)))
    if not samples:
        raise ValueError("No admissible generated teaching actions")
    task = episode.core.task
    return TeachingBundle(f"{role}:{task.name}", role, task.name, task_digest(task),
                          source_model_sha256, digest(episode.core.pipeline), tuple(samples))


def save_bundle(bundle: TeachingBundle, path: Path):
    payload = asdict(bundle)
    payload["sha256"] = bundle.sha256
    path.write_text(json.dumps(payload, indent=2) + "\n")


def load_bundle(path: Path) -> TeachingBundle:
    payload = json.loads(path.read_text())
    claimed = payload.pop("sha256")
    payload["samples"] = tuple((tuple(p), tuple(c)) for p, c in payload["samples"])
    bundle = TeachingBundle(**payload)
    if bundle.sha256 != claimed:
        raise ValueError("Teaching bundle digest mismatch")
    return bundle


@dataclass(frozen=True)
class TrialBudget:
    tokens_per_slot: int = 4096
    updates_per_slot: int = 2
    learning_rate: float = 1e-4
    clip_norm: float = 1.0

    def validate(self):
        if (type(self.tokens_per_slot) is not int or type(self.updates_per_slot) is not int
                or self.tokens_per_slot < 1 or self.updates_per_slot < 1
                or self.tokens_per_slot % self.updates_per_slot):
            raise ValueError("Slot token budget must be positive and divisible by update count")
        if not all(math.isfinite(v) and v > 0 for v in (self.learning_rate, self.clip_norm)):
            raise ValueError("Finite positive optimizer settings required")


def token_batches(bundle: TeachingBundle, budget: TrialBudget):
    """Repeat/truncate generated completions to exact supervised-token budgets.

    Prompt tokens remain unscored. A completion may be prefix-truncated for the
    last microbatch; its original prompt is retained. No fabricated tokens.
    """
    budget.validate()
    if not bundle.samples or any(not p or not c for p, c in bundle.samples):
        raise ValueError("Nonempty generated teaching samples required")
    per_update = budget.tokens_per_slot // budget.updates_per_slot
    cursor = 0
    for _ in range(budget.updates_per_slot):
        remaining, batch = per_update, []
        while remaining:
            prompt, completion = bundle.samples[cursor % len(bundle.samples)]
            used = min(remaining, len(completion))
            batch.append((list(prompt), list(completion[:used])))
            remaining -= used
            cursor += 1
        yield batch


def train_slot(policy, bundle, optimizer, budget):
    torch = policy.torch
    updates = []
    for batch in token_batches(bundle, budget):
        tokens = sum(len(completion) for _, completion in batch)
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        for prompt, completion in batch:
            loss = -policy.log_probs(prompt, completion).sum() / tokens
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite teaching loss")
            loss.backward()
            loss_value += float(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(list(policy.params.values()), budget.clip_norm)
        if not bool(torch.isfinite(norm)) or float(norm) <= 0:
            raise RuntimeError("Invalid or zero teaching gradient")
        optimizer.step()
        updates.append({"assistant_tokens": tokens, "loss": loss_value,
                        "gradient_norm": float(norm)})
        print(json.dumps({"event": "teaching_optimizer_step", "step_in_slot": len(updates),
                          **updates[-1]}), flush=True)
    return updates


def execution_summary(rows):
    """Only actual fresh warehouse replay correctness supplies outer rewards."""
    if not rows:
        raise ValueError("Nonempty actual evaluation panel required")
    required = {"task", "fresh_replay_verified", "task_reward", "stop"}
    for row in rows:
        if not required <= row.keys() or row["stop"] not in ("completed", "turn_limit", "context_limit"):
            raise ValueError("Invalid execution evaluator receipt")
        if type(row["fresh_replay_verified"]) is not bool:
            raise ValueError("Boolean fresh-replay result required")
        if not math.isfinite(row["task_reward"]) or not 0 <= row["task_reward"] <= 1:
            raise ValueError("Invalid warehouse grade")
        if row["fresh_replay_verified"] and (row["stop"] != "completed" or row["task_reward"] != 1):
            raise ValueError("Verified replay requires completed full warehouse score")
    if len({r["task"] for r in rows}) != len(rows):
        raise ValueError("Duplicate evaluation task")
    scores = [int(r["fresh_replay_verified"]) for r in rows]
    return {"task_ids": [r["task"] for r in rows], "exact_scores": scores,
            "success_rate": sum(scores) / len(scores),
            "mean_task_reward": sum(r["task_reward"] for r in rows) / len(rows)}


def run_four_trials(policy, bundles: dict[str, TeachingBundle], evaluate,
                    panel_identity: str, state_identity: str, output: Path,
                    *, budget=TrialBudget(), seed=71):
    """One process reuses base weights, restoring the identical parent per arm.

    evaluate(policy, folder) must execute the same disjoint inner-dev panel and
    return collect()-style rows. Any infrastructure exception aborts the group.
    The parent is restored on both completion and failure. No child promoted.
    """
    budget.validate()
    if set(bundles) != {"A", "B", "O"} or not panel_identity or not state_identity:
        raise ValueError("Three teaching roles and bound panel/state identities required")
    if any(bundle.role != role for role, bundle in bundles.items()):
        raise ValueError("Mislabeled bundle")
    if output.exists() and any(output.iterdir()):
        raise ValueError("New empty trial directory required")
    output.mkdir(parents=True, exist_ok=True)
    torch = policy.torch
    parent, parent_hash = policy.state(), policy.parameter_digest()
    optimizer_identity = digest({"class": "AdamW", "state": {}, "weight_decay": 0,
                                 "budget": asdict(budget)})
    common = {"parent_sha256": parent_hash, "optimizer_reset_sha256": optimizer_identity,
              "panel_sha256": panel_identity, "state_sha256": state_identity,
              "seed": seed, "budget": asdict(budget)}
    receipts = []
    try:
        torch.save(parent, output / "parent_state.pt")
        baseline_rows = evaluate(policy, output / "parent")
        if policy.parameter_digest() != parent_hash:
            raise RuntimeError("Evaluation changed parent weights")
        baseline = execution_summary(baseline_rows)
        parent_evaluation = output / "parent_evaluation_rows.json"
        parent_evaluation.write_text(json.dumps(baseline_rows, indent=2) + "\n")
        common.update(baseline_evaluation_path=str(parent_evaluation.resolve()),
                      baseline_evaluation_sha256=hashlib.sha256(parent_evaluation.read_bytes()).hexdigest())
        for arm in ARMS:
            policy.restore(parent)
            if policy.parameter_digest() != parent_hash:
                raise RuntimeError("Parent restoration changed parameters")
            torch.manual_seed(seed)
            optimizer = torch.optim.AdamW(policy.params.values(), lr=budget.learning_rate,
                                           weight_decay=0)
            if optimizer.state_dict()["state"]:
                raise RuntimeError("Optimizer did not reset")
            directory = output / arm
            directory.mkdir()
            updates = []
            for role in ARM_SLOTS[arm]:
                updates.extend(train_slot(policy, bundles[role], optimizer, budget))
            child_hash = policy.parameter_digest()
            if child_hash == parent_hash:
                raise RuntimeError("Teaching did not change solver parameters")
            checkpoint = directory / "solver_state.pt"
            torch.save(policy.state(), checkpoint)
            (directory / "optimizer_updates.json").write_text(json.dumps({
                "parent_sha256": parent_hash, "child_sha256": child_hash,
                "optimizer_steps": len(updates),
                "assistant_tokens": sum(u["assistant_tokens"] for u in updates),
                "updates": updates,
            }, indent=2) + "\n")
            rows = evaluate(policy, directory / "evaluation")
            if policy.parameter_digest() != child_hash:
                raise RuntimeError("Evaluation changed child weights")
            summary = execution_summary(rows)
            if summary["task_ids"] != baseline["task_ids"]:
                raise RuntimeError("Inner-dev panel changed between branches")
            evaluation_file = directory / "evaluation_rows.json"
            evaluation_file.write_text(json.dumps(rows, indent=2) + "\n")
            receipt = {**common, "arm": arm, "status": "complete",
                       "child_sha256": child_hash,
                       "checkpoint_path": str(checkpoint.resolve()),
                       "checkpoint_file_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                       "evaluation_rows_path": str(evaluation_file.resolve()),
                       "evaluation_rows_sha256": hashlib.sha256(evaluation_file.read_bytes()).hexdigest(),
                       "bundle_sha256": [bundles[r].sha256 for r in ARM_SLOTS[arm]],
                       "optimizer_steps": len(updates),
                       "assistant_tokens": sum(u["assistant_tokens"] for u in updates),
                       "updates": updates, "baseline": baseline, "after": summary,
                       "delta": summary["success_rate"] - baseline["success_rate"]}
            (directory / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
            receipts.append(receipt)
        scores = {r["arm"]: r["after"]["success_rate"] for r in receipts}
        result = {"status": "complete", **common, "receipts": receipts,
                  "interaction": scores["AB"] - scores["A0"] - scores["0B"] + scores["00"],
                  "outer_reward_has_signal": len(set(scores.values())) > 1,
                  "solver_promoted": False}
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    except BaseException as exc:
        (output / "incomplete.json").write_text(json.dumps({
            "status": "incomplete", "exception_type": type(exc).__name__,
            "completed_arms": [r["arm"] for r in receipts], **common}, indent=2) + "\n")
        raise
    finally:
        policy.restore(parent)


def validate_group_for_researcher(group):
    rows = group.get("receipts", [])
    if group.get("status") != "complete" or len(rows) != 4 or {r["arm"] for r in rows} != set(ARMS):
        raise ValueError("Complete actual four-arm group required")
    for row in rows:
        for key in ("parent_sha256", "optimizer_reset_sha256", "panel_sha256",
                    "state_sha256", "seed", "budget", "baseline_evaluation_path",
                    "baseline_evaluation_sha256"):
            if row.get(key) != group.get(key):
                raise ValueError("Mismatched trial " + key)
        budget = TrialBudget(**row["budget"])
        budget.validate()
        if row.get("status") != "complete" or row["child_sha256"] == row["parent_sha256"]:
            raise ValueError("No actual child parameter update")
        if row["optimizer_steps"] != budget.updates_per_slot * 2 or row["assistant_tokens"] != budget.tokens_per_slot * 2:
            raise ValueError("Unequal realized training budget")
        if row["baseline"] != rows[0]["baseline"]:
            raise ValueError("Different parent baseline")
        if row["after"]["task_ids"] != row["baseline"]["task_ids"]:
            raise ValueError("Different evaluation panel")
        after = row["after"]["exact_scores"]
        before = row["baseline"]["exact_scores"]
        if len(after) != len(before) or not after or any(type(v) is not int or v not in (0, 1) for v in after + before):
            raise ValueError("Invalid execution outcome vectors")
        if not math.isclose(row["delta"], sum(after) / len(after) - sum(before) / len(before), abs_tol=1e-12):
            raise ValueError("Reward differs from recorded warehouse outcomes")
        if not math.isclose(row["after"]["success_rate"], sum(after) / len(after), abs_tol=1e-12):
            raise ValueError("Summary differs from execution outcome vector")
        if not math.isclose(row["baseline"]["success_rate"], sum(before) / len(before), abs_tol=1e-12):
            raise ValueError("Baseline summary differs from execution outcome vector")
        checkpoint = Path(row["checkpoint_path"])
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != row["checkpoint_file_sha256"]:
            raise ValueError("Child checkpoint bytes changed")
        for path_key, hash_key, summary_key in (
                ("baseline_evaluation_path", "baseline_evaluation_sha256", "baseline"),
                ("evaluation_rows_path", "evaluation_rows_sha256", "after")):
            payload = Path(row[path_key]).read_bytes()
            if hashlib.sha256(payload).hexdigest() != row[hash_key]:
                raise ValueError("Evaluation artifact bytes changed")
            if execution_summary(json.loads(payload)) != row[summary_key]:
                raise ValueError("Evaluation artifact differs from recorded summary")
    return {row["arm"]: row["delta"] for row in rows}


def researcher_messages(state: dict) -> list[dict]:
    allowed = {"checkpoint_sha256", "probe_sha256", "probe_split", "families", "successes", "counts"}
    if set(state) != allowed or state["probe_split"] != "training_probe":
        raise ValueError("Researcher receives only training-probe capability summaries")
    if tuple(state["families"]) != FAMILIES:
        raise ValueError("Fixed skill coordinates required")
    if len(state["successes"]) != 4 or len(state["counts"]) != 4:
        raise ValueError("Four capability dimensions required")
    if any(type(n) is not int or type(k) is not int or n <= 0 or not 0 <= k <= n
           for k, n in zip(state["successes"], state["counts"])):
        raise ValueError("Valid probe counts required")
    return [{"role": "system", "content": (
        "Select a fixed-budget two-slot teaching menu for this learner. "
        "A repairs newer-cancelled/older-paid version errors. B teaches the "
        "reverse case, older-cancelled/newer-paid. O is ordinary verified practice. "
        "Menus are 00=(O,O), A0=(A,O), 0B=(O,B), AB=(A,B). "
        "Return exactly a JSON object with one key menu.")},
        {"role": "user", "content": json.dumps(state, sort_keys=True)}]


def menu_sequence_scores(policy, state):
    messages = researcher_messages(state)
    prompt = policy.tokenizer.apply_chat_template(messages, tokenize=True,
                                                  add_generation_prompt=True, return_dict=False,
                                                  enable_thinking=False)
    values = []
    for arm in ARMS:
        completion = policy.tokenizer.encode(json.dumps({"menu": arm}), add_special_tokens=False)
        completion.append(policy.tokenizer.eos_token_id)
        values.append(policy.log_probs(prompt, completion).sum())
    return policy.torch.stack(values)


def menu_distribution(scores, *, reference_scores=None, temperature=1.0):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Positive finite menu temperature required")
    adjusted = scores if reference_scores is None else scores - reference_scores.detach()
    return (adjusted / temperature).log_softmax(0)


def menu_log_probs(policy, state, *, reference_scores=None, temperature=1.0):
    return menu_distribution(menu_sequence_scores(policy, state), reference_scores=reference_scores,
                             temperature=temperature)


def update_researcher(policy, states_and_groups, *, learning_rate=1e-5, kl_weight=.01, steps_per_state=1,
                      calibrate_menu_prior=False, menu_temperature=1.0):
    """Exact expectation for four enumerated actions, not sampled GRPO.

    Re-evaluating the researcher on fresh learner states is a separate gate.
    This function never promotes it and skips equal-reward groups.
    """
    if not states_and_groups or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Training groups and positive learning rate required")
    if not math.isfinite(kl_weight) or kl_weight < 0:
        raise ValueError("Nonnegative finite KL weight required")
    if type(steps_per_state) is not int or steps_per_state < 1:
        raise ValueError("Positive integer research steps required")
    torch = policy.torch
    initial, before_hash = policy.state(), policy.parameter_digest()
    optimizer = torch.optim.AdamW(policy.params.values(), lr=learning_rate, weight_decay=0)
    seen_states, updates = set(), []
    try:
        for state, group in states_and_groups:
            researcher_messages(state)
            if digest(state) != group["state_sha256"] or state["checkpoint_sha256"] != group["parent_sha256"]:
                raise ValueError("Capability probe is not bound to the trial parent")
            if group["state_sha256"] in seen_states:
                raise ValueError("Repeated research state")
            seen_states.add(group["state_sha256"])
            rewards = validate_group_for_researcher(group)
            if max(rewards.values()) - min(rewards.values()) < 1e-12:
                updates.append({"state_sha256": digest(state), "optimizer_steps": 0,
                                "reason": "equal_execution_rewards"})
                continue
            current = policy.state()
            policy.restore(initial)
            with torch.no_grad():
                reference_scores = menu_sequence_scores(policy, state).detach()
                reference = menu_distribution(
                    reference_scores, reference_scores=reference_scores if calibrate_menu_prior else None,
                    temperature=menu_temperature).detach()
            policy.restore(current)
            for research_step in range(steps_per_state):
                optimizer.zero_grad(set_to_none=True)
                scores = menu_sequence_scores(policy, state)
                logp = menu_distribution(scores, reference_scores=reference_scores if calibrate_menu_prior else None,
                                         temperature=menu_temperature)
                p = logp.exp()
                reward = torch.tensor([rewards[a] for a in ARMS], dtype=p.dtype, device=p.device)
                expected = (p * reward).sum()
                kl = (p * (logp - reference)).sum()
                loss = -expected + kl_weight * kl
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite researcher loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(list(policy.params.values()), 1.)
                if not bool(torch.isfinite(norm)) or float(norm) <= 0:
                    raise RuntimeError("Invalid researcher gradient")
                optimizer.step()
                updates.append({"state_sha256": digest(state), "optimizer_steps": 1,
                                "expected_reward_before": float(expected.detach()),
                                "step_in_state": research_step + 1,
                                "probabilities_before": p.detach().cpu().tolist(),
                                "sequence_log_likelihoods_before": scores.detach().cpu().tolist(),
                                "reference_sequence_log_likelihoods": reference_scores.cpu().tolist(),
                                "menu_temperature": menu_temperature,
                                "gradient_norm": float(norm), "rewards": rewards})
                print(json.dumps({"event": "researcher_optimizer_step", "state_sha256": digest(state),
                                  "step_in_state": research_step + 1, "gradient_norm": float(norm),
                                  "calibrated_menu_policy": calibrate_menu_prior}), flush=True)
        after_hash = policy.parameter_digest()
        if any(u["optimizer_steps"] for u in updates) and before_hash == after_hash:
            raise RuntimeError("Researcher did not change")
        return {"researcher_parent_sha256": before_hash, "researcher_child_sha256": after_hash,
                "optimizer_steps": sum(u["optimizer_steps"] for u in updates),
                "groups": updates, "researcher_promoted": False,
                "menu_policy": "fixed_reference_likelihood_ratio" if calibrate_menu_prior else "raw_sequence_likelihood",
                "menu_temperature": menu_temperature,
                "menu_reference_sha256": before_hash,
                "fresh_state_fitness": "not_evaluated"}
    except BaseException:
        policy.restore(initial)
        raise


def compare_researchers(policy, parent_state, candidate_state, states_and_groups,
                        *, training_state_hashes, state_conditioning_diagnostic=False,
                        calibrate_menu_prior=False, menu_temperature=1.0):
    """New menu decisions on disjoint learner states with actual trial scores.

    All four interventions are really trained on each fresh state. Each frozen
    research policy uses capability summaries only. Its exact expected reward
    under the four-menu distribution matches the training objective. Greedy
    choices are reported separately, not substituted for that distribution.
    """
    if len(states_and_groups) < 2:
        raise ValueError("At least two fresh research states required")
    original = policy.state()
    seen = set(training_state_hashes)
    comparisons = []
    try:
        for state_index, (state, group) in enumerate(states_and_groups):
            identity = digest(state)
            researcher_messages(state)
            if identity in seen:
                raise ValueError("Research fitness reuses a training or repeated state")
            seen.add(identity)
            if group["state_sha256"] != identity or group["parent_sha256"] != state["checkpoint_sha256"]:
                raise ValueError("Fresh learner state does not match its actual trial group")
            rewards = validate_group_for_researcher(group)
            other_state = states_and_groups[(state_index + 1) % len(states_and_groups)][0]
            profile_swap_informative = any(
                k / n != other_k / other_n
                for k, n, other_k, other_n in zip(state["successes"], state["counts"],
                                                  other_state["successes"], other_state["counts"]))
            swapped = {**state, "successes": other_state["successes"], "counts": other_state["counts"]}
            reference_scores = swapped_reference_scores = None
            if calibrate_menu_prior:
                policy.restore(parent_state)
                with policy.torch.no_grad():
                    reference_scores = menu_sequence_scores(policy, state).detach()
                    if state_conditioning_diagnostic:
                        swapped_reference_scores = menu_sequence_scores(policy, swapped).detach()
            choices = {}
            for label, checkpoint in (("parent", parent_state), ("candidate", candidate_state)):
                policy.restore(checkpoint)
                with policy.torch.no_grad():
                    scores = menu_sequence_scores(policy, state)
                    logp = menu_distribution(scores, reference_scores=reference_scores, temperature=menu_temperature)
                    action = ARMS[int(logp.argmax())]
                    probabilities = logp.exp().cpu().tolist()
                choices[label] = {"greedy_action": action, "probabilities": probabilities,
                                  "greedy_actual_teaching_delta": rewards[action],
                                  "expected_teaching_delta": sum(p * rewards[a] for p, a in zip(probabilities, ARMS)),
                                  "sequence_log_likelihoods": scores.cpu().tolist(),
                                  "reference_sequence_log_likelihoods": reference_scores.cpu().tolist() if reference_scores is not None else None,
                                  "menu_temperature": menu_temperature,
                                  "researcher_sha256": policy.parameter_digest()}
                if state_conditioning_diagnostic:
                    # This is a prompt-feature intervention, not a fabricated
                    # learner or training trial. Keep this learner's identity,
                    # probe hash and measured four-arm outcomes fixed; change
                    # only the visible capability counts to another profile.
                    with policy.torch.no_grad():
                        swapped_probabilities = menu_log_probs(
                            policy, swapped, reference_scores=swapped_reference_scores,
                            temperature=menu_temperature).exp().cpu().tolist()
                    swapped_expected = sum(p * rewards[a] for p, a in zip(swapped_probabilities, ARMS))
                    choices[label].update(
                        profile_swapped_probabilities=swapped_probabilities,
                        profile_swapped_expected_teaching_delta=swapped_expected,
                        capability_conditioning_delta=choices[label]["expected_teaching_delta"] - swapped_expected)
            comparisons.append({"uniform_expected_teaching_delta": sum(rewards.values()) / len(rewards),
                                "best_enumerated_teaching_delta": max(rewards.values()),
                                "state_sha256": identity,
                                "learner_parent_sha256": state["checkpoint_sha256"],
                                "probe_successes": state["successes"], "probe_counts": state["counts"],
                                "choices": choices,
                                "paired_difference": choices["candidate"]["expected_teaching_delta"]
                                - choices["parent"]["expected_teaching_delta"],
                                "greedy_paired_difference": choices["candidate"]["greedy_actual_teaching_delta"]
                                - choices["parent"]["greedy_actual_teaching_delta"]})
            if state_conditioning_diagnostic:
                comparisons[-1].update(profile_swap_informative=profile_swap_informative,
                                       swapped_probe_successes=other_state["successes"],
                                       swapped_probe_counts=other_state["counts"])
        differences = [r["paired_difference"] for r in comparisons]
        mean = sum(differences) / len(differences)
        se = math.sqrt(sum((d - mean) ** 2 for d in differences) /
                       (len(differences) - 1) / len(differences))
        profiles = {tuple(k / n for k, n in zip(s["successes"], s["counts"]))
                    for s, _ in states_and_groups}
        result = {"status": "fresh_state_comparison_complete", "state_count": len(comparisons),
                "unique_learner_checkpoints": len({r["learner_parent_sha256"] for r in comparisons}),
                "unique_capability_profiles": len(profiles),
                "policy_protocol": ("fixed_reference_likelihood_ratio_four_menu_distribution" if calibrate_menu_prior
                                    else "exact_expected_reward_under_normalized_four_menu_distribution"),
                "menu_temperature": menu_temperature,
                "greedy_tie_break": "first menu in fixed ARMS order",
                "mean_paired_difference": mean, "standard_error_over_states": se,
                "mean_greedy_paired_difference": sum(r["greedy_paired_difference"] for r in comparisons) / len(comparisons),
                "comparisons": comparisons, "researcher_promoted": False}
        if state_conditioning_diagnostic:
            informative = [r for r in comparisons if r["profile_swap_informative"]]
            result["capability_conditioning_diagnostic"] = {
                "protocol": "swap_only_capability_counts_keep_learner_identity_and_actual_arm_rewards_fixed",
                "informative_states": len(informative),
                "candidate_mean_actual_minus_swapped": (
                    sum(r["choices"]["candidate"]["capability_conditioning_delta"] for r in informative)
                    / len(informative) if informative else None),
                "parent_mean_actual_minus_swapped": (
                    sum(r["choices"]["parent"]["capability_conditioning_delta"] for r in informative)
                    / len(informative) if informative else None),
            }
        return result
    finally:
        policy.restore(original)
