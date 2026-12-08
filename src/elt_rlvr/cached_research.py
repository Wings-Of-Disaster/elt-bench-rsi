"""Researcher-only experiments using complete, hash-verified real learner trials."""
from __future__ import annotations

import json
from pathlib import Path

from .teaching_trials import (ARMS, compare_researchers, digest, update_researcher,
                             validate_group_for_researcher)


def load_group(root):
    state = json.loads((root / "research_state.json").read_text())
    folder = root / "trials"
    group = json.loads((folder / "result.json").read_text())
    validate_group_for_researcher(group)
    if group["state_sha256"] != digest(state) or group["parent_sha256"] != state["checkpoint_sha256"]:
        raise ValueError("Cached learner state differs from its actual intervention trials")
    return state, group


def run_cached_researcher(policy, source, output, manifest, *, base_hash, seed,
                          learning_rate, steps_per_state, calibrate_menu_prior, menu_temperature,
                          state_conditioning_diagnostic=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    source_manifest = json.loads((source / "manifest.json").read_text())
    original_update = json.loads((source / "researcher_update.json").read_text())
    initial = policy.state()
    initial_sha = policy.parameter_digest()
    if (source_manifest["base_checkpoint_sha256"] != base_hash or source_manifest["seed"] != seed
            or initial_sha != original_update["researcher_parent_sha256"]):
        raise ValueError("Cached trials use a different base, seed or initial researcher")
    if (source_manifest["researcher_training_arms"] != ["00", "AB"]
            or source_manifest["researcher_steps_per_state"] != steps_per_state):
        raise ValueError("Researcher-only comparison must retain original training states and step budget")
    # Only training-state intervention results are opened before optimization.
    training = [load_group(source), load_group(source / "researcher_training_states/00"),
                load_group(source / "researcher_training_states/AB")]
    if training[0][0]["checkpoint_sha256"] != initial_sha:
        raise ValueError("Initial cached learner differs from the original research policy")
    update = update_researcher(policy, training, learning_rate=learning_rate,
                               steps_per_state=steps_per_state,
                               calibrate_menu_prior=calibrate_menu_prior, menu_temperature=menu_temperature)
    if update["optimizer_steps"] != original_update["optimizer_steps"]:
        raise ValueError("Researcher-only optimizer budget differs from original experiment")
    candidate = policy.state()
    policy.torch.save(initial, output / "researcher_parent.pt")
    policy.torch.save(candidate, output / "researcher_candidate.pt")
    policy.model.save_pretrained(output / "researcher_candidate")
    (output / "researcher_update.json").write_text(json.dumps(update, indent=2) + "\n")
    # Open fresh-state outcomes only after the candidate weights are frozen.
    fresh = [load_group(source / "fresh_state_fitness/A0"),
             load_group(source / "fresh_state_fitness/0B")]
    training_hashes = {digest(state) for state, _ in training}
    fitness = compare_researchers(
        policy, initial, candidate, fresh, training_state_hashes=training_hashes,
        state_conditioning_diagnostic=state_conditioning_diagnostic,
        calibrate_menu_prior=calibrate_menu_prior, menu_temperature=menu_temperature)
    # Recompute the original trained policy on exactly these same real states.
    from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict
    old_weights = load_peft_weights(str(source / "researcher_candidate"), device="cpu")
    set_peft_model_state_dict(policy.model, old_weights, adapter_name="default")
    if policy.parameter_digest() != original_update["researcher_child_sha256"]:
        raise ValueError("Original researcher adapter bytes differ from its training receipt")
    raw_fitness = compare_researchers(policy, initial, policy.state(), fresh,
                                      training_state_hashes=training_hashes)
    raw_by_state = {row["state_sha256"]: row for row in raw_fitness["comparisons"]}
    ablations = []
    for row in fitness["comparisons"]:
        raw = raw_by_state[row["state_sha256"]]
        methods = {"raw_initial": raw["choices"]["parent"],
                   "raw_trained": raw["choices"]["candidate"],
                   "calibration_only": row["choices"]["parent"],
                   "calibrated_trained": row["choices"]["candidate"]}
        expected = {name: choice["expected_teaching_delta"] for name, choice in methods.items()}
        ablations.append({"state_sha256": row["state_sha256"], "methods": methods,
                          "calibration_only_gain": expected["calibration_only"] - expected["raw_initial"],
                          "training_over_calibration_gain": expected["calibrated_trained"] - expected["calibration_only"],
                          "total_gain_over_raw_initial": expected["calibrated_trained"] - expected["raw_initial"],
                          "gain_over_raw_trained": expected["calibrated_trained"] - expected["raw_trained"]})
    fitness["calibration_ablation"] = {
        "reference_sha256": initial_sha, "temperature": menu_temperature,
        "calibration_only_greedy_has_four_way_tie": True,
        "rows": ablations,
        **{key: sum(row[key] for row in ablations) / len(ablations)
           for key in ("calibration_only_gain", "training_over_calibration_gain",
                       "total_gain_over_raw_initial", "gain_over_raw_trained")}}
    fitness["learner_trials_root"] = str(source)
    (output / "researcher_fitness.json").write_text(json.dumps(fitness, indent=2) + "\n")
    tokenization = {}
    for arm in ARMS:
        ids = policy.tokenizer.encode(json.dumps({"menu": arm}), add_special_tokens=False)
        ids.append(policy.tokenizer.eos_token_id)
        tokenization[arm] = {"assistant_token_ids": ids, "assistant_token_count": len(ids)}
    (output / "menu_protocol.json").write_text(json.dumps({
        "reference_sha256": initial_sha, "temperature": menu_temperature,
        "protocol": update["menu_policy"], "tokenization": tokenization,
        "fresh_state_rewards_used_for_training": False,
        "learner_optimizer_steps_in_this_run": 0,
        "researcher_optimizer_steps": update["optimizer_steps"],
    }, indent=2) + "\n")
    policy.restore(candidate)
    manifest.update(base_checkpoint_sha256=base_hash, learner_trials_root=str(source),
                    researcher_only=True, final_audit_evaluated=False, research_dev_evaluated=True,
                    phases_executed=["cached_real_learner_trials", "researcher_update",
                                     "fresh_state_researcher_comparison"])
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": "researcher_only_complete", "optimizer_steps": update["optimizer_steps"],
                      "training_over_calibration_gain": fitness["mean_paired_difference"],
                      "learner_optimizer_steps": 0}), flush=True)
