import copy
import hashlib
import json
from types import SimpleNamespace

import pytest

from elt_rlvr.curriculum_tasks import (FAMILIES, curriculum_panel,
                                       make_curriculum_task, split_manifest)
from elt_rlvr.environment import ELTEnvironment
from elt_rlvr.teaching_trials import (ARMS, TeachingBundle, TrialBudget,
                                     bundle_from_episode, compare_researchers, digest, researcher_messages,
                                     menu_log_probs, menu_sequence_scores,
                                     run_four_trials, token_batches, update_researcher,
                                     validate_group_for_researcher)
from elt_rlvr.warehouse import DuckDBWarehouse


def host_test_sql(task, *, mutant=False):
    """Handwritten test solutions, never passed off as model generations."""
    table, *other = [s["table"] for s in task.sources.values()]
    target, = task.targets
    family = task.metadata["family"]
    if family == "version_status":
        where = "WHERE status IN ('paid','refunded')" if mutant else ""
        if mutant and task.metadata.get("variant") == "B":
            where = "WHERE status='cancelled'"  # wrong cancellation-priority rule
        return f"""CREATE TABLE {target} AS WITH r AS (
        SELECT *, ROW_NUMBER() OVER(PARTITION BY entity_id ORDER BY revision DESC,event_id DESC) n
        FROM {table} {where}) SELECT entity_id,
        CASE WHEN status='paid' THEN amount WHEN status='refunded' THEN -amount ELSE 0 END net_amount
        FROM r WHERE n=1"""
    if family == "join_multiplicity":
        if mutant:
            return f"""CREATE TABLE {target} AS SELECT h.customer_id,
            SUM(h.amount) total_amount, COALESCE(SUM(d.units),0) total_units
            FROM {table} h LEFT JOIN {other[0]} d ON h.order_id=d.order_id GROUP BY h.customer_id"""
        return f"""CREATE TABLE {target} AS WITH d AS (
        SELECT order_id,SUM(units) units FROM {other[0]} GROUP BY order_id)
        SELECT h.customer_id,SUM(h.amount) total_amount,COALESCE(SUM(d.units),0) total_units
        FROM {table} h LEFT JOIN d ON h.order_id=d.order_id GROUP BY h.customer_id"""
    if family == "asof_boundary":
        boundary = "<" if mutant else "<="
        return f"""CREATE TABLE {target} AS WITH r AS (
        SELECT o.order_id,o.quantity,p.unit_price,ROW_NUMBER() OVER(
          PARTITION BY o.order_id ORDER BY p.effective_day DESC,p.price_id DESC) n
        FROM {table} o LEFT JOIN {other[0]} p ON o.product_id=p.product_id
          AND p.effective_day {boundary} o.ordered_day)
        SELECT order_id,COALESCE(quantity*unit_price,0) total_price FROM r WHERE n=1"""
    predicate = (f"u.user_id NOT IN (SELECT blocked_user_id FROM {other[0]})" if mutant else
                 f"NOT EXISTS (SELECT 1 FROM {other[0]} b WHERE b.blocked_user_id=u.user_id)")
    return f"""CREATE TABLE {target} AS WITH g AS (SELECT DISTINCT group_id FROM {table}),
    a AS (SELECT u.group_id,COUNT(*) member_count,SUM(COALESCE(score,0)) total_score
          FROM {table} u WHERE {predicate} GROUP BY u.group_id)
    SELECT g.group_id,COALESCE(a.member_count,0) member_count,COALESCE(a.total_score,0) total_score
    FROM g LEFT JOIN a ON g.group_id=a.group_id"""


def execute(task, *, mutant=False):
    env = ELTEnvironment(task, DuckDBWarehouse)
    try:
        for source in task.sources:
            for action in ({"tool": "configure_load", "args": {"source_id": source, "mode": "replace"}},
                           {"tool": "run_load", "args": {"source_id": source}}):
                assert "error" not in env.step(action).observation
        assert "error" not in env.step({"tool": "sql", "args": {"statement": host_test_sql(task, mutant=mutant)}}).observation
        result = env.step({"tool": "submit", "args": {}})
        return {"task": task.name, "fresh_replay_verified": env.verified_submission,
                "task_reward": result.reward, "stop": "completed"}
    finally:
        env.close()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", [0, 1, 17])
def test_four_python_oracles_and_specific_wrong_sql(family, seed):
    task = make_curriculum_task(family, "inner_dev", seed)
    assert execute(task)["fresh_replay_verified"]
    assert not execute(task, mutant=True)["fresh_replay_verified"]
    public = json.dumps(task.public())
    assert '"gold"' not in public and '"rows"' not in public


def test_split_schema_and_instance_isolation_and_wrong_assignment():
    panels = {s: curriculum_panel(s, 2) for s in ("train", "training_probe", "inner_dev", "research_dev", "final_audit")}
    result = split_manifest(panels)
    assert len([r for panel in result["panels"].values() for r in panel]) == 40
    assert not result["operator_family_isolation"]
    with pytest.raises(ValueError, match="another split"):
        split_manifest({"inner_dev": panels["train"]})


def test_bundle_cannot_take_heldout_or_failed_episodes():
    task = make_curriculum_task("version_status", "inner_dev", 0, variant="A")
    episode = SimpleNamespace(core=SimpleNamespace(task=task, done=True, verified_submission=True),
                              task_reward=1, stop="completed", samples=[])
    with pytest.raises(ValueError, match="training episodes"):
        bundle_from_episode(episode, "A", "checkpoint")
    episode.core.task = make_curriculum_task("version_status", "train", 0, variant="A")
    episode.core.verified_submission = False
    with pytest.raises(ValueError, match="Fresh-replay"):
        bundle_from_episode(episode, "A", "checkpoint")


def sample_bundle(role, skill, *, completion=(1, 1, 1)):
    return TeachingBundle(role, role, f"train_{role}", "fixture_task", "fixture_parent",
                          "fixture_pipeline", (((skill,), completion),))


def test_failed_tool_targets_are_masked_and_recovery_context_is_preserved():
    task = make_curriculum_task("version_status", "train", 23, variant="A")
    env = ELTEnvironment(task, DuckDBWarehouse)
    try:
        source, = task.sources
        for action in (
                {"tool": "configure_load", "args": {"source_id": source, "mode": "replace"}},
                {"tool": "run_load", "args": {"source_id": source}},
                {"tool": "sql", "args": {"statement": "UPDATE missing_table SET x=1"}},
                {"tool": "sql", "args": {"statement": host_test_sql(task)}},
                {"tool": "submit", "args": {}}):
            env.step(action)
        assert env.verified_submission and "error" in env.trace[2]["observation"]
        # Test-only token IDs let us distinguish the failed target from the
        # subsequent valid correction, whose prompt still contains that target.
        samples = [{"prompt": [100, *range(i)], "completion": [20 + i]}
                   for i in range(len(env.trace))]
        episode = SimpleNamespace(core=env, task_reward=1, stop="completed", samples=samples)
        raw = bundle_from_episode(episode, "A", "same_parent")
        masked = bundle_from_episode(episode, "A", "same_parent", exclude_failed_actions=True)
        assert len(raw.samples) == 5 and len(masked.samples) == 4
        assert (22,) not in [c for _, c in masked.samples]
        assert masked.samples[2] == (tuple(samples[3]["prompt"]), (23,))
        assert raw.pipeline_sha256 == masked.pipeline_sha256
        assert raw.sha256 != masked.sha256
        budget = TrialBudget(tokens_per_slot=16, updates_per_slot=2)
        for bundle in (raw, masked):
            assert sum(len(c) for batch in token_batches(bundle, budget) for _, c in batch) == 16
        episode.samples.pop()
        with pytest.raises(ValueError, match="align with execution"):
            bundle_from_episode(episode, "A", "same_parent", exclude_failed_actions=True)
    finally:
        env.close()


def test_reasoning_teacher_distills_only_executed_json_into_student_protocol():
    from elt_rlvr.local_train import LOCAL_SYSTEM_PROMPT
    class ByteTokenizer:
        eos_token_id = 0
        def encode(self, text, **kwargs):
            return list(text.encode())
        def apply_chat_template(self, history, **kwargs):
            assert kwargs['enable_thinking'] is False
            assert history[0]['content'] == LOCAL_SYSTEM_PROMPT
            return self.encode(json.dumps(history))
    task = make_curriculum_task('version_status', 'train', 23, variant='A')
    env = ELTEnvironment(task, DuckDBWarehouse)
    messages = [{'role': 'system', 'content': 'teacher-only-private-instructions'},
                {'role': 'user', 'content': json.dumps(task.public())}]
    try:
        source, = task.sources
        actions = [
            {'tool': 'configure_load', 'args': {'source_id': source, 'mode': 'replace'}},
            {'tool': 'run_load', 'args': {'source_id': source}},
            {'tool': 'sql', 'args': {'statement': 'UPDATE missing SET x=1'}},
            {'tool': 'sql', 'args': {'statement': host_test_sql(task)}},
            {'tool': 'submit', 'args': {}}]
        for action in actions:
            observed = env.step(action).observation
            messages.extend([{'role': 'assistant', 'content':
                              '<think>private-thought-never-supervised</think>' + json.dumps(action)},
                             {'role': 'user', 'content': json.dumps(observed)}])
        episode = SimpleNamespace(core=env, task_reward=1, stop='completed', messages=messages,
                                  samples=[{'prompt': [1], 'completion': [2]} for _ in actions])
        bundle = bundle_from_episode(episode, 'A', 'parent', exclude_failed_actions=True,
                                     tool_tokenizer=ByteTokenizer())
        automatic_mask = bundle_from_episode(episode, 'A', 'parent', tool_tokenizer=ByteTokenizer())
        assert automatic_mask.sha256 == bundle.sha256
        assert len(bundle.samples) == 4
        for prompt, completion in bundle.samples:
            assert b'private-thought' not in bytes(prompt)
            assert b'teacher-only-private' not in bytes(prompt)
            assert completion[-1] == 0
            action = json.loads(bytes(completion[:-1]))
            assert action in actions and action != actions[2]
        assert sum(len(c) for batch in token_batches(bundle, TrialBudget(4096, 4))
                   for _, c in batch) == 4096
    finally:
        env.close()


def test_every_slot_scores_exactly_its_assistant_token_budget():
    bundle = sample_bundle("A", 0)
    batches = list(token_batches(bundle, TrialBudget(tokens_per_slot=14, updates_per_slot=2)))
    assert len(batches) == 2
    assert [sum(len(c) for p, c in b) for b in batches] == [7, 7]
    assert all(p == [0] and set(c) == {1} for batch in batches for p, c in batch)
    with pytest.raises(ValueError):
        list(token_batches(bundle, TrialBudget(tokens_per_slot=13, updates_per_slot=2)))


class TinySQLPolicy:
    """CPU integration fixture: learned selection between test-only SQL programs.

    It is not an LLM and its results are not benchmark/model performance.
    """
    def __init__(self):
        torch = pytest.importorskip("torch")
        self.torch = torch
        self.params = {"logits": torch.nn.Parameter(torch.zeros(3, 2))}

    def state(self):
        return {n: p.detach().clone() for n, p in self.params.items()}

    def restore(self, state):
        with self.torch.no_grad():
            for n, p in self.params.items():
                p.copy_(state[n])

    def parameter_digest(self):
        return hashlib.sha256(self.params["logits"].detach().numpy().tobytes()).hexdigest()

    def log_probs(self, prompt, completion):
        return self.params["logits"][prompt[0]].log_softmax(0)[completion]


def actual_fixture_group(tmp_path, *, evaluator_failure=False, initial_skill=None):
    policy = TinySQLPolicy()
    if initial_skill is not None:
        with policy.torch.no_grad():
            policy.params["logits"][initial_skill, 1] = .05
    tasks = [make_curriculum_task("version_status", "inner_dev", 0, variant="A"),
             make_curriculum_task("version_status", "inner_dev", 1, variant="B")]
    state = {"checkpoint_sha256": policy.parameter_digest(), "probe_sha256": "integration_fixture",
             "probe_split": "training_probe", "families": list(FAMILIES),
             "successes": [0, 0, 0, 0], "counts": [1, 1, 1, 1]}
    if initial_skill is not None:
        state["successes"][0] = 1
        state["counts"][0] = 2
    calls = []
    def evaluate(actor, folder):
        calls.append(str(folder))
        if evaluator_failure and len(calls) == 3:
            raise OSError("integration fixture infrastructure failure")
        return [execute(task, mutant=actor.params["logits"][i].argmax().item() == 0)
                for i, task in enumerate(tasks)]
    original = policy.parameter_digest()
    bundles = {"A": sample_bundle("A", 0), "B": sample_bundle("B", 1), "O": sample_bundle("O", 2)}
    try:
        result = run_four_trials(policy, bundles, evaluate, "integration_panel", digest(state),
                                 tmp_path / "trials", budget=TrialBudget(14, 2, .1))
    except OSError:
        assert policy.parameter_digest() == original
        raise
    assert policy.parameter_digest() == original
    return state, result


def test_actual_fair_forks_real_warehouse_scores_and_parent_restoration(tmp_path):
    state, group = actual_fixture_group(tmp_path)
    rewards = validate_group_for_researcher(group)
    assert rewards == {"00": 0, "A0": .5, "0B": .5, "AB": 1}
    assert group["interaction"] == 0  # additive fixture, no fabricated synergy
    assert all(r["assistant_tokens"] == 28 and r["optimizer_steps"] == 4 for r in group["receipts"])
    for arm in ARMS:
        update = json.loads((tmp_path / "trials" / arm / "optimizer_updates.json").read_text())
        assert update["optimizer_steps"] == 4 and update["assistant_tokens"] == 28
        assert update["child_sha256"] != update["parent_sha256"]
        assert all(u["gradient_norm"] > 0 for u in update["updates"])
    bad = copy.deepcopy(group)
    bad["receipts"][1]["assistant_tokens"] += 1
    with pytest.raises(ValueError, match="budget"):
        validate_group_for_researcher(bad)
    bad = copy.deepcopy(group)
    bad["receipts"][1]["delta"] = .9
    with pytest.raises(ValueError, match="Reward differs"):
        validate_group_for_researcher(bad)
    forged = copy.deepcopy(group)
    forged["receipts"][1]["after"]["exact_scores"] = [1, 1]
    forged["receipts"][1]["after"]["success_rate"] = 1
    forged["receipts"][1]["delta"] = 1
    with pytest.raises(ValueError, match="artifact differs"):
        validate_group_for_researcher(forged)


def test_infrastructure_failure_aborts_group_and_restores_parent(tmp_path):
    with pytest.raises(OSError):
        actual_fixture_group(tmp_path, evaluator_failure=True)
    failure = json.loads((tmp_path / "trials" / "incomplete.json").read_text())
    assert failure["status"] == "incomplete" and failure["completed_arms"] == ["00"]
    assert not (tmp_path / "trials" / "result.json").exists()


class TinyMenuTokenizer:
    eos_token_id = 4

    def apply_chat_template(self, messages, **kwargs):
        state = json.loads(messages[-1]["content"])
        return [10, *state["successes"], *state["counts"]]

    def encode(self, text, **kwargs):
        return [ARMS.index(json.loads(text)["menu"])]


class TinyResearchPolicy(TinySQLPolicy):
    def __init__(self):
        torch = pytest.importorskip("torch")
        self.torch = torch
        self.tokenizer = TinyMenuTokenizer()
        self.params = {"logits": torch.nn.Parameter(torch.zeros(4, 5))}

    def log_probs(self, prompt, completion):
        features = self.torch.tensor([1, *[k / n for k, n in zip(prompt[1:5], prompt[5:9])]], dtype=self.torch.float32)
        logits = self.params["logits"] @ features
        logp = logits.log_softmax(0)
        return self.torch.stack([logp[t] if t != 4 else logp.sum() * 0 for t in completion])


def test_researcher_update_uses_recorded_execution_gains_not_synthetic_rewards(tmp_path):
    state, group = actual_fixture_group(tmp_path)
    actor = TinyResearchPolicy()
    initial = actor.parameter_digest()
    result = update_researcher(actor, [(state, group)], learning_rate=.05)
    (tmp_path / "integration_fixture_researcher_update.json").write_text(json.dumps({
        "measurement_scope": "tiny CPU SQL-selector integration fixture, not an LLM experiment",
        "result": result}, indent=2) + "\n")
    assert result["optimizer_steps"] == 1 and initial != actor.parameter_digest()
    assert actor.params["logits"][3, 0] > actor.params["logits"][0, 0]
    assert result["fresh_state_fitness"] == "not_evaluated" and not result["researcher_promoted"]
    bad = dict(state, probe_split="final_audit")
    with pytest.raises(ValueError, match="training-probe"):
        researcher_messages(bad)


def test_researcher_makes_new_choices_on_real_new_learner_states(tmp_path):
    train_state, train_group = actual_fixture_group(tmp_path / "outer_train")
    actor = TinyResearchPolicy()
    parent = actor.state()
    update_researcher(actor, [(train_state, train_group)], learning_rate=.05)
    child = actor.state()
    states = [actual_fixture_group(tmp_path / f"fresh_{i}", initial_skill=i) for i in (0, 1)]
    result = compare_researchers(actor, parent, child, states,
                                 training_state_hashes={digest(train_state)})
    (tmp_path / "integration_fixture_researcher_fitness.json").write_text(json.dumps({
        "measurement_scope": "tiny CPU SQL-selector integration fixture, not an LLM experiment",
        "result": result}, indent=2) + "\n")
    assert result["state_count"] == 2 and result["unique_learner_checkpoints"] == 2
    assert result["unique_capability_profiles"] == 1  # no claim of two behavioral stages
    assert result["mean_paired_difference"] > 0 and not result["researcher_promoted"]
    assert result["mean_greedy_paired_difference"] == .5
    assert all(r["choices"]["parent"]["greedy_action"] == "00" and
               r["choices"]["candidate"]["greedy_action"] == "AB" for r in result["comparisons"])
    with pytest.raises(ValueError, match="training or repeated"):
        compare_researchers(actor, parent, child, states,
                             training_state_hashes={digest(states[0][0])})


def test_repeated_researcher_steps_preserve_frozen_reference_and_real_rewards(tmp_path):
    state, group = actual_fixture_group(tmp_path)
    actor = TinyResearchPolicy()
    result = update_researcher(actor, [(state, group)], learning_rate=.05, steps_per_state=4)
    assert result['optimizer_steps'] == 4
    assert [g['step_in_state'] for g in result['groups']] == [1, 2, 3, 4]
    expected = validate_group_for_researcher(group)
    assert all(g['rewards'] == expected for g in result['groups'])
    assert result['groups'][-1]['expected_reward_before'] > result['groups'][0]['expected_reward_before']
    assert not result['researcher_promoted']
    with pytest.raises(ValueError, match='Positive integer'):
        update_researcher(actor, [(state, group)], steps_per_state=0)


def test_capability_swap_keeps_real_trial_rewards_and_opaque_identity_fixed(tmp_path):
    states = [actual_fixture_group(tmp_path / "untrained"),
              actual_fixture_group(tmp_path / "one_skill", initial_skill=0)]
    actor = TinyResearchPolicy()
    parent = actor.state()
    with actor.torch.no_grad():
        actor.params["logits"][3, 1] = 2
    candidate = actor.state()
    observed = []
    original_template = actor.tokenizer.apply_chat_template
    def capture(messages, **kwargs):
        observed.append(json.loads(messages[-1]["content"]))
        return original_template(messages, **kwargs)
    actor.tokenizer.apply_chat_template = capture
    result = compare_researchers(actor, parent, candidate, states, training_state_hashes=set(),
                                 state_conditioning_diagnostic=True)
    diagnostic = result["capability_conditioning_diagnostic"]
    assert diagnostic["informative_states"] == 2
    assert diagnostic["parent_mean_actual_minus_swapped"] == 0
    assert diagnostic["candidate_mean_actual_minus_swapped"] != 0
    for i, comparison in enumerate(result["comparisons"]):
        rewards = validate_group_for_researcher(states[i][1])
        for choice in comparison["choices"].values():
            expected = sum(p * rewards[arm] for p, arm in
                           zip(choice["profile_swapped_probabilities"], ARMS))
            assert choice["profile_swapped_expected_teaching_delta"] == pytest.approx(expected)
    # Each actual/swapped prompt pair has exactly the same opaque identifiers.
    for actual, swapped in zip(observed[::2], observed[1::2]):
        assert actual["checkpoint_sha256"] == swapped["checkpoint_sha256"]
        assert actual["probe_sha256"] == swapped["probe_sha256"]
        assert actual["successes"] != swapped["successes"]


def test_fixed_reference_calibration_rejects_harmful_courses_with_real_execution_rewards(tmp_path):
    solver = TinySQLPolicy()
    with solver.torch.no_grad():
        solver.params["logits"][:, 1] = .05
    state = {"checkpoint_sha256": solver.parameter_digest(), "probe_sha256": "cpu_fixture_probe",
             "probe_split": "training_probe", "families": list(FAMILIES),
             "successes": [1, 1, 0, 0], "counts": [1, 1, 1, 1]}
    tasks = [make_curriculum_task("version_status", "inner_dev", i, variant=v)
             for i, v in enumerate(("A", "B"))]
    def evaluate(actor, folder):
        return [execute(task, mutant=actor.params["logits"][i].argmax().item() == 0)
                for i, task in enumerate(tasks)]
    bundles = {"A": sample_bundle("A", 0, completion=(0, 0, 0)),
               "B": sample_bundle("B", 1, completion=(0, 0, 0)), "O": sample_bundle("O", 2)}
    group = run_four_trials(solver, bundles, evaluate, "cpu_fixture_panel", digest(state),
                            tmp_path / "trials", budget=TrialBudget(14, 2, .1))
    assert validate_group_for_researcher(group) == {"00": 0, "A0": -.5, "0B": -.5, "AB": -1}
    actor = TinyResearchPolicy()
    with actor.torch.no_grad():
        actor.params["logits"][3, 0] = 8
    reference = menu_sequence_scores(actor, state).detach()
    initial_hash = actor.parameter_digest()
    assert menu_log_probs(actor, state).exp()[0] < .001
    assert actor.torch.allclose(menu_log_probs(actor, state, reference_scores=reference).exp(),
                               actor.torch.full((4,), .25))
    update = update_researcher(actor, [(state, group)], learning_rate=.05, steps_per_state=4,
                               calibrate_menu_prior=True)
    probabilities = menu_log_probs(actor, state, reference_scores=reference).exp()
    assert probabilities[0] > .25 and probabilities[3] < .25
    assert update["optimizer_steps"] == 4 and update["menu_reference_sha256"] == initial_hash
    assert all(g["reference_sequence_log_likelihoods"] == reference.tolist() for g in update["groups"])
    assert update["groups"][-1]["expected_reward_before"] > update["groups"][0]["expected_reward_before"]
