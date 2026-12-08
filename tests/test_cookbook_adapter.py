"""Exercise real Cookbook/Tinker types without calling the remote service."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("chz")
pytest.importorskip("tinker_cookbook")
import tinker

from elt_rlvr.environment import ELTEnvironment
from elt_rlvr.task import load_fixture
from elt_rlvr.tinker_recipe import Builder, ELTGroup, TinkerELTEnv, build_training_config
from elt_rlvr.experience import ExperienceStore
from elt_rlvr.warehouse import DuckDBWarehouse

ROOT = Path(__file__).resolve().parents[1]


class ByteRenderer:
    """Offline tokenizer/renderer test double, never a fake training service."""
    def build_generation_prompt(self, messages):
        return tinker.ModelInput.from_ints(list(json.dumps(messages).encode()))
    def get_stop_sequences(self):
        return [0]
    def parse_response(self, action):
        return {"role": "assistant", "content": bytes(action).decode()}, SimpleNamespace(is_clean=True)


def test_real_stepresult_contains_execution_reward(tmp_path):
    core = ELTEnvironment(load_fixture(ROOT / "fixtures/orders.json"), DuckDBWarehouse)
    env = TinkerELTEnv(core, ByteRenderer(), str(tmp_path))
    async def episode():
        ob, stop = await env.initial_observation()
        assert isinstance(ob, tinker.ModelInput)
        for action in json.loads((ROOT / "fixtures/orders_actions.json").read_text()):
            result = await env.step(list(json.dumps(action).encode()))
        assert result.episode_done and result.reward == 1
        assert result.metrics["grade/target_exact"] == 1
        assert Path(env.trace_path).exists()
    try:
        asyncio.run(episode())
    finally:
        core.close()


def test_builder_rejects_train_eval_task_overlap():
    builder = Builder(fixture=None, benchmark_root="unused", gold_root="unused",
                      task_names=("books",), heldout_tasks=("books",),
                      model="unused", renderer_name="unused", destination="snowflake",
                      group_size=2, batch_size=1, trace_dir="unused")
    with pytest.raises(ValueError, match="overlap"):
        asyncio.run(builder())


def test_fixture_diagnostic_cannot_silently_ignore_heldout_ids():
    builder = Builder(fixture=str(ROOT / "fixtures/orders.json"), benchmark_root=None,
                      gold_root=None, task_names=(), heldout_tasks=("eval",),
                      model="unused", renderer_name="unused", destination="duckdb",
                      group_size=2, batch_size=1, trace_dir="unused")
    with pytest.raises(ValueError, match="Fixture diagnostics"):
        asyncio.run(builder())


def test_malformed_model_action_consumes_turn_budget(tmp_path):
    core = ELTEnvironment(load_fixture(ROOT / "fixtures/orders.json"), DuckDBWarehouse, max_steps=1)
    env = TinkerELTEnv(core, ByteRenderer(), str(tmp_path))
    async def episode():
        first = await env.step(list(b"not json"))
        second = await env.step(list(b"not json"))
        assert not first.episode_done
        assert second.episode_done and second.reward == 0
    try:
        asyncio.run(episode())
    finally:
        core.close()


def test_real_training_config_constructs_without_service_calls(tmp_path):
    args = SimpleNamespace(fixture=str(ROOT / "fixtures/orders.json"),
                           benchmark_root=None, gold_root=None, tasks=[], heldout_tasks=[],
                           model="Qwen/Qwen3-8B", renderer="qwen3", destination="duckdb",
                           group_size=4, batch_size=1, max_turns=64, output=str(tmp_path),
                           learning_rate=1e-5, max_tokens=2048, steps=1, epochs=1)
    config = build_training_config(args)
    assert config.max_steps == 1
    assert config.async_config.loss_fn == "stable_reinforce"
    assert config.async_config.sampling_steps_ahead == 0


def test_group_freezes_siblings_and_commits_only_after_collection(tmp_path, monkeypatch):
    import elt_rlvr.tinker_recipe as recipe
    monkeypatch.setattr(recipe.tokenizer_utils, "get_tokenizer", lambda _: None)
    monkeypatch.setattr(recipe.renderers, "get_renderer", lambda *args: ByteRenderer())
    task = load_fixture(ROOT / "fixtures/orders.json")
    store = ExperienceStore(tmp_path / "bank.json", [task.name])
    def group(mode="read-write", split="train"):
        return ELTGroup(task, "unused", "unused", "duckdb", 2, str(tmp_path), 64,
                        experience_store=store, experience_mode=mode, split=split)
    async def run():
        g = group()
        try:
            envs = await g.make_envs()
            assert envs[0].experience_snapshot is envs[1].experience_snapshot
            assert envs[0].messages[0] == envs[1].messages[0]
            actions = json.loads((ROOT / "fixtures/orders_actions.json").read_text())
            for action in actions:
                await envs[0].step(list(json.dumps(action).encode()))
            assert store.snapshot().revision == 0
            # A different finished group may publish now; neither sibling sees
            # it, even though one of them has not yet produced any actions.
            store.commit_group([envs[0].core], "other-finished-group")
            assert store.snapshot().revision == 1
            assert envs[1].experience_snapshot.revision == 0
            assert "frozen bank revision" not in envs[1].messages[0]["content"]
            await envs[1].step(list(json.dumps({"tool": "submit", "args": {}}).encode()))
            completed = [SimpleNamespace(stop_reason="completed") for _ in envs]
            scores = await g.compute_group_rewards(completed, envs)
            assert scores[0][0] == 0  # Memory never adds reward.
            assert scores[0][1]["experience/group_verified_admissions"] == 1
            assert store.snapshot().revision == 2
            await g.compute_group_rewards(completed, envs)
            assert store.snapshot().revision == 2
        finally:
            await g.cleanup()
        for mode, split, expected_revision in [("read-only", "train", 2),
                                               ("write-only", "train", 0),
                                               ("off", "heldout", 0)]:
            h = group(mode, split)
            try:
                new_envs = await h.make_envs()
                assert new_envs[0].experience_snapshot.revision == expected_revision
                if expected_revision:
                    assert "frozen bank revision 2" in new_envs[0].messages[0]["content"]
                    for action in actions:
                        await new_envs[0].step(list(json.dumps(action).encode()))
                    scores = await h.compute_group_rewards(completed, new_envs)
                    assert scores[0][1]["experience/group_verified_admissions"] == 0
                    assert store.snapshot().revision == 2
            finally:
                await h.cleanup()
        assert store.snapshot().revision == 2  # Cleanup never writes experience.
    asyncio.run(run())


def test_builder_excludes_heldout_from_memory_and_sdk_config_exposes_mode(tmp_path, monkeypatch):
    from dataclasses import replace
    import elt_rlvr.tinker_recipe as recipe
    fixture = load_fixture(ROOT / "fixtures/orders.json")
    monkeypatch.setattr(recipe, "load_official", lambda root, name, gold, **kwargs: replace(fixture, name=name))
    builder = Builder(fixture=None, benchmark_root="unused", gold_root="unused",
                      task_names=("train",), heldout_tasks=("eval",), model="unused",
                      renderer_name="unused", destination="snowflake", group_size=2,
                      batch_size=1, trace_dir=str(tmp_path), experience_mode="read-write",
                      experience_path=str(tmp_path / "bank.json"))
    training, evaluation = asyncio.run(builder())
    assert training.groups[0].experience_store.training_tasks == ("train",)
    assert evaluation.groups[0].experience_store is None
    assert evaluation.groups[0].experience_mode == "off"
    assert evaluation.groups[0].split == "heldout"
    args = SimpleNamespace(fixture=str(ROOT / "fixtures/orders.json"),
                           benchmark_root=None, gold_root=None, tasks=[], heldout_tasks=[],
                           model="Qwen/Qwen3-8B", renderer="qwen3", destination="duckdb",
                           group_size=4, batch_size=1, max_turns=64, output=str(tmp_path),
                           learning_rate=1e-5, max_tokens=2048, steps=1, epochs=2,
                           experience_mode="read-write", experience_bank=str(tmp_path / "model.json"),
                           experience_limit=4)
    config = build_training_config(args)
    assert isinstance(config, recipe.train.Config)
    assert config.dataset_builder.experience_mode == "read-write"
    assert config.dataset_builder.experience_limit == 4


@pytest.mark.parametrize("overlap", [False, True])
def test_real_cookbook_repeated_evaluation_owns_environment_lists(tmp_path, monkeypatch, overlap):
    from tinker_cookbook.completers import TokensWithLogprobs
    from tinker_cookbook.rl.metric_util import RLTestSetEvaluator
    from elt_rlvr.tinker_recipe import Dataset
    import elt_rlvr.tinker_recipe as recipe

    monkeypatch.setattr(recipe.tokenizer_utils, "get_tokenizer", lambda _: None)
    monkeypatch.setattr(recipe.renderers, "get_renderer", lambda *args: ByteRenderer())
    warehouses = []

    def warehouse():
        instance = DuckDBWarehouse()
        warehouses.append(instance)
        return instance

    class ForbiddenBank:
        def snapshot(self, **kwargs):
            raise AssertionError("Held-out evaluation read the training bank")
        def commit_group(self, *args, **kwargs):
            raise AssertionError("Held-out evaluation wrote the training bank")

    class SubmitPolicy:
        async def __call__(self, observation, stop, **kwargs):
            await asyncio.sleep(0)
            tokens = list(b'{"tool":"submit","args":{}}')
            return TokensWithLogprobs(tokens, [0.0] * len(tokens))

    monkeypatch.setattr(recipe, "DuckDBWarehouse", warehouse)
    group = ELTGroup(load_fixture(ROOT / "fixtures/orders.json"), "unused", "unused",
                     "duckdb", 1, str(tmp_path), 64, experience_store=ForbiddenBank(),
                     experience_mode="read-write", split="heldout")
    evaluator = RLTestSetEvaluator(Dataset([group], 1), max_tokens=512, num_groups_to_log=0)

    async def run():
        if overlap:
            results = await asyncio.gather(*(evaluator.eval_token_completer(SubmitPolicy())
                                             for _ in range(2)))
        else:
            results = [await evaluator.eval_token_completer(SubmitPolicy()) for _ in range(2)]
        assert len(results) == 2

    asyncio.run(run())
    assert group.envs == []  # Cookbook shallow copies must not mutate their template.
    assert len(warehouses) == 4  # One live warehouse and one fresh grading replay per eval.
    assert len({instance.namespace for instance in warehouses}) == 4
    assert all(instance.closed for instance in warehouses)


def test_builder_rejects_official_training_on_fixture_destination(tmp_path):
    builder = Builder(fixture=None, benchmark_root="unused", gold_root="unused",
                      task_names=("books",), heldout_tasks=(), model="unused",
                      renderer_name="unused", destination="duckdb", group_size=2,
                      batch_size=1, trace_dir=str(tmp_path))
    with pytest.raises(ValueError, match="Official training requires a cloud warehouse destination"):
        asyncio.run(builder())


def test_group_does_not_admit_limit_stopped_trajectory_even_after_late_verification(tmp_path, monkeypatch):
    import elt_rlvr.tinker_recipe as recipe
    monkeypatch.setattr(recipe.tokenizer_utils, "get_tokenizer", lambda _: None)
    monkeypatch.setattr(recipe.renderers, "get_renderer", lambda *args: ByteRenderer())
    task = load_fixture(ROOT / "fixtures/orders.json")
    bank = ExperienceStore(tmp_path / "bank.json", [task.name])
    group = ELTGroup(task, "unused", "unused", "duckdb", 1, str(tmp_path), 64,
                     experience_store=bank, experience_mode="read-write")

    async def run():
        envs = await group.make_envs()
        try:
            for action in json.loads((ROOT / "fixtures/orders_actions.json").read_text()):
                await envs[0].step(list(json.dumps(action).encode()))
            assert envs[0].core.verified_submission is True
            # A timed-out asyncio.to_thread may finish its verifier after the
            # runner has already classified the trajectory as incomplete.
            scores = await group.compute_group_rewards(
                [SimpleNamespace(stop_reason="rollout_timeout")], envs)
            assert scores[0][1]["experience/group_verified_admissions"] == 0
            assert bank.snapshot().revision == 0
        finally:
            await group.cleanup()
    asyncio.run(run())


@pytest.mark.parametrize("failure_stage", ["warehouse", "renderer"])
def test_partial_group_initialization_cleans_up_prior_warehouses(tmp_path, monkeypatch, failure_stage):
    import elt_rlvr.tinker_recipe as recipe
    monkeypatch.setattr(recipe.tokenizer_utils, "get_tokenizer", lambda _: None)
    monkeypatch.setattr(recipe.renderers, "get_renderer", lambda *args: ByteRenderer())
    warehouses = []

    def warehouse():
        if failure_stage == "warehouse" and len(warehouses) == 1:
            raise RuntimeError("Second warehouse initialization failed")
        instance = DuckDBWarehouse()
        warehouses.append(instance)
        return instance

    real_adapter = recipe.TinkerELTEnv

    def adapter(*args, **kwargs):
        if failure_stage == "renderer" and len(warehouses) == 2:
            raise RuntimeError("Second prompt initialization failed")
        return real_adapter(*args, **kwargs)

    monkeypatch.setattr(recipe, "DuckDBWarehouse", warehouse)
    monkeypatch.setattr(recipe, "TinkerELTEnv", adapter)
    group = ELTGroup(load_fixture(ROOT / "fixtures/orders.json"), "unused", "unused",
                     "duckdb", 2, str(tmp_path), 64)
    with pytest.raises(RuntimeError, match="Second"):
        asyncio.run(group.make_envs())
    assert warehouses and all(item.closed for item in warehouses)
    assert group.envs == []


def test_cleanup_retains_only_failed_environments_and_reports_safe_details(tmp_path):
    task = load_fixture(ROOT / "fixtures/orders.json")
    group = ELTGroup(task, "unused", "unused", "motherduck", 2, str(tmp_path), 40)
    class Core:
        def __init__(self, namespace, fail):
            self.warehouse = SimpleNamespace(namespace=namespace)
            self.fail, self.calls = fail, 0
        def close(self):
            self.calls += 1
            if self.fail:
                raise RuntimeError("do not expose secret_canary_cleanup_7yx")
    good, bad = Core("elt_good", False), Core("elt_pending", True)
    good_wrapper, bad_wrapper = SimpleNamespace(core=good), SimpleNamespace(core=bad)
    group.envs = [good_wrapper, bad_wrapper]
    for _ in range(2):
        with pytest.raises(RuntimeError) as error:
            asyncio.run(group.cleanup())
        assert "secret_canary" not in str(error.value)
        assert group.envs == [bad_wrapper] and "elt_pending" in str(error.value)
    assert good.calls == 1 and bad.calls == 2
    bad.fail = False
    asyncio.run(group.cleanup())
    assert group.envs == [] and group.cleanup_failures == []
    assert good.calls == 1 and bad.calls == 3


def test_qwen_tool_protocol_default_does_not_consume_budget_with_thinking(monkeypatch):
    from elt_rlvr import tinker_recipe as recipe
    monkeypatch.setattr(recipe.model_info, 'get_recommended_renderer_name', lambda model: 'qwen3')
    assert recipe.renderer_for_tool_protocol('Qwen/Qwen3-8B') == 'qwen3_disable_thinking'
    assert recipe.renderer_for_tool_protocol('Qwen/Qwen3-8B', 'qwen3') == 'qwen3'


def test_other_model_protocol_defaults_remain_recommended(monkeypatch):
    from elt_rlvr import tinker_recipe as recipe
    monkeypatch.setattr(recipe.model_info, 'get_recommended_renderer_name', lambda model: 'llama3')
    assert recipe.renderer_for_tool_protocol('other-model') == 'llama3'
