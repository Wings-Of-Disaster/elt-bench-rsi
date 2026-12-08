"""CPU-only integration of failed contract checks and model-revision plumbing."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from elt_rlvr.curriculum_tasks import make_curriculum_task
from elt_rlvr.environment import ELTEnvironment
from elt_rlvr.warehouse import DuckDBWarehouse, validate_sql


@pytest.mark.parametrize("teaching_only", [False, True])
@pytest.mark.parametrize('feedback_style', ['full', 'compact'])
def test_rejected_generated_pipeline_is_returned_as_feedback_before_admission(tmp_path, monkeypatch, teaching_only, feedback_style):
    script = Path(__file__).parents[1] / "scripts/run_teaching_rsi.py"
    spec = importlib.util.spec_from_file_location("admission_runner_fixture", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class FixturePolicy:
        def __init__(self, *args, **kwargs):
            pass
        def parameter_digest(self):
            return "fixture_adapter"
        def state(self):
            return {"fixture": 1}

    captured = []
    def collect_fixture(policy, tasks, output, **kwargs):
        episodes, rows = [], []
        for task in tasks:
            is_first_a = Path(output).parts[-2:] == ("A", "0")
            table = next(iter(task.sources.values()))["table"]
            target, = task.targets
            if is_first_a:
                sql = f"""CREATE TABLE {target} AS SELECT entity_id,
                SUM(CASE WHEN status='paid' THEN amount WHEN status='refunded' THEN -amount ELSE 0 END) net_amount
                FROM {table} WHERE (entity_id,revision,event_id) IN (
                SELECT entity_id,MAX(revision),MAX(event_id) FROM {table} GROUP BY entity_id) GROUP BY entity_id"""
            else:
                sql = f"""CREATE TABLE {target} AS WITH r AS (
                SELECT *,ROW_NUMBER() OVER(PARTITION BY entity_id ORDER BY revision DESC,event_id DESC) n FROM {table})
                SELECT entity_id,CASE WHEN status='paid' THEN amount WHEN status='refunded' THEN -amount ELSE 0 END net_amount
                FROM r WHERE n=1"""
            captured.append({"output": str(output), "suffix": kwargs.get("system_suffix", ""), "sql": sql})
            env = ELTEnvironment(task, DuckDBWarehouse)
            for source in task.sources:
                env.step({"tool": "configure_load", "args": {"source_id": source, "mode": "replace"}})
                env.step({"tool": "run_load", "args": {"source_id": source}})
            env.step({"tool": "sql", "args": {"statement": sql}})
            reward = env.step({"tool": "submit", "args": {}}).reward
            assert env.verified_submission
            samples = [{"prompt": [100, i], "completion": [200 + i]} for i in range(len(env.trace))]
            episodes.append(SimpleNamespace(core=env, task_reward=reward, stop="completed", samples=samples))
            rows.append({"task": task.name, "fresh_replay_verified": True})
        return episodes, rows

    class AdmissionComplete(Exception):
        pass
    def stop_at_trials(*args, **kwargs):
        raise AdmissionComplete
    monkeypatch.setattr(module, "LocalPolicy", FixturePolicy)
    monkeypatch.setattr(module, "checkpoint_identity", lambda _: "fixture_base")
    monkeypatch.setattr(module, "collect", collect_fixture)
    monkeypatch.setattr(module, "curriculum_panel", lambda split, count: [make_curriculum_task("version_status", split, 900)])
    monkeypatch.setattr(module, "run_four_trials", stop_at_trials)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    output = tmp_path / "admission"
    monkeypatch.setattr("sys.argv", [str(script), "--output", str(output), "--model", str(tmp_path),
                                     "--teaching-contract-checks", "--exclude-failed-teaching-actions"] +
                                    ['--teacher-feedback-style', feedback_style] +
                                    (["--teaching-only"] if teaching_only else []))
    if teaching_only:
        module.main()
        manifest = json.loads((output / "manifest.json").read_text())
        assert manifest["learner_optimizer_steps"] == manifest["researcher_optimizer_steps"] == 0
    else:
        with pytest.raises(AdmissionComplete):
            module.main()
    history = json.loads((output / "teaching_contract_A.json").read_text())
    assert len(history) == 2 and not history[0]["admitted"] and history[1]["admitted"]
    assert history[1]["passed"] == 4
    first, second = captured[:2]
    if feedback_style == 'full':
        assert validate_sql(first["sql"], "duckdb") in json.loads(
            second["suffix"].split("Previous pipeline SQL that you generated: ")[1].split("\n")[0])
        assert "independent_event_order" in second["suffix"] and "duplicated_history" in second["suffix"]
    else:
        assert 'Previous pipeline SQL' not in second['suffix']
        assert 'independent_event_order' in second['suffix']
    assert '"source_split": "train"' in second["suffix"]
    assert '"expected_rows"' in second["suffix"] and '"observed_rows"' in second["suffix"]
    assert "ROW_NUMBER" not in first["suffix"]
    # The evaluation probe keeps its original prompt without admission advice.
    if not teaching_only:
        assert captured[-1]["suffix"] == ""
