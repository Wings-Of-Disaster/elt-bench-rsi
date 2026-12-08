from pathlib import Path
import json

import pytest
from sqlglot.errors import ParseError

from elt_rlvr.environment import ELTEnvironment
from elt_rlvr.grading import frame_equal
from elt_rlvr.task import load_fixture
from elt_rlvr.warehouse import DuckDBWarehouse, validate_sql

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def env():
    instance = ELTEnvironment(load_fixture(ROOT / "fixtures/orders.json"), DuckDBWarehouse)
    yield instance
    instance.close()


def run_actions(env, actions=None):
    actions = actions or json.loads((ROOT / "fixtures/orders_actions.json").read_text())
    for action in actions:
        result = env.step(action)
    return result


def test_end_to_end_extract_load_transform_submit(env):
    result = run_actions(env)
    assert result.done
    assert result.reward == 1
    assert result.metrics["grade/target_exact"] == 1
    assert len(env.pipeline) == 3


def test_wrong_sql_gets_feedback_then_can_be_repaired(env):
    bad = env.step({"tool": "sql", "args": {"statement": "SELECT missing FROM nonexistent"}})
    assert "error" in bad.observation
    assert not bad.done and bad.reward == 0
    assert not env.pipeline
    assert run_actions(env).reward == 1


def test_no_free_reward_for_empty_submission(env):
    result = env.step({"tool": "submit", "args": {}})
    assert result.done and result.reward == 0


def test_configure_before_loading(env):
    result = env.step({"tool": "run_load", "args": {"source_id": "fixture.orders"}})
    assert "Configure" in result.observation["error"]
    assert not env.pipeline


def test_each_episode_starts_clean(env):
    assert run_actions(env).reward == 1
    other = ELTEnvironment(env.task, DuckDBWarehouse)
    try:
        assert other.warehouse.namespace != env.warehouse.namespace
        assert other.step({"tool": "submit", "args": {}}).reward == 0
    finally:
        other.close()


def test_second_submit_is_rejected(env):
    run_actions(env)
    with pytest.raises(RuntimeError, match="already ended"):
        env.step({"tool": "submit", "args": {}})


def test_grading_replays_fresh_state_instead_of_trusting_live_state(env):
    run_actions(env, json.loads((ROOT / "fixtures/orders_actions.json").read_text())[:-1])
    # Simulate an out-of-band mutation. It is not in the submitted pipeline.
    env.warehouse.execute("CREATE OR REPLACE TABLE customer_totals AS SELECT 99 AS bad")
    assert env.step({"tool": "submit", "args": {}}).reward == 1


def test_source_data_are_immutable_between_extracts(env):
    original = env.broker.extract("fixture.orders")
    changed = env.broker.extract("fixture.orders")
    changed.iloc[0, 2] = 999
    assert original.equals(env.broker.extract("fixture.orders"))


def test_public_observation_has_no_answers_or_source_rows(env):
    public = json.dumps(env.initial())
    assert "gold" not in public and "Ada" not in public and '"rows"' not in public


@pytest.mark.parametrize("sql", [
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM read_parquet('https://example.com/answers.parquet')",
    "ATTACH '/tmp/x.db' AS other",
    "INSTALL httpfs", "LOAD httpfs", "COPY orders TO '/tmp/answers.csv'",
    "SELECT * FROM other.orders", "SELECT * FROM db.schema.orders",
    "CREATE FUNCTION bad() AS 1", "DROP TABLE orders",
    "SELECT 1; SELECT 2", "CALL evil()", "SELECT getenv('TINKER_API_KEY')",
    "SELECT * FROM sqlite_scan('/etc/secret', 'answers')",
    "SELECT SYSTEM$SEND_EMAIL('anything')",
])
def test_sql_escape_attempts_rejected(sql):
    with pytest.raises((ValueError, ParseError)):
        validate_sql(sql, "duckdb")


@pytest.mark.parametrize("sql", [
    "SELECT evil.NVL(1, 2)", "SELECT public.IFF(1=1,2,3)",
    "CREATE TABLE a LOCATION '/tmp/answers' AS SELECT 1",
])
def test_snowflake_qualified_udfs_and_external_locations_rejected(sql):
    with pytest.raises(ValueError):
        validate_sql(sql, "snowflake")


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM orders",
    "CREATE OR REPLACE TABLE totals AS SELECT customer_id, SUM(amount) AS amount FROM orders GROUP BY customer_id",
    "WITH x AS (SELECT * FROM orders) SELECT * FROM x",
    "CREATE VIEW example AS SELECT COALESCE(SUM(amount), 0) AS total FROM orders",
])
def test_useful_sql_is_allowed(sql):
    assert validate_sql(sql, "duckdb")


def test_limits_do_not_award_unsubmitted_reward():
    limited = ELTEnvironment(load_fixture(ROOT / "fixtures/orders.json"), DuckDBWarehouse, max_steps=1)
    try:
        limited.step({"tool": "inspect", "args": {}})
        result = limited.step({"tool": "submit", "args": {}})
        assert result.done and result.reward == 0
    finally:
        limited.close()


def test_literal_wrong_rows_do_not_get_full_credit(env):
    actions = json.loads((ROOT / "fixtures/orders_actions.json").read_text())[:-2]
    run_actions(env, actions)
    env.step({"tool": "sql", "args": {"statement": "CREATE TABLE customer_totals AS SELECT 1 customer_id, 'Grace' customer_name, 9 total_amount UNION ALL SELECT 2, 'Ada', 20 UNION ALL SELECT 3, 'Lin', 0"}})
    result = env.step({"tool": "submit", "args": {}})
    assert result.reward < 1
    assert not result.metrics["grade/target_exact"]


def test_unknown_source_or_url_cannot_be_loaded(env):
    result = env.step({"tool": "configure_load", "args": {"source_id": "https://example.com/gold", "mode": "replace"}})
    assert result.observation["error"] == "Unknown source ID"


def test_wrong_aggregation_does_not_receive_full_reward(env):
    actions = json.loads((ROOT / "fixtures/orders_actions.json").read_text())
    actions[-2]["args"]["statement"] = actions[-2]["args"]["statement"].replace("SUM(o.amount)", "COUNT(o.amount)")
    result = run_actions(env, actions)
    assert 0 < result.reward < 1
    assert result.metrics["grade/raw_fraction"] == 1


def test_extra_output_column_cannot_receive_full_dense_reward(env):
    actions = json.loads((ROOT / "fixtures/orders_actions.json").read_text())[:-1]
    run_actions(env, actions)
    env.step({"tool": "sql", "args": {"statement":
        "CREATE OR REPLACE TABLE customer_totals AS SELECT *,1 AS extra_column FROM customer_totals"}})
    result = env.step({"tool": "submit", "args": {}})
    assert result.reward == pytest.approx(.8)
    assert result.metrics["grade/target_fraction"] == pytest.approx(.75)
    assert not env.verified_submission


@pytest.mark.parametrize("operation", ["load", "sql"])
@pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
def test_driver_errors_do_not_expose_configured_credentials(env, monkeypatch, operation, error_type):
    secret = "PRIVATE_DRIVER_ERROR_CANARY_371"
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", secret)
    env.task.sources["fixture.orders"]["options"] = {"password": secret}

    def fail(*args, **kwargs):
        raise error_type("Driver rejected configured password " + secret)

    if operation == "load":
        env.step({"tool": "configure_load", "args": {"source_id": "fixture.orders", "mode": "replace"}})
        monkeypatch.setattr(env.broker, "extract", fail)
        action = {"tool": "run_load", "args": {"source_id": "fixture.orders"}}
    else:
        monkeypatch.setattr(env.warehouse, "execute", fail)
        action = {"tool": "sql", "args": {"statement": "SELECT 1"}}
    result = env.step(action)
    assert "error" in result.observation
    assert secret not in json.dumps(env.initial())
    assert secret not in json.dumps(result.observation)
    assert secret not in json.dumps(env.trace)
