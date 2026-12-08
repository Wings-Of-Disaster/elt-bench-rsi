"""Offline transport doubles, with actual DuckDB pipeline execution."""
import json
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import duckdb
import pandas as pd
import pytest

from elt_rlvr.environment import ELTEnvironment
from elt_rlvr.motherduck_warehouse import MotherDuckWarehouse, PROXY_KEYS, read_credentials
from elt_rlvr.preflight import readiness
from elt_rlvr.task import load_fixture
from elt_rlvr.warehouse import check_warehouse_credentials, warehouse_factory

ROOT = Path(__file__).resolve().parents[1]
CANARY = "motherduck_private_canary_5k29?&%with_reserved_symbols"


class FakeRemote:
    """Represent private cloud catalogs using real local in-memory databases."""
    def __init__(self, connect):
        self.native_connect = connect
        self.databases = {}
        self.created = []
        self.dropped = []
        self.connected_databases = []
        self.fail = None
        self.fail_drop_once = False
        self.fail_new_drops = False
        self.fail_drop_for = set()

    def connect(self, uri, *, config):
        assert config["allow_unsigned_extensions"] is False
        parsed = urlsplit(uri)
        options = parse_qs(parsed.query)
        assert options["motherduck_token"] == [CANARY]
        assert options["saas_mode"] == ["true"]
        database = parsed.path
        self.connected_databases.append(database)
        if database:
            assert options["attach_mode"] == ["single"]
            if self.fail == "data_connect":
                raise RuntimeError("driver connection error " + CANARY)
            return self.databases[database].cursor()
        return FakeControl(self)


class FakeControl:
    def __init__(self, driver):
        self.driver = driver
        self.closed = False

    def execute(self, sql):
        match = re.fullmatch(r'CREATE DATABASE "(elt_rlvr_[a-f0-9]{32})"', sql)
        if match:
            name = match[1]
            if self.driver.fail == "create_before":
                raise RuntimeError(CANARY)
            self.driver.databases[name] = self.driver.native_connect(":memory:")
            self.driver.created.append(name)
            if self.driver.fail_new_drops:
                self.driver.fail_drop_for.add(name)
            if self.driver.fail == "create_after":
                raise RuntimeError("ambiguous created response " + CANARY)
            return self
        match = re.fullmatch(r'DROP DATABASE IF EXISTS "(elt_rlvr_[a-f0-9]{32})"', sql)
        assert match, sql
        if self.driver.fail_drop_once:
            self.driver.fail_drop_once = False
            raise RuntimeError("broken control connection " + CANARY)
        name = match[1]
        if name in self.driver.fail_drop_for:
            raise RuntimeError("persistent drop error " + CANARY)
        connection = self.driver.databases.pop(name, None)
        if connection is not None:
            connection.close()
            self.driver.dropped.append(name)
        return self

    def close(self):
        self.closed = True


@pytest.fixture
def offline_cloud(tmp_path, monkeypatch):
    path = tmp_path / "private.json"
    path.write_text(json.dumps({"access_token": CANARY}))
    path.chmod(0o600)
    monkeypatch.setenv("MOTHERDUCK_CREDENTIALS_FILE", str(path))
    for key in PROXY_KEYS:
        monkeypatch.delenv(key, raising=False)
    remote = FakeRemote(duckdb.connect)
    monkeypatch.setattr(duckdb, "connect", remote.connect)
    return path, remote


def test_offline_cloud_load_sql_and_private_catalogs(offline_cloud):
    _, remote = offline_cloud
    first, second = MotherDuckWarehouse(), MotherDuckWarehouse()
    try:
        assert first.namespace != second.namespace
        first.load("source", pd.DataFrame({"id": [1, 2], "amount": [4, 5]}))
        first.execute("CREATE TABLE answer AS SELECT SUM(amount) total FROM source")
        assert first.fetch("answer").to_dict("records") == [{"total": 9}]
        with pytest.raises(Exception):
            second.fetch("answer")
        assert warehouse_factory("motherduck") is MotherDuckWarehouse
        check_warehouse_credentials("motherduck")
    finally:
        first.close()
        second.close()
    first.close()  # idempotent
    assert not remote.databases
    assert len(remote.created) == len(remote.dropped) == 2


@pytest.mark.parametrize("phase", ["create_before", "create_after", "data_connect"])
def test_constructor_failure_cleans_ambiguous_cloud_database_without_token(offline_cloud, phase):
    _, remote = offline_cloud
    remote.fail = phase
    with pytest.raises(RuntimeError) as error:
        MotherDuckWarehouse()
    assert CANARY not in str(error.value)
    assert not remote.databases
    assert remote.created == remote.dropped


def test_broken_cleanup_connection_retries_once(offline_cloud):
    _, remote = offline_cloud
    warehouse = MotherDuckWarehouse()
    remote.fail_drop_once = True
    warehouse.close()
    assert not remote.databases and warehouse.closed


def test_fresh_replay_uses_second_catalog_and_removes_both(offline_cloud):
    _, remote = offline_cloud
    task = load_fixture(ROOT / "fixtures/orders.json")
    env = ELTEnvironment(task, MotherDuckWarehouse)
    try:
        for action in json.loads((ROOT / "fixtures/orders_actions.json").read_text()):
            result = env.step(action)
        assert result.reward == 1 and env.verified_submission
        assert len(remote.created) == 2 and len(remote.dropped) == 1
    finally:
        env.close()
    assert not remote.databases and set(remote.created) == set(remote.dropped)


def test_agent_boundary_rejects_cross_catalog_network_and_redacts_tokens(offline_cloud, monkeypatch, tmp_path):
    _, remote = offline_cloud
    env = ELTEnvironment(load_fixture(ROOT / "fixtures/orders.json"), MotherDuckWarehouse)
    try:
        for sql in ("SELECT * FROM another_db.main.hidden",
                    "SELECT * FROM read_csv('/etc/passwd')",
                    "SELECT * FROM duckdb_secrets()"):
            result = env.step({"tool": "sql", "args": {"statement": sql}})
            assert "error" in result.observation
        encoded = env.warehouse.sensitive_values[-1]
        def fails(sql):
            raise RuntimeError("native internal connection " + encoded)
        monkeypatch.setattr(env.warehouse, "execute", fails)
        result = env.step({"tool": "sql", "args": {"statement": "SELECT 1"}})
        path = tmp_path / "trace.json"
        env.dump(path)
        assert CANARY not in json.dumps(result.observation) and encoded not in path.read_text()
    finally:
        env.close()
    assert not remote.databases


def test_credentials_permissions_and_proxy_guard_before_network(offline_cloud, monkeypatch):
    path, remote = offline_cloud
    path.chmod(0o644)
    with pytest.raises(ValueError, match="owner-only"):
        read_credentials(path)
    path.chmod(0o600)
    monkeypatch.setenv("HTTPS_PROXY", "http://unused-proxy-canary.invalid")
    with pytest.raises(RuntimeError, match="without proxy"):
        MotherDuckWarehouse()
    assert not remote.created and not remote.connected_databases


def test_motherduck_local_preflight_needs_no_snowflake_or_tinker_and_never_connects(offline_cloud, monkeypatch):
    path, remote = offline_cloud
    import elt_rlvr.preflight as module
    task = load_fixture(ROOT / "fixtures/orders.json")
    monkeypatch.setattr(module, "load_official", lambda *args, **kwargs: task)
    report = readiness(ROOT, ROOT, ["orders"], destination="motherduck", backend="local",
                       environ={"MOTHERDUCK_CREDENTIALS_FILE": str(path)})
    assert report["local_prerequisites_present"]
    assert report["environment_present"] == {"MOTHERDUCK_CREDENTIALS_FILE": True}
    assert "snowflake.connector" not in report["dependencies"]
    assert "tinker" not in report["dependencies"]
    assert CANARY not in json.dumps(report) and not remote.connected_databases


def test_failed_fresh_cleanup_stays_owned_and_group_retry_finishes_it(offline_cloud, tmp_path):
    import asyncio
    from types import SimpleNamespace
    pytest.importorskip("tinker_cookbook")
    from elt_rlvr.tinker_recipe import ELTGroup
    _, remote = offline_cloud
    task = load_fixture(ROOT / "fixtures/orders.json")
    env = ELTEnvironment(task, MotherDuckWarehouse)
    remote.fail_new_drops = True  # only the later fresh-replay database fails
    for action in json.loads((ROOT / "fixtures/orders_actions.json").read_text()):
        result = env.step(action)
    assert result.reward == 0 and not env.verified_submission
    assert len(remote.databases) == 2
    group = ELTGroup(task, "unused", "unused", "motherduck", 1, str(tmp_path), 40)
    wrapper = SimpleNamespace(core=env)
    group.envs = [wrapper]
    with pytest.raises(RuntimeError) as error:
        asyncio.run(group.cleanup())
    assert CANARY not in str(error.value)
    assert not env.closed and group.envs == [wrapper]
    assert len(remote.databases) == 1  # original closed, failed fresh retained
    pending_name = next(iter(remote.databases))
    assert group.cleanup_failures == [{"namespace": pending_name, "error_type": "RuntimeError"}]
    assert pending_name in str(error.value)
    remote.fail_drop_for.clear()
    asyncio.run(group.cleanup())
    assert not remote.databases and env.closed and group.envs == []
    assert sorted(remote.created) == sorted(remote.dropped)
    asyncio.run(group.cleanup())
    assert len(remote.dropped) == 2  # no repeated deletes of the successful core
