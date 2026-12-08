"""Offline readiness checks. Never connects to a model, warehouse or source."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from .task import load_official


WAREHOUSE_REQUIRED = {
    "duckdb": (),
    "snowflake": ("SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD",
                  "SNOWFLAKE_DATABASE", "SNOWFLAKE_WAREHOUSE", "SNOWFLAKE_ROLE"),
    "motherduck": ("MOTHERDUCK_CREDENTIALS_FILE",),
}
REQUIRED = ("TINKER_API_KEY", *WAREHOUSE_REQUIRED["snowflake"])


def readiness(benchmark_root, gold_root, tasks, *, environ=None,
              destination="snowflake", backend="tinker"):
    """Report presence, not credential values or remote validity."""
    environ = os.environ if environ is None else environ
    if destination not in WAREHOUSE_REQUIRED or backend not in ("tinker", "local"):
        raise ValueError("Unknown destination or model backend")
    required = (("TINKER_API_KEY",) if backend == "tinker" else ()) + WAREHOUSE_REQUIRED[destination]
    variables = {key: bool(environ.get(key, "").strip()) for key in required}
    modules = {"requests", "snowflake.connector" if destination == "snowflake" else "duckdb"}
    if backend == "tinker":
        modules.update(("tinker", "tinker_cookbook"))
    source_dependencies = {"postgres": "psycopg", "mongodb": "pymongo", "aws_s3": "boto3"}
    task_results = []
    for name in tasks:
        try:
            task = load_official(benchmark_root, name, gold_root,
                                 destination="motherduck" if destination == "motherduck" else "snowflake")
            modules.update(source_dependencies[s["kind"]] for s in task.sources.values()
                           if s["kind"] in source_dependencies)
            task_results.append({"task": name, "metadata_and_gold": True,
                                 "source_tables": len(task.sources),
                                 "target_tables": len(task.targets)})
        except Exception as exc:
            # Config/parser errors can include private connection values.
            task_results.append({"task": name, "metadata_and_gold": False,
                                 "error_type": type(exc).__name__})
    dependencies = {}
    for module in sorted(modules):
        try:
            dependencies[module] = importlib.util.find_spec(module) is not None
        except (ModuleNotFoundError, ValueError):
            dependencies[module] = False
    blockers = [f"Missing environment variable: {key}" for key, ok in variables.items() if not ok]
    if destination == "motherduck" and variables.get("MOTHERDUCK_CREDENTIALS_FILE"):
        from .motherduck_warehouse import PROXY_KEYS, read_credentials
        try:
            read_credentials(environ=environ)
        except Exception as exc:
            blockers.append("MotherDuck private credential file invalid: " + type(exc).__name__)
        if any(environ.get(key) for key in PROXY_KEYS):
            blockers.append("MotherDuck native client requires a process without proxy environment variables")
    blockers += [f"Missing dependency: {key}" for key, ok in dependencies.items() if not ok]
    blockers += [f"Task metadata/gold unavailable: {item['task']}" for item in task_results
                 if not item["metadata_and_gold"]]
    if not tasks:
        blockers.append("At least one official task is required")
    return {"kind": "offline preflight", "network_calls": 0,
            "destination": destination, "model_backend": backend,
            "credential_values_included": False,
            "environment_present": variables, "dependencies": dependencies,
            "benchmark_root": str(Path(benchmark_root).resolve()),
            "gold_root": str(Path(gold_root).resolve()), "tasks": task_results,
            "local_prerequisites_present": not blockers, "blockers": blockers,
            "remote_validation": {"source_services": "not tested",
                                  "warehouse_login_and_permissions": "not tested",
                                  "tinker_access_and_budget": "not tested"},
            "acceptance": {"official_credentialed_rollout": "no result",
                           "tinker_optimizer_step": "no result"}}
