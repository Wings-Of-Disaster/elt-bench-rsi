"""Public task descriptions and host-only grading specifications."""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
import pandas as pd


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError("Invalid SQL identifier")
    return value


@dataclass(frozen=True)
class Task:
    name: str
    instruction: str
    # Model sees only source IDs, tables and field descriptions, never credentials.
    sources: dict[str, dict]
    targets: tuple[str, ...]
    gold: dict[str, list[dict]] = field(repr=False)
    metadata: dict = field(default_factory=dict)

    def public(self) -> dict:
        return {"task": self.name, "instruction": self.instruction,
                "sources": {k: {"table": v["table"], "kind": v["kind"],
                                 "columns": v.get("columns", [])}
                            for k, v in self.sources.items()},
                "targets": self.targets}


def load_fixture(path: str | Path) -> Task:
    payload = json.loads(Path(path).read_text())
    return Task(payload["name"], payload["instruction"], payload["sources"],
                tuple(payload["targets"]), payload["gold"], {"official": False})


def load_official(root: str | Path, name: str, gold_root: str | Path, *, destination="snowflake") -> Task:
    """Load a complete official Snowflake task, without exposing evaluator files.

    Source services must be provisioned by the official ELT-Bench setup first.
    Ground truth is loaded by the host and never included in the prompt.
    """
    identifier(name)
    if destination not in ("snowflake", "motherduck"):
        raise ValueError("Official loader supports Snowflake tasks and their MotherDuck port")
    root, gold_root = Path(root), Path(gold_root)
    config = yaml.safe_load((root / "elt-bench/snowflake" / name / "config.yaml").read_text())
    model = yaml.safe_load((root / "elt-bench/snowflake" / name / "data_model.yaml").read_text())
    sources = {}
    def add(kind, table, options):
        identifier(table)
        schema = root / "elt-bench/schemas" / name / f"{table}.csv"
        columns = list(csv.DictReader(schema.open())) if schema.exists() else []
        sources[f"{kind}.{table}"] = {"kind": kind, "table": table,
                                       "options": options, "columns": columns}
    for kind in ("postgres", "mongodb", "custom_api"):
        block = config.get(kind, {}).get("config", {})
        for table in block.get("tables", []):
            add(kind, table, {**block, "task": name})
    for spec in config.get("flat_files", []):
        add("flat_files", spec["table"], spec)
    for spec in config.get("aws_s3", {}).get("data", []):
        add("aws_s3", spec["table"], {**config["aws_s3"], **spec})
    targets = tuple(identifier(m["name"]) for m in model["models"])
    if set(targets) & {s["table"] for s in sources.values()}:
        raise ValueError("Source and target names collide; use a separate raw namespace adapter")
    gold = {}
    for table in targets:
        # Match the official evaluator's string and missing-value parsing on
        # BOTH sides; csv.DictReader would turn nulls into empty text instead.
        gold[table] = pd.read_csv(gold_root / name / f"{table}.csv",
                                  dtype=str, keep_default_na=True).to_dict("records")
    return Task(name, yaml.safe_dump(model, sort_keys=False), sources, targets, gold,
                {"official": True, "benchmark_root": str(root.resolve()),
                 "destination": destination, "source_task_destination": "snowflake",
                 "ported_destination": destination != "snowflake"})
