"""Host-only execution grading. Expected values never enter observations."""
from __future__ import annotations

import importlib.util
import io
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

from .task import Task
from .warehouse import Warehouse


@dataclass(frozen=True)
class Grade:
    reward: float
    raw_fraction: float
    target_fraction: float
    target_exact: bool


def _canonical(value):
    if pd.isna(value) or value == "":
        return ("null", "")
    try:
        number = Decimal(str(value))
        if number.is_finite():
            return ("number", str(number.normalize()))
    except InvalidOperation:
        pass
    return ("text", str(value).strip().lower())


def frame_equal(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    """Strict multiset comparison; includes row multiplicity and empty schemas."""
    left, right = left.copy(), right.copy()
    left.columns = [str(c).lower() for c in left.columns]
    right.columns = [str(c).lower() for c in right.columns]
    if set(left.columns) != set(right.columns) or len(left) != len(right):
        return False
    columns = sorted(left.columns)
    def rows(frame):
        return sorted(tuple(_canonical(v) for v in row) for row in frame[columns].itertuples(index=False, name=None))
    return rows(left) == rows(right)


def grade(task: Task, warehouse: Warehouse, broker) -> Grade:
    raw_pass = 0
    for source_id, spec in task.sources.items():
        try:
            raw_pass += frame_equal(warehouse.fetch(spec["table"]), broker.extract(source_id))
        except Exception:
            pass
    raw_fraction = raw_pass / max(1, len(task.sources))
    matched, total, exact = 0, 0, True
    if task.metadata.get("official"):
        evaluator = Path(task.metadata["benchmark_root"]) / "evaluation/eva_stage2.py"
        spec = importlib.util.spec_from_file_location("elt_bench_official_stage2", evaluator)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        key_path = evaluator.parent / "sort_key.json"
        module.SORT_KEYS = module.load_sort_keys(str(key_path))
    for table in task.targets:
        expected = pd.DataFrame(task.gold[table])
        total += len(expected.columns)
        try:
            actual = warehouse.fetch(table)
            expected_columns = {str(c).lower() for c in expected.columns}
            actual_columns = {str(c).lower() for c in actual.columns}
            # Unexpected output columns are part of warehouse correctness.
            # Otherwise all expected columns can match, yielding reward 1
            # while the strict full-table verifier rejects the same output.
            total += len(actual_columns - expected_columns)
            schema_exact = (actual_columns == expected_columns
                            and len(actual.columns) == len(expected.columns))
            if task.metadata.get("official"):
                # Official comparator reads both sides from CSV as strings.
                actual = pd.read_csv(io.StringIO(actual.to_csv(index=False)), dtype=str)
                keys = module.table_keys(task.name, table)
                result = module.check_corretness(module.sort_by_keys(expected, keys),
                                                module.sort_by_keys(actual, keys), "typed")
                matched += len(result["matched"])
                exact &= bool(result["match"]) and schema_exact
            else:
                actual.columns = [str(c).lower() for c in actual.columns]
                expected.columns = [str(c).lower() for c in expected.columns]
                # Preserve row correspondence when awarding per-column credit.
                # Sorting every column separately would reward wrong key-value bindings.
                key = expected.columns[0]
                expected = expected.sort_values(key).reset_index(drop=True)
                actual = actual.sort_values(key).reset_index(drop=True)
                for col in expected.columns:
                    if col in actual and len(actual) == len(expected) and all(
                        _canonical(a) == _canonical(b) for a, b in zip(expected[col], actual[col])
                    ):
                        matched += 1
                exact &= frame_equal(expected, actual)
        except Exception:
            exact = False
    target_fraction = matched / max(1, total)
    # The small source term is awarded only after explicit submission and replay.
    return Grade(0.2 * raw_fraction + 0.8 * target_fraction, raw_fraction,
                 target_fraction, bool(exact and raw_fraction == 1))
