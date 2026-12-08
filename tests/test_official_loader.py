"""Metadata tests use synthetic gold, never claim an official benchmark score."""
from pathlib import Path
import csv
import json

import pytest
import yaml

from elt_rlvr.task import load_official
from elt_rlvr.grading import grade
from elt_rlvr.warehouse import DuckDBWarehouse
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "vendor/ELT-Bench"


@pytest.mark.skipif(not BENCHMARK.exists(), reason="Run bootstrap to fetch pinned official metadata")
def test_books_public_input_contains_all_sources_but_no_private_options(tmp_path):
    models = yaml.safe_load((BENCHMARK / "elt-bench/snowflake/books/data_model.yaml").read_text())["models"]
    target = tmp_path / "books"
    target.mkdir()
    for model in models:
        with (target / f"{model['name']}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=[c["name"].strip() for c in model["columns"]])
            writer.writeheader()
            writer.writerow({c["name"].strip(): "synthetic_test_value" for c in model["columns"]})
    task = load_official(BENCHMARK, "books", tmp_path)
    assert len(task.sources) == 15
    assert set(task.targets) == {"authors", "customers", "publishers"}
    assert {s["kind"] for s in task.sources.values()} == {"postgres", "mongodb", "custom_api", "flat_files", "aws_s3"}
    public = json.dumps(task.public())
    assert "password" not in public
    assert "synthetic_test_value" not in public
    assert "connection_string" not in public
    assert "publisher_name" in public


def test_bad_official_task_path_rejected(tmp_path):
    with pytest.raises(ValueError, match="identifier"):
        load_official(BENCHMARK, "../../etc/passwd", tmp_path)


@pytest.mark.skipif(not BENCHMARK.exists(), reason="Run bootstrap to fetch pinned official metadata")
def test_official_csv_nulls_roundtrip_and_wrong_values_still_fail(tmp_path):
    # The official evaluator parses empty CSV fields and NA tokens as nulls.
    # Correct outputs must not lose credit because our gold loader used strings.
    target = tmp_path / "books"
    target.mkdir()
    for table, key in [("authors", "author_id"), ("customers", "customer_id"),
                       ("publishers", "publisher_id")]:
        (target / f"{table}.csv").write_text(f"{key},description\n1,\n2,NA\n3,actual text\n")
    task = load_official(BENCHMARK, "books", tmp_path)
    class NoLiveSources:
        def extract(self, source_id):
            raise RuntimeError("Offline comparator check")
    warehouse = DuckDBWarehouse()
    try:
        for table in task.targets:
            warehouse.load(table, pd.DataFrame(task.gold[table]))
        correct = grade(task, warehouse, NoLiveSources())
        assert correct.target_fraction == 1
        assert correct.raw_fraction == 0 and not correct.target_exact
        warehouse.execute("INSERT INTO publishers VALUES ('4', 'incorrect extra row')")
        incorrect = grade(task, warehouse, NoLiveSources())
        assert incorrect.target_fraction < 1
    finally:
        warehouse.close()
