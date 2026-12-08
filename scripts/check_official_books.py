"""Offline loader/comparator smoke test, not a solved ELT/model benchmark.

Gold enters only this host-side diagnostic warehouse. No model, prompt, source
service, memory bank, or paid API is used. It deliberately cannot pass raw-source
verification and therefore never produces a verified training episode.
"""
from pathlib import Path
import json

import pandas as pd

from elt_rlvr.grading import grade
from elt_rlvr.task import load_official
from elt_rlvr.warehouse import DuckDBWarehouse


class UnavailableSources:
    def extract(self, source_id):
        raise RuntimeError("Source services are not part of this offline comparator test")


def main():
    root = Path(__file__).resolve().parents[1]
    task = load_official(root / "vendor/ELT-Bench", "books",
                         root / "vendor/ground_truth/gt_snowflake")
    warehouse = DuckDBWarehouse()
    try:
        for table in task.targets:
            warehouse.load(table, pd.DataFrame(task.gold[table]))
        correct = grade(task, warehouse, UnavailableSources())
        first_table = task.targets[0]
        wrong = pd.DataFrame(task.gold[first_table]).copy()
        wrong.iloc[0, 0] = "deliberately_incorrect_diagnostic_key"
        warehouse.load(first_table, wrong)
        corrupted = grade(task, warehouse, UnavailableSources())
    finally:
        warehouse.close()
    result = {
        "kind": "offline gold-loaded target comparator smoke check; not a model rollout or official benchmark score",
        "task": task.name,
        "sources_metadata": len(task.sources),
        "target_rows": {table: len(task.gold[table]) for table in task.targets},
        "gold_roundtrip_target_fraction": correct.target_fraction,
        "corrupted_target_fraction": corrupted.target_fraction,
        "raw_fraction": correct.raw_fraction,
        "fresh_replay_training_certificate": correct.target_exact,
        "public_keys": list(task.public()),
        "gold_in_prompt": False,
        "memory_accessed": False,
        "paid_services_used": False,
    }
    destination = root / "docs/official_books_offline_validation.json"
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    assert correct.target_fraction == 1
    assert corrupted.target_fraction < correct.target_fraction
    assert correct.raw_fraction == 0 and not correct.target_exact


if __name__ == "__main__":
    main()
