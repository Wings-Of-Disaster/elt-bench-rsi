"""Four execution-graded local task families with independent Python oracles.

Reference SQL is deliberately absent. Public instructions define semantics;
expected warehouse rows stay on the host. These are synthetic local tasks.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict

from .task import Task

FAMILIES = ("version_status", "join_multiplicity", "asof_boundary", "null_predicates")
SPLITS = ("training_probe", "train", "inner_dev", "research_dev", "final_audit")


def task_digest(task: Task) -> str:
    """Host identity binds public contract, actual source data, and oracle."""
    return hashlib.sha256(json.dumps(asdict(task), sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def make_curriculum_task(family: str, split: str, seed: int, *, variant="mixed") -> Task:
    if family not in FAMILIES or split not in SPLITS:
        raise ValueError("Unknown curriculum family or split")
    if variant not in ("mixed", "A", "B", "ordinary"):
        raise ValueError("Unknown teaching variant")
    if family != "version_status" and variant != "mixed":
        raise ValueError("Teaching variants apply only to version_status")
    # The split participates in generation: identical numeric seeds do not
    # silently duplicate source tables across training and audit pools.
    identity = f"{family}:{split}:{seed}:{variant}"
    rng = random.Random(identity)
    suffix = hashlib.sha256(identity.encode()).hexdigest()[:8]
    table = f"input_{suffix}"
    target = f"result_{suffix}"
    sources = {}

    def source(name, rows):
        if not rows:
            raise ValueError("Fixture needs a schema-bearing row")
        sources[f"fixture.{name}"] = {
            "kind": "fixture", "table": name,
            "columns": list(rows[0]), "rows": rows,
        }

    if family == "version_status":
        rows = []
        for entity in range(1, 9):
            old = "paid" if variant == "A" else "cancelled"
            new = "cancelled" if variant == "A" else "paid"
            if variant == "mixed" and entity % 2:
                old, new = new, old
            amount = rng.randint(7, 99)
            rows.extend([
                dict(event_id=entity * 3, entity_id=entity, revision=1,
                     status=old, amount=amount),
                dict(event_id=entity * 3 + 1, entity_id=entity, revision=2,
                     status=new, amount=amount + 3),
            ])
            if variant == "ordinary":
                rows[-2]["status"] = "paid"
            # Equal revision tie breaks cannot be replaced by MAX(status).
            if entity == 8 and variant == "mixed":
                rows.append(dict(event_id=entity * 3 + 2, entity_id=entity,
                                 revision=2, status="refunded", amount=amount + 5))
        rng.shuffle(rows)
        latest = {}
        for row in rows:
            entity = row["entity_id"]
            if entity not in latest or (row["revision"], row["event_id"]) > (
                    latest[entity]["revision"], latest[entity]["event_id"]):
                latest[entity] = row
        expected = [dict(entity_id=e, net_amount=r["amount"] *
                         {"paid": 1, "refunded": -1}.get(r["status"], 0))
                    for e, r in sorted(latest.items())]
        instruction = (f"Load all sources and create {target} with entity_id and net_amount, "
                       f"one row per entity in {table}. First select its greatest revision, "
                       "breaking ties by greatest event_id. Then paid contributes amount, "
                       "refunded contributes negative amount, all other statuses contribute 0. "
                       "Choose the latest record before interpreting its status.")
        source(table, rows)
    elif family == "join_multiplicity":
        detail = f"detail_{suffix}"
        rows = [dict(order_id=i, customer_id=(i - 1) // 2 + 1,
                     amount=rng.randint(10, 100)) for i in range(1, 9)]
        lines = [dict(line_id=i * 10 + j, order_id=i, units=rng.randint(1, 4))
                 for i in range(1, 9) for j in range(1, i % 3 + 2)]
        # One customer has orders with no lines; it still belongs in output.
        lines = [r for r in lines if r["order_id"] != 8]
        expected = []
        for customer in sorted({r["customer_id"] for r in rows}):
            orders = [r for r in rows if r["customer_id"] == customer]
            ids = {r["order_id"] for r in orders}
            expected.append(dict(customer_id=customer,
                                 total_amount=sum(r["amount"] for r in orders),
                                 total_units=sum(r["units"] for r in lines if r["order_id"] in ids)))
        instruction = (f"Load all sources and create {target} with customer_id, total_amount, "
                       f"total_units. The order-header table is {table}, line-detail table is {detail}. "
                       "For every customer sum each order's amount exactly once and all matching "
                       "line units. Orders without lines still count their amount and contribute "
                       "zero units. Return every customer appearing in the header table.")
        source(table, rows)
        source(detail, lines)
    elif family == "asof_boundary":
        prices = f"prices_{suffix}"
        rows = [dict(order_id=i, product_id=(i - 1) % 3 + 1,
                     ordered_day=[1, 5, 9, 10, 15, 20][(i - 1) % 6],
                     quantity=rng.randint(1, 4)) for i in range(1, 10)]
        revisions = []
        for product in range(1, 4):
            for day in (2, 5, 10, 20):
                revisions.append(dict(price_id=product * 100 + day,
                                      product_id=product, effective_day=day,
                                      unit_price=rng.randint(5, 30)))
            revisions.append(dict(price_id=product * 100 + 50, product_id=product,
                                  effective_day=10, unit_price=47))
        expected = []
        for order in rows:
            valid = [p for p in revisions if p["product_id"] == order["product_id"]
                     and p["effective_day"] <= order["ordered_day"]]
            selected = max(valid, key=lambda p: (p["effective_day"], p["price_id"])) if valid else None
            expected.append(dict(order_id=order["order_id"],
                                 total_price=selected["unit_price"] * order["quantity"] if selected else 0))
        instruction = (f"Load all sources and create {target} with order_id and total_price for "
                       f"every order in {table}. From {prices} choose the same product's price "
                       "with greatest effective_day less than or EQUAL to ordered_day, breaking "
                       "equal-day ties by greatest price_id. total_price is unit_price times "
                       "quantity. If no price is effective yet, return zero for that order.")
        source(table, rows)
        source(prices, revisions)
    else:
        blocked = f"blocked_{suffix}"
        rows = [dict(user_id=i, group_id=(i - 1) % 3 + 1,
                     score=None if i % 4 == 0 else rng.randint(1, 20))
                for i in range(1, 13)]
        bans = [dict(blocked_user_id=2), dict(blocked_user_id=7), dict(blocked_user_id=None)]
        excluded = {b["blocked_user_id"] for b in bans if b["blocked_user_id"] is not None}
        expected = []
        for group in sorted({r["group_id"] for r in rows}):
            eligible = [r for r in rows if r["group_id"] == group and r["user_id"] not in excluded]
            expected.append(dict(group_id=group, member_count=len(eligible),
                                 total_score=sum(r["score"] or 0 for r in eligible)))
        instruction = (f"Load all sources and create {target} with group_id, member_count, "
                       f"total_score. For each group in {table}, exclude users whose user_id "
                       f"equals a NON-NULL blocked_user_id in {blocked}. NULL blocked IDs block "
                       "nobody. Count every remaining member including those with NULL score. "
                       "Sum scores treating NULL as zero. Return groups even if no members remain.")
        source(table, rows)
        source(blocked, bans)

    return Task(f"curriculum_{family}_{split}_{seed}_{variant}", instruction,
                sources, (target,), {target: expected},
                {"official": False, "split": split, "family": family,
                 "seed": seed, "variant": variant, "contract_version": 1})


def curriculum_panel(split: str, per_family: int = 4, *, start_seed=0) -> list[Task]:
    if per_family < 1:
        raise ValueError("Positive per-family count required")
    return [make_curriculum_task(f, split, seed)
            for f in FAMILIES for seed in range(start_seed, start_seed + per_family)]


def split_manifest(panels: dict[str, list[Task]]) -> dict:
    """Enforce assigned splits and unique complete instance content."""
    seen_names, seen_content = set(), set()
    result = {}
    for split, tasks in panels.items():
        if split not in SPLITS or not tasks:
            raise ValueError("Known nonempty panel required")
        entries = []
        for task in tasks:
            if task.metadata.get("split") != split:
                raise ValueError("Task assigned to another split")
            content = hashlib.sha256(json.dumps(task.sources, sort_keys=True).encode()).hexdigest()
            if task.name in seen_names or content in seen_content:
                raise ValueError("Repeated instance across panels")
            seen_names.add(task.name)
            seen_content.add(content)
            entries.append({"task_id": task.name, "task_sha256": task_digest(task),
                            "source_sha256": content, "family": task.metadata["family"]})
        result[split] = entries
    # These families repeat across pools. This manifest claims instance/schema
    # disjointness, not a held-out operator-family extrapolation experiment.
    return {"contract_version": 1, "isolation": "instance_and_table_names",
            "operator_family_isolation": False, "panels": result}
