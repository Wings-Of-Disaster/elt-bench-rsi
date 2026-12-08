"""Deterministic local ELT tasks with host-only expected warehouse states."""
from __future__ import annotations

import random
from .task import Task


def make_task(seed: int, split: str, *, deduplicate: bool = True) -> Task:
    if split not in ('train', 'validation', 'test'):
        raise ValueError('Unknown split')
    rng = random.Random(seed)
    customers = [{'customer_id': i, 'customer_name': f'client_{seed}_{i}'}
                 for i in range(1, 7)]
    events = []
    record = 0
    for order_id in range(1, 19):
        customer = rng.randint(1, 5)
        for version in range(1, rng.randint(2, 4) if deduplicate else 2):
            record += 1
            events.append({'record_id': record, 'order_id': order_id,
                           'customer_id': customer, 'version': version,
                           'status': rng.choice(['paid', 'refunded', 'pending', 'cancelled']),
                           'amount': rng.randint(1, 30)})
    # Same version but different record ID tests deterministic tie breaking.
    if deduplicate:
        record += 1
        events.append({**events[-1], 'record_id': record, 'status': 'refunded', 'amount': 17})
    totals = {c['customer_id']: 0 for c in customers}
    latest = {}
    for row in events:
        key = row['order_id']
        if key not in latest or (row['version'], row['record_id']) > (latest[key]['version'], latest[key]['record_id']):
            latest[key] = row
    for row in latest.values():
        sign = {'paid': 1, 'refunded': -1}.get(row['status'], 0)
        totals[row['customer_id']] += sign * row['amount']
    instruction = (
        'Load both sources. Create customer_totals with exactly customer_id, '
        'customer_name, and net_amount for EVERY customer, including customers '
        'without orders. For each order_id first retain the row with greatest '
        'version, breaking equal-version ties by greatest record_id. Only AFTER '
        'deduplication, paid contributes +amount, refunded contributes -amount, '
        'and pending/cancelled contributes 0. Sum these contributions per customer, '
        'using 0 when there is no contribution. Do not filter to paid/refunded '
        'before choosing the latest order version. A newer cancelled version '
        'replaces an older paid version.'
    )
    sources = {
        'fixture.customers': {'kind': 'fixture', 'table': 'customers',
                              'columns': list(customers[0]), 'rows': customers},
        'fixture.order_events': {'kind': 'fixture', 'table': 'order_events',
                                'columns': list(events[0]), 'rows': events},
    }
    gold = {'customer_totals': [{**c, 'net_amount': totals[c['customer_id']]} for c in customers]}
    return Task(f'local_{split}_{seed}', instruction, sources, ('customer_totals',), gold,
                {'official': False, 'split': split, 'seed': seed})
