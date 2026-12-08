"""Synthetic TRAIN cases with independent public-schema and source-ID formatting."""
from __future__ import annotations
from dataclasses import asdict
import yaml
from .task import Task
from .curriculum_tasks import make_curriculum_task


class ProtocolTransferTask(Task):
    def public(self):
        public = super().public()
        for index, source in enumerate(public['sources'].values()):
            source['kind'] = ('flat_files', 'custom_api')[index % 2]
            source['columns'] = [{'column_name': c, 'column_description': 'Input field '+c}
                                 for c in source['columns']]
        return public


def make_protocol_transfer_task(family: str, seed: int, *, semantic_names=False, split="train"):
    """Keep semantics/data/oracle unchanged; vary only the public input format."""
    task = make_curriculum_task(family, split, seed)
    columns = {'asof_boundary': ['order_id', 'total_price'],
               'null_predicates': ['group_id', 'member_count', 'total_score'],
               'join_multiplicity': ['customer_id', 'total_amount', 'total_units']}[family]
    sources = {('flat_files.' if index % 2 == 0 else 'custom_api.')+spec['table']: spec
               for index, spec in enumerate(task.sources.values())}
    data = asdict(task)
    if semantic_names:
        import re
        pairs = {'asof_boundary': ('orders', 'price_history', 'order_values'),
                 'null_predicates': ('members', 'suppression_list', 'group_summary'),
                 'join_multiplicity': ('purchases', 'purchase_items', 'customer_summary')}[family]
        names = {spec['table']: pairs[i] for i, spec in enumerate(sources.values())}
        names[task.targets[0]] = pairs[-1]
        sources = {('flat_files.' if i % 2 == 0 else 'custom_api.')+names[spec['table']]:
                   {**spec, 'table': names[spec['table']]} for i,spec in enumerate(sources.values())}
        instruction = task.instruction
        for old,new in names.items():
            instruction = re.sub(r'\b'+re.escape(old)+r'\b', new, instruction)
        data.update(targets=(pairs[-1],), gold={pairs[-1]: data['gold'][task.targets[0]]})
    else:
        instruction = task.instruction
    data.update(name='protocol_transfer_'+family+'_'+split+'_'+str(seed), sources=sources,
                instruction=yaml.safe_dump({'models': [{'name': data['targets'][0],
                    'description': instruction,
                    'columns': [{'name': c, 'description': 'Requested output field '+c} for c in columns]}]}, sort_keys=False),
                metadata={**task.metadata, 'public_schema_format': 'described_columns',
                          'source_identifier_format': 'kind.table', 'semantic_table_names': semantic_names, 'official': False})
    return ProtocolTransferTask(**data)
