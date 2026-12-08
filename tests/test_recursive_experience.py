import json
from pathlib import Path
from dataclasses import replace
import pytest
from elt_rlvr.curriculum_tasks import make_curriculum_task
from elt_rlvr.recursive_experience import teacher_task,admission_challenges
from elt_rlvr.procedural_memory import rebind_pipeline
from elt_rlvr.teaching_validation import validate_teaching_pipeline


def test_original_model_program_handles_independent_transformed_train_contracts():
    specs=json.loads((Path(__file__).parents[1]/'fixtures/program_memory_sources.json').read_text())
    spec=next(r for r in specs['courses'] if r['role']=='B')
    original=make_curriculum_task(spec['family'],'train',spec['source_seed'],variant=spec['source_variant'])
    task=teacher_task('asof_boundary',980101)
    program=rebind_pipeline(original,spec['pipeline'],task)
    result=validate_teaching_pipeline(task,program,admission_challenges(task))
    assert result['admitted'] and result['passed']==3


def test_admission_contracts_change_blocked_ids_and_include_empty_groups():
    source=teacher_task('null_predicates',980102)
    challenges=admission_challenges(source)
    assert len(challenges)==3
    assert all(c.sources.keys()==source.sources.keys() and c.targets==source.targets for c in challenges)
    assert any(row['member_count']==0 for row in challenges[-1].gold[source.targets[0]])
    assert challenges[1].sources!=source.sources
    assert all('gold' not in c.public() for c in challenges)
    with pytest.raises(ValueError,match='TRAIN'):
        admission_challenges(replace(source,metadata={**source.metadata,'split':'final_audit'}))


def test_program_variant_counts_ignore_spacing_and_table_aliases():
    from elt_rlvr.recursive_experience import program_fingerprints
    a=program_fingerprints([{'sql':'CREATE TABLE result AS SELECT a.id FROM orders a'}])
    spacing=program_fingerprints([{'sql':'CREATE TABLE result  AS\n SELECT a.id  FROM orders a'}])
    alias=program_fingerprints([{'sql':'CREATE TABLE result AS SELECT b.id FROM orders b'}])
    assert a['raw']!=spacing['raw']
    assert a['whitespace_normalized']==spacing['whitespace_normalized']
    assert a['raw']!=alias['raw']
    assert a['table_alias_normalized']==alias['table_alias_normalized']


def test_public_contract_diagnostics_identify_omitted_input_group_without_oracle():
    from elt_rlvr.recursive_experience import public_contract_diagnostics
    feedback={'required_target_columns':['group_id','member_count','total_score'],
              'input_rows':{'members':[{'group_id':1},{'group_id':2}]},
              'model_own_output_rows':[{'group_id':2,'member_count':4,'total_score':0}]}
    result=public_contract_diagnostics(feedback)
    assert result['input_keys_missing_from_own_output']==[1]
    assert result['missing_required_columns']==[]
    assert 'gold' not in str(result) and 'SELECT' not in str(result)
