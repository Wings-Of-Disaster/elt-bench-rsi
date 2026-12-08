from elt_rlvr.audit_v2 import audit_v2_panel
from elt_rlvr.curriculum_tasks import task_digest,FAMILIES

def test_new_panel_is_frozen_disjoint_and_contains_no_public_answers():
    a=audit_v2_panel();b=audit_v2_panel()
    assert len(a)==64 and len({task_digest(t) for t in a})==64
    assert [task_digest(t) for t in a]==[task_digest(t) for t in b]
    assert all(t.metadata['split']=='final_audit' and 'gold' not in t.public() for t in a)
    assert all(t.metadata['seed']>=2100000 for t in a)

def test_balanced_public_formats_for_each_family():
    tasks=audit_v2_panel()
    for family in FAMILIES:
        rows=[t for t in tasks if t.metadata['family']==family]
        assert len(rows)==16
        assert sum(t.metadata['public_format']=='described_namespace' for t in rows)==8

def test_zero_member_groups_remain_in_evaluation_targets():
    rows=[t for t in audit_v2_panel() if t.metadata.get('boundary')=='all_members_blocked']
    assert len(rows)==4
    for t in rows:
        assert len(t.gold[t.targets[0]])==3
        assert sum(r['member_count']==0 and r['total_score']==0 for r in t.gold[t.targets[0]])==1
