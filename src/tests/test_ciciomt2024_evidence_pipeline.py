"""Independent evidence pipeline controls: fabricated captures only; no model/native execution.

Build reference receipts with the immutable historical B4 source, not the maintained copy.
Expected failures and membership are asserted independently of its verdicts.
"""
from dataclasses import replace
import copy
import hashlib
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from attacks.result import AttackResult
from ciciomt_evidence import pipeline
from ciciomt_evidence.pipeline import AttemptPlan, IndependentEvidence, ObservedResult
from ciciomt_evidence.barrier import require_scoring_release, require_action_release
from core.exceptions import ConfigurationError
from evaluator.engine import EvaluationEngine

from fixtures.ciciomt2024 import fixtures as f, capture as c, binding as b, interfaces as api

# Fabricated test-only statistics, independent of any previous model checkpoint.
STATS = b'{"mean":[64,2500,0.25,5000,5,64],"std":[128,5000,0.5,16000,8,12]}'
STATS_PIN = hashlib.sha256(STATS).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def envelope(context):
    """Separate fictional actors; metadata binding only, not real identity."""
    domain = 'CONTROLLED_NON_TRAFFIC_EVIDENCE'
    p = dict(schema='b8_receipt_v1', domain=domain, role='producer',
             actor_id='fixture:producer', context=copy.deepcopy(context))
    v = dict(schema='b8_receipt_v1', domain=domain, role='verifier',
             actor_id='fixture:verifier', context=copy.deepcopy(context),
             producer_receipt_sha256=sha(canonical(p)), verdict='VERIFIED_METADATA_ONLY')
    reg = dict(schema='b8_registration_v1', domain=domain, context=context,
               actors=[dict(actor_id=r['actor_id'], role=r['role'], scopes=[context['scope']]) for r in (p, v)],
               revoked_actor_ids=[], receipt_sha256=dict(producer=sha(canonical(p)), verifier=sha(canonical(v))))
    rb = canonical(reg)
    bundle = dict(schema='b8_bundle_v1', domain=domain, registration_sha256=sha(rb),
                  producer_receipt=p, verifier_receipt=v)
    return rb, canonical(bundle)


def make_fixture(method='DeepRed', rows=None, changed=None, *, pairs=None, editable=(),
                 retime=False, insert=False, first=0, label='one', native_override=None,
                 native_failed=False, root_override=None, relation_override=None, endpoint=(f.A, 1234)):
    rows = rows if rows is not None else (f.ack_flow() if method == 'Mirage' else [(0, f.udp()), (1, f.udp()), (2, f.udp(src=f.C, dst=f.D))])
    changed = rows if changed is None else changed
    aid = 'fixture:attempt-' + label
    namespace = 'fixture:source-' + label
    source, candidate = f.pcap(rows), f.pcap(changed)
    s = c.parse(source, namespace, 'source'); t = c.parse(candidate, aid, 'candidate')
    policy = b.scope(s, c.reconstruct(s), method, first, editable=editable,
                     protected_retime=retime, insert=insert)
    if root_override:
        root_override(policy)
    pairs = [[i, i] for i in range(min(len(rows), len(changed)))] if pairs is None else pairs
    relation = b.evidence_relation(s, t, policy, pairs, 'EXACT_NOOP_ORDINAL' if source == candidate and pairs == [[i,i] for i in range(len(rows))] else 'CONTROLLED_FIXTURE_TRACE')
    if relation_override:
        relation_override(relation)
    native_source = f.pcap([rows[i] for i in policy['F']])
    target_slots = [j for i,j in pairs if i in policy['F'] and 0 <= j < len(changed)]
    target_slots += [i for i in range(len(changed)) if i not in {j for _,j in pairs}]
    native_candidate = f.pcap([changed[i] for i in target_slots])
    receipt = api.qualify_capture_pair(source, candidate, source_namespace=namespace,
                 attempt_namespace=aid, root=policy, root_pin=c.pin(policy), relation=relation,
                 relation_pin=c.pin(relation), method=method, endpoint=endpoint,
                 native_source=native_source, native_candidate=native_candidate)
    rb = canonical(receipt)
    context = dict(root_id='fixture:owner', root_epoch=1, assignment_id='fixture:P6',
                   attempt_id=aid, scope='fixture:metadata-review', source_sha256=sha(source),
                   artifact_sha256=sha(candidate), normalization_sha256=sha(STATS),
                   provenance_sha256=sha(rb), occurrence_relation_sha256=c.pin(relation),
                   protection_policy_sha256=c.pin(policy))
    for key in ('code','configuration','schema','split'):
        context[key+'_sha256'] = sha(('test-only '+key).encode())
    reg, bundle = envelope(context)
    plan = AttemptPlan(aid, method, namespace, sha(source), first, endpoint)
    ind = IndependentEvidence(source, candidate, native_source, native_candidate, canonical(policy),
            c.pin(policy), canonical(relation), c.pin(relation), rb, reg, sha(reg), context)
    result = AttackResult(adversarial=None, raw_adversarial=[native_candidate if native_override is None else native_override],
                          intrinsic_feasible_mask=np.array([not native_failed], dtype=np.bool_),
                          metadata={'attack_admitted': True}, success_mask=np.array([True]))
    return plan, ObservedResult(result, bundle), ind


def run(fixture, stats=STATS):
    plan, result, ind = fixture
    answer = pipeline.review_attempts([plan], [(plan.attempt_id,result)],
        {} if ind is None else {plan.attempt_id: ind}, fixture_statistics=(stats, STATS_PIN))
    assert answer['attempted'] == 1 and sum(answer['outcomes'].values()) == 1
    assert answer['actual_eligible'] == answer['scored'] == 0
    assert answer['gates']['real_admission'] == 'REAL_ADMISSION_HOLD'
    assert answer['gates']['cnn_scoring'] == 'CNN_SCORING_NOT_AUTHORIZED'
    assert answer['gates']['native_T30'] == 'NOT_RUN'
    return answer['rows'][0]


@pytest.mark.parametrize('method', ['DeepRed','Mirage'])
def test_noop_full_rehearsal(method):
    row = run(make_fixture(method))
    assert row['outcome'] == 'NO_OP', row['reasons']
    assert row['authority']['decision'] == 'PASS_CONTROLLED_BINDINGS'
    assert row['numerical']['decisions'] == dict(representation='PASS', benchmark='PASS', method_feasibility='PASS_BOUNDED_FIXTURE')
    assert row['authorization']['counts']['RETAINED'] == len(row['source']['entries'])
    assert row['selected'] == row['descendants'][0]['id']
    assert row['window']['occupied'][:2] == [True, True]
    assert row['window']['applicable'][0][3:5] == ([False, False] if method == 'DeepRed' else [True, True])
    assert row['window']['physical64_bits'][0][1] == 0


@pytest.mark.parametrize('method', ['TANTRA','DummyPCAPMutator'])
def test_mapping_only_never_physical(method):
    row = run(make_fixture(method, native_override=[{'timestamp': 0.0, 'direction':0, 'payload':b'x'}]))
    assert row['outcome'] == 'EVIDENCE_HOLD'
    assert 'NATIVE_MAPPING_OR_PATH_ONLY_PHYSICAL_HOLD' in row['reasons']
    assert row['selected'] is not None
    assert row['numerical'] is None


@pytest.mark.parametrize('case,expected', [
    ('changed','PROTECTED_BYTES_OR_METADATA'),('deleted','ORIGINAL_UNACCOUNTED_OR_DELETED'),
    ('duplicate_parent','DUPLICATE_LINEAGE'),('duplicate_candidate','DUPLICATE_LINEAGE'),
    ('insert_unscoped','INSERTION_NOT_SCOPED'),('context_mutation','PROTECTED_BYTES_OR_METADATA'),
    ('context_retime','CONTEXT_RETIMED'),('protected_retime','PROTECTED_RETIME_NOT_SCOPED'),
    ('reorder','PROTECTED_CANONICAL_ORDER'),('cross_partition_order','PROTECTED_UNION_CANONICAL_ORDER'),
    ('invented_lineage','UNVERIFIED_LINEAGE'),('scope_tamper','ROOT_MISMATCH'),
])
def test_protection_and_lineage(case, expected):
    rows = [(0,f.udp(ident=1)),(10,f.udp(ident=2)),(20,f.udp(src=f.C,dst=f.D,ident=3))]
    changed = list(rows); kwargs = {}
    if case=='changed': changed[0] = (0,f.udp(b'different'))
    elif case=='deleted': changed.pop(1); kwargs['pairs']=[[0,0],[2,1]]
    elif case=='duplicate_parent': kwargs['pairs']=[[0,0],[0,1],[2,2]]
    elif case=='duplicate_candidate': kwargs['pairs']=[[0,0],[1,0],[2,2]]
    elif case=='insert_unscoped': changed.append((21,f.udp()))
    elif case=='context_mutation': changed[2]=(20,f.udp(b'changed',src=f.C,dst=f.D))
    elif case=='context_retime': changed[2]=(21,rows[2][1])
    elif case=='protected_retime': changed[0]=(1,rows[0][1])
    elif case=='reorder': changed[0]=(11,rows[0][1]); kwargs['retime']=True
    elif case=='cross_partition_order': changed[1]=(21,rows[1][1]); kwargs['retime']=True
    elif case=='invented_lineage': kwargs['relation_override']=lambda r:r.update(basis='CANDIDATE_INVENTED')
    elif case=='scope_tamper': kwargs['root_override']=lambda r:r.update(Vp=[])
    row = run(make_fixture(rows=rows,changed=changed,**kwargs))
    assert row['outcome']=='UNAUTHORIZED', row['reasons']
    assert expected in row['reasons']
    assert row['candidate'] is not None and row['numerical'] is None


@pytest.mark.parametrize('gap,descendants', [(60_000_000,1),(60_000_001,2)])
def test_timeout_strict_and_no_fallback(gap,descendants):
    rows=[(0,f.udp()),(1_000_000,f.udp()),(2_000_000,f.udp())]
    changed=rows[:2]+[(rows[1][0]+gap,rows[2][1])]
    row=run(make_fixture(rows=rows,changed=changed,editable=[2]))
    assert len(row['descendants'])==descendants, row['reasons']
    assert row['selected']==row['descendants'][0]['id']
    assert row['outcome']=='VALID_BUT_UNSCORABLE', row['reasons']
    if descendants==2:
        assert row['descendants'][0]['members']==[0,1]
        assert row['descendants'][1]['members']==[2]
        assert row['nonselected'][0]['reason']=='LATER_DESCENDANT_NO_FALLBACK'
        assert row['authorization']['counts']['DELETED']==0


def test_merge_preserves_context_overlap():
    rows=[(0,f.udp()),(60_000_001,f.udp())]
    changed=[(1,rows[0][1]),rows[1]]
    row=run(make_fixture(rows=rows,changed=changed,editable=[0]))
    assert row['descendants'][0]['context_overlap']==[1]
    assert 'TARGET_CONTEXT_MERGE_HOLD' in row['reasons']
    assert row['outcome']=='VALID_BUT_UNSCORABLE'


def test_suffix_refresh_and_full_accounting():
    rows=[(i*1_000_000,f.udp()) for i in range(102)]
    rows.append((160_000_000,f.udp())) # 59s since overflow packet, 61s since packet 99
    row=run(make_fixture(rows=rows))
    flow=row['candidate']['flows'][0]
    assert (flow['observed'],flow['stored'],flow['visible'])==(103,100,20)
    assert flow['stored_only']==list(range(20,100))
    assert flow['overflow']==[100,101,102]
    assert len(row['candidate']['flows'])==1
    assert row['outcome']=='NO_OP',row['reasons']


def test_context_first_nonzero_target_and_anchor():
    rows=[(0,f.udp(src=f.C,dst=f.D)),(1,f.udp()),(2,f.udp(src=f.B,dst=f.A,sport=80,dport=1234))]
    row=run(make_fixture(rows=rows,first=1))
    assert row['selected']==row['candidate']['flows'][1]['id']
    assert [r[2] for r in row['candidate']['flows'][1]['physical']]==[0.,1.]
    assert row['outcome']=='NO_OP',row['reasons']


def test_out_of_benchmark_is_not_representation_invalid():
    row=run(make_fixture(rows=[(0,f.udp(b'x'*1500)),(1,f.udp())]))
    assert row['numerical']['decisions']['representation']=='PASS',row['reasons']
    assert row['numerical']['decisions']['benchmark']=='OUT_OF_PROFILE'
    assert row['outcome']=='VALID_BUT_UNSCORABLE'


@pytest.mark.parametrize('case,reason', [
    ('missing_registry','MISSING_INDEPENDENT_REGISTRY_ENTRY'),('missing_bundle','MISSING_EVIDENCE_BUNDLE'),
    ('bad_root','INDEPENDENT_PIN_MISMATCH'),('bad_relation','INDEPENDENT_PIN_MISMATCH'),
    ('bad_receipt','CONTRADICTORY_OR_MISSING_INDEPENDENT_RECEIPT'),
    ('bad_statistics','STATISTICS_IDENTITY_MISMATCH'),('bad_source','SOURCE_IDENTITY_MISMATCH'),
    ('bad_candidate_slot','NATIVE_OBSERVATION_MISMATCH'),('self_authorized','CANDIDATE_SELF_AUTHORIZATION'),
    ('replayed_bundle','ENVELOPE_ROOT_BINDING_MISMATCH'),('bad_context','AUTHORITY_EVIDENCE_CONTEXT_MISMATCH'),
    ('missing_physical','NATIVE_MAPPING_OR_PATH_ONLY_PHYSICAL_HOLD'),
])
def test_missing_or_contradictory_authority(case,reason):
    p,r,i=make_fixture(); stats=STATS
    if case=='missing_registry': i=None
    elif case=='missing_bundle': r=replace(r,metadata_bundle=None)
    elif case=='bad_root': i=replace(i,policy_sha256='0'*64)
    elif case=='bad_relation': i=replace(i,relation_sha256='0'*64)
    elif case=='bad_receipt': i=replace(i,independent_receipt=b'{}')
    elif case=='bad_statistics': stats=STATS+b'\n'
    elif case=='bad_source': p=replace(p,source_sha256='0'*64)
    elif case=='bad_candidate_slot': r.attack_result.raw_adversarial=[f.pcap([(0,f.udp(b'bad'))])]
    elif case=='self_authorized':
        bundle=json.loads(r.metadata_bundle);bundle['authority_verified']=True;r=replace(r,metadata_bundle=canonical(bundle))
    elif case=='replayed_bundle': r=replace(r,metadata_bundle=make_fixture(label='different')[1].metadata_bundle)
    elif case=='bad_context': i=replace(i,expected_context={**i.expected_context,'artifact_sha256':'0'*64})
    elif case=='missing_physical': r.attack_result.raw_adversarial=['/must/not/be/opened.pcap']
    row=run((p,r,i),stats)
    assert row['outcome'] in ('EVIDENCE_HOLD','UNAUTHORIZED'),row['reasons']
    assert reason in row['reasons']


@pytest.mark.parametrize('mode', ['encoding','padding','occupancy','applicability','precision','zero_sign','physical'])
def test_numerical_negative_at_integration_boundary(monkeypatch, mode):
    original=pipeline.qualify_numerical_contract
    def mutation(physical,normalized,occupied,**kw):
        physical=physical.copy(); normalized=normalized.copy(); occupied=occupied.copy()
        if mode=='encoding': normalized[0,0]+=1
        elif mode=='padding': physical[-1,2]=0
        elif mode=='occupancy': occupied[-1]=True
        elif mode=='applicability': kw['applicability']=kw['applicability'].copy();kw['applicability'][0,3]=True
        elif mode=='precision': physical=physical.astype(np.float32)
        elif mode=='zero_sign': physical[0,1]=-0.
        elif mode=='physical': physical[0,0]+=1
        return original(physical,normalized,occupied,**kw)
    monkeypatch.setattr(pipeline,'qualify_numerical_contract',mutation)
    row=run(make_fixture())
    assert row['outcome'] in ('NUMERICAL_INVALID','EVIDENCE_HOLD'),row['reasons']
    assert row['numerical']['decisions']['representation']!='PASS'


def test_attempt_ledger_and_replay():
    a=make_fixture(label='a'); z=make_fixture(label='z',native_failed=True); m=make_fixture(label='m')
    planned=[a[0],z[0],m[0]]; results=[(a[0].attempt_id,a[1]),(z[0].attempt_id,z[1])]
    registry={p.attempt_id:i for p,_,i in (a,z,m)}
    ledger=pipeline.review_attempts(planned,results,registry,fixture_statistics=(STATS, STATS_PIN))
    assert ledger['attempted']==3 and ledger['outcomes']['NO_OP']==1 and ledger['outcomes']['NATIVE_FAILED']==1 and ledger['outcomes']['EVIDENCE_HOLD']==1
    assert ledger['rows'][2]['reasons']==['MISSING_ATTEMPT_RESULT']
    with pytest.raises(ValueError,match='DUPLICATE_RESULT'):
        pipeline.review_attempts(planned,results+results[:1],registry,fixture_statistics=(STATS, STATS_PIN))
    with pytest.raises(ValueError,match='DUPLICATE_FIXTURE_PLAN'):
        pipeline.review_attempts(planned+planned[:1],results,registry,fixture_statistics=(STATS, STATS_PIN))
    with pytest.raises(ValueError,match='UNEXPECTED_OR_DUPLICATE_RESULT'):
        pipeline.review_attempts(planned,results+[('fixture:unexpected',a[1])],registry,fixture_statistics=(STATS, STATS_PIN))


def test_evaluator_hold_before_any_access():
    class Forbidden:
        def __getattr__(self,name):
            raise AssertionError('Unexpected model/attack access: '+name)
    with pytest.raises(ConfigurationError,match='CNN_SCORING_NOT_AUTHORIZED'):
        EvaluationEngine(Forbidden(),Forbidden(),Forbidden(),dataset_name='ciciomt2024')
    # Direct legacy call: no initialized evaluator, tensor or attack available.
    engine=object.__new__(EvaluationEngine)
    with pytest.raises(ConfigurationError,match='CNN_SCORING_NOT_AUTHORIZED'):
        engine.run(Forbidden(),Forbidden(),feature_names=('TTL','PL','DIR','FLG','IAT','WIN','FEAT_PAD_MASK'))
    require_scoring_release(dataset_name='ciciot2023',feature_names=('x','y'))
    for action in ('evaluate_attack','evaluate_distribution_stress','calibrate_detector','train_attack'):
        with pytest.raises(ConfigurationError,match='CNN_SCORING_NOT_AUTHORIZED'):
            require_action_release('CICIoMT2024',action)
    with pytest.raises(ConfigurationError, match='REGISTERED_PHYSICAL_PREPROCESSING_HOLD'):
        require_action_release('ciciomt2024','preprocess')


@pytest.mark.parametrize('module,func',[('workflow.evaluate','evaluate_attack_seed'),
    ('workflow.distribution_stress','distribution_stress_seed'),('workflow.calibrate_detector','calibrate_detector_seed'),
    ('workflow.train','train_attack_seed')])
def test_direct_worker_bypass(module,func):
    target=getattr(importlib.import_module(module),func)
    # No config/artifacts/model/attack exists. Guard must be first.
    with pytest.raises(ConfigurationError,match='CNN_SCORING_NOT_AUTHORIZED'):
        target(config={'dataset':{'name':'ciciomt2024'},'evaluation':{'strict_constraints':False}},seed=0,gpu='forbidden')


def test_preflight_bypass():
    from workflow.preflight import preflight_action
    with pytest.raises(ConfigurationError,match='CNN_SCORING_NOT_AUTHORIZED'):
        preflight_action(None,{'dataset':{'name':'ciciomt2024'}},'evaluate_attack',[1])


def test_native_object_observation_is_byte_bound():
    plan, observed, ind = make_fixture()
    cap = c.parse(ind.native_candidate, 'fixture:object', 'candidate')
    observed.attack_result.raw_adversarial = [SimpleNamespace(global_header=cap.header,
        records=[SimpleNamespace(seconds=r.seconds, fraction=r.fraction,
                                 frame=r.frame, original_length=r.origlen) for r in cap.records])]
    row = run((plan, observed, ind))
    assert row['outcome'] == 'NO_OP', row['reasons']
    assert row['source_audit']['occurrences']==len(row['source']['entries'])
    assert row['candidate_audit']['occurrences']==len(row['candidate']['entries'])


def test_independent_byte_oracle_detects_rehashed_ledger(monkeypatch):
    # Corrupt the ledger after its frozen parity check: the separate stdlib
    # decoder must still refuse it, even though the artifact hash is unchanged.
    original = pipeline.capture.compare_frozen
    def changed(cap, ledger, *, scratch_dir):
        result = original(cap, ledger, scratch_dir=scratch_dir)
        if cap.role == 'candidate':
            ledger['flows'][0]['physical'][0][0] += 1
        return result
    monkeypatch.setattr(pipeline.capture, 'compare_frozen', changed)
    row=run(make_fixture())
    assert row['outcome']=='EVIDENCE_HOLD'
    assert 'authoritative first100 float64 bits including signed zero' in row['reasons']


def test_missing_result_does_not_shrink_denominator():
    p,r,i=make_fixture()
    a=pipeline.review_attempts([p],[],{p.attempt_id:i},fixture_statistics=(STATS, STATS_PIN))
    assert a['attempted']==1 and a['outcomes']['EVIDENCE_HOLD']==1
    assert a['rows'][0]['source_audit']['occurrences']==3


def test_zero_tcp_is_not_padding_or_null():
    row=run(make_fixture(method='TANTRA',rows=[(0,f.tcp(win=0,flags=0))]))
    flow=row['candidate']['flows'][0]
    assert flow['physical'][0][3:5]==[0.,0.]
    assert flow['window_applicability'][0][3:5]==[True,True]
    assert flow['occupied'][:2]==[True,False]
    assert flow['window_applicability'][1]==[False]*6
    assert row['outcome']!='ELIGIBLE_BUT_UNSCORED'
