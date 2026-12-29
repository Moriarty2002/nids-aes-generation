"""E5D failure-first canonical contracts. Synthetic inputs only."""
from __future__ import annotations

import copy
import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import torch
from test_training_defense_fidelity import lee_fixture, calibrate_lee
from test_fgsm_physical_projection import synthetic_applicability

from core.exceptions import ConfigurationError
from core.packet_schema import validate_clean_window
from core.provenance import _digest_strings, _file_sha256
from defenses.lee_contract import POLICIES, PREDICATES, array_digest, digest, summarize

pytestmark = pytest.mark.held_workstream

NAMES = ('PL','IAT','DIR','WIN','FLG','TTL')
RANGES = dict(PL=[0,1500], IAT=[0,1e6], WIN=[0,65535], TTL=[0,255])


def canonical_config(**params):
    return dict(enabled=True, name='mahalanobis_multilayer_val_calibrated', **POLICIES,
                params=dict(covariance_ridge=1e-5, score_batch_size=8,
                            preprocessing_magnitude=0., **params))


@pytest.fixture
def registered_pairs(tmp_path, monkeypatch):
    """Independent models on a decoded, source-registered synthetic TCP corpus."""
    from core.registry import discover_all
    from data.ciciomt2024 import SequenceParquetDataset
    from runtime.experiment import ExperimentStore
    from workflow.split_artifacts import prepare_split_seeds
    from workflow.train import train_nids_seed
    from test_ciciomt2024_curated_source import make_training_miniature

    torch.set_num_threads(1)
    discover_all()
    for collection, options, _, _ in make_training_miniature(
            tmp_path/'collection', ('benign', 'attack'), 60):
        params = dict(options, collection_root=str(collection), split_seed=4,
                      fields=NAMES, flatten=True)
        ds = SequenceParquetDataset(**params)
        raw, labels = ds.raw_arrays()
        assert ds.registration is not None and ds.raw_traffic is not None
        experiment = tmp_path/'experiment'
        configs = {}
        store = ExperimentStore(experiment, dataset='ciciomt2024', create=True)
        for name, model_seed in [('jmila_surrogate',11), ('mlp',7)]:
            cfg = dict(dataset=dict(name='ciciomt2024', immutable_features=['DIR','FLG','IAT'],
                clip_ranges=copy.deepcopy(RANGES), params=params),
                model=dict(name=name, requires_flatten=True, params=dict(hidden_dims=[8,4],dropout=0.),
                    training=dict(defense_mode='none', strategy='pytorch', epochs=2, batch_size=16,
                                  lr=.002, early_stopping_patience=0)),
                experiment_dir=str(experiment), output_dir=str(tmp_path/name),
                data_split=dict(test_fraction=.2, validation_fraction=.2),
                seed_roles=dict(split=4), budget=dict(name='smoke'), detector=dict(enabled=False))
            role = 'surrogates' if name == 'jmila_surrogate' else 'targets'
            cfg['model']['checkpoint'] = str(experiment/'checkpoints'/role/name/'none'/'seed{seed}'/'nids.pt')
            if not configs:
                prepare_split_seeds(store, cfg, [4])
            train_nids_seed(config=cfg, seed=model_seed, gpu='cpu')
            configs[name] = cfg
        cfg = copy.deepcopy(configs['mlp'])
        cfg.update(surrogate_model=dict(enabled=True, **configs['jmila_surrogate']['model']),
            detector=canonical_config(), seed_roles=dict(split=4,target=7,surrogate=11,detector=7),
            output_dir=str(tmp_path/'calibration'),
            evaluation=dict(strict_constraints=True,attack_access='transfer'))
        yield cfg, ds, raw, labels, tmp_path


def run_calibration(fixture):
    from workflow.calibrate_detector import calibrate_detector_seed
    cfg, _, _, _, _ = fixture
    return calibrate_detector_seed(config=cfg,seed=4,gpu='cpu')


def test_registered_synthetic_lifecycle(registered_pairs, monkeypatch):
    from runtime.experiment import ExperimentStore
    from workflow.preflight import preflight_action
    from workflow.lee_registration import load_registered_lee_detector, _registered_lee_context
    from runtime.factory import _build_model
    from runtime.checkpoints import _load_checkpoint
    from core.dual_representation import encode_normalized32
    from models.wrapper import PyTorchModelWrapper
    from attacks.feature_space.fgsm import FGSMAttack
    from workflow import lee_registration
    cfg, dataset, raw, labels, directory = registered_pairs
    generated = []; values = []
    original = FGSMAttack.generate
    def observe(self, x, y, **kw):
        result = original(self,x,y,**kw)
        generated.append((np.array(x),np.array(kw['_clean_authoritative_physical']),np.array(kw['valid_mask'])))
        values.append(np.array(result.authoritative_physical))
        return result
    monkeypatch.setattr(FGSMAttack,'generate',observe)
    # Target feature access is legal only after the complete ordered V pass.
    extraction = PyTorchModelWrapper.extract_intermediate_features
    manifest = json.loads((directory/'experiment/checkpoints/targets/mlp/none/seed7/split_manifest.json').read_text())
    def target_features(self,*a,**kw):
        assert len(generated) == len(manifest['validation_ids'])
        return extraction(self,*a,**kw)
    monkeypatch.setattr(PyTorchModelWrapper,'extract_intermediate_features',target_features)
    store = ExperimentStore(cfg['experiment_dir'],dataset='ciciomt2024')
    target_path = store.model_path('mlp','none',7)
    path = store.detector_path(target_path)
    detector_key = store.record_key('detector', path)
    write_manifest = lee_registration._write_json
    published = []

    def observe_publication(destination, manifest):
        assert destination == store.manifest_file
        assert manifest['artifacts'][detector_key]['sha256'] == _file_sha256(path)
        with pytest.raises(ConfigurationError, match='Unregistered detector'):
            store.require('detector', path, seed=7)
        write_manifest(destination, manifest)
        published.append(store.require('detector', path, seed=7)['sha256'])

    monkeypatch.setattr(lee_registration, '_write_json', observe_publication)
    result = run_calibration(registered_pairs)
    assert published == [_file_sha256(path)]
    payload = torch.load(path,weights_only=False)
    state = payload['state_dict']; r = state['calibration_receipt']
    a, v = r['accepted_validation_ids'], r['validation_ids']
    assert state['version'] == 3 and 0 < len(a) <= len(v)
    assert r['test_ids'] == manifest['test_ids'] and r['train_ids'] == manifest['train_ids']
    assert len(generated) == len(v)
    assert a == [row['id'] for row in r['attempts'] if all(row[k] for k in PREDICATES)]
    assert set(row['label'] for row in r['attempts'] if row['id'] in a) == {0,1}
    assert _digest_strings(v) == state['calibration_membership_sha256']
    assert _digest_strings(a) == r['accepted_membership_sha256']
    assert result['lee_surrogate_gradient_forward_records'] == len(v)
    assert result['lee_surrogate_inference_records'] == len(v)
    assert all(row['plugin_queries'] == row['inference_records'] == row['gradient_forward_records'] == 1 for row in r['attempts'])
    assert not any(r['target_generation_work'].values())
    context = _registered_lee_context(store,target_path,cfg,4)
    assert context['source']['model_state_sha256'] != context['target']['model_state_sha256']
    loaded = load_registered_lee_detector(store,target_path,cfg,4)
    target = _build_model(cfg['model'],(1,120),device=torch.device('cpu'),num_classes=2,seed=7)
    target_meta = _load_checkpoint(target,target_path)
    pos = {value:i for i,value in enumerate(dataset.sample_ids)}
    idx = np.array([pos[i] for i in a])
    encoded = encode_normalized32(raw[idx],NAMES,target_meta['normalization_mean'],target_meta['normalization_std'])
    scored = loaded.score(encoded,target,valid_mask=dataset.valid_mask[idx])
    assert np.isfinite(scored).all() and np.all((scored>=0)&(scored<=1))
    before = _file_sha256(path)
    with pytest.raises(Exception,match='Immutable'):
        run_calibration(registered_pairs)
    assert _file_sha256(path) == before
    preflight_action(store,cfg,action='evaluate_attack',seeds=[4])



def test_canonical_state_has_no_v2_execution():
    from defenses.multilayer_mahalanobis import LeeMultilayerMahalanobis
    assert LeeMultilayerMahalanobis.STATE_VERSION == 3
    with pytest.raises(ValueError, match='version'):
        LeeMultilayerMahalanobis().load_state_dict({'version': 2})


@pytest.mark.parametrize('changed', [0, 1])
def test_untrusted_fallback_population_cannot_reach_logistic_fit(changed):
    from core.provenance import _digest_strings
    from torch.utils.data import DataLoader, TensorDataset
    import torch
    det, target, _, _ = lee_fixture()
    n = 594
    clean = torch.linspace(.3, 6.3, n).reshape(n, 1)
    adv = clean.clone(); adv[:changed] += 1.
    ids = tuple(map(str, range(2000, 2594)))
    def loader(x):
        return DataLoader(TensorDataset(x, torch.zeros(n, dtype=torch.long),
            torch.ones(n, 1, dtype=torch.bool), torch.arange(2000,2594)), batch_size=128)
    with pytest.raises(ValueError, match='receipt|matched|provenance'):
        det.calibrate(loader(clean), loader(adv), target, partition='validation',
            membership_sha256=_digest_strings(ids), registered_validation_ids=ids,
            registered_split_manifest_sha256='a'*64,
            attack_source='registered_independent_surrogate:nids.pt:'+'b'*64+':targeted_fgsm_eps0.01')


def test_legacy_config_refuses_before_device_or_dataset(monkeypatch):
    import workflow.calibrate_detector as workflow
    def forbidden(*a, **kw): raise AssertionError('legacy config reached model/data work')
    monkeypatch.setattr(workflow, 'configure_process_device', forbidden)
    with pytest.raises(Exception, match='policy|canonical|recalibrat'):
        workflow.calibrate_detector_seed(config={'detector': {
            'enabled': True, 'name': 'mahalanobis_multilayer_val_calibrated',
            'calibration_epsilon': .01}}, seed=4, gpu='cpu')


@pytest.mark.parametrize('flat',[False,True])
@pytest.mark.parametrize('per_position',[False,True])
@pytest.mark.parametrize('condition',['effective','physical_noop','signed_zero','source_noop','target_noop',
    'tiny_iat','budget_two','invalid_clean','victim_only','padding_only','immutable_only'])
def test_independent_physical_pair_predicates(flat,per_position,condition):
    from types import SimpleNamespace
    from test_fgsm_physical_projection import fixture
    from core.normalization import FeatureNormalization
    from constraints.budget import FinalAttackBudget
    from core.packet_schema import CICIOMT2024_PAD_VALUES
    from workflow.calibrate_detector import _admit_pair, _clean_admission
    clean,vm,names,sm,ss = fixture(flat=flat,per_position=per_position)
    tm = sm.copy()+np.float32(.25); ts=ss.copy()*np.float32(2.)
    clean.reshape(1,20,6)[0,0,1] = 1e-230
    proposed=clean.copy(); proposed.reshape(1,20,6)[0,0,0]+=1.
    if condition=='physical_noop': proposed=clean.copy()
    if condition=='signed_zero':
        clean.reshape(1,20,6)[0,0,1]=0.; proposed=clean.copy()
        proposed.reshape(1,20,6)[0,0,1]=-0.
    if condition=='source_noop': sm.reshape(-1,6)[:,0]=np.float32(1e16); ss.reshape(-1,6)[:,0]=1.
    if condition=='target_noop': tm.reshape(-1,6)[:,0]=np.float32(1e16); ts.reshape(-1,6)[:,0]=1.
    if condition=='tiny_iat': proposed=clean.copy(); proposed.reshape(1,20,6)[0,0,1]=2e-230
    if condition=='budget_two': proposed.reshape(1,20,6)[0,0,0]+=1.
    if condition=='invalid_clean':
        clean.reshape(1,20,6)[0,0,3]=proposed.reshape(1,20,6)[0,0,3]=-1.
    if condition in {'victim_only','padding_only','immutable_only'}:
        proposed=clean.copy()
        if condition=='victim_only': proposed.reshape(1,20,6)[0,1,0]+=1.
        if condition=='padding_only': proposed.reshape(1,20,6)[0,10,0]+=1.
        if condition=='immutable_only': proposed.reshape(1,20,6)[0,0,4]+=1.
    sn=FeatureNormalization(sm,ss,names); tn=FeatureNormalization(tm,ts,names)
    dataset=SimpleNamespace(pad_values=CICIOMT2024_PAD_VALUES)
    applicable = synthetic_applicability(vm)  # Explicit TCP fixture facts; never infer from WIN/FLG.
    if condition == 'invalid_clean':
        # An impossible registered TCP source is not an ordinary rejected proposal.
        with pytest.raises(ValueError, match='CANONICAL_INVALID'):
            _clean_admission(clean, sn, names, vm, dataset, RANGES, applicable=applicable)
        return
    c,_ = _clean_admission(clean,sn,names,vm,dataset,RANGES,applicable=applicable)
    r,physical,encoded = _admit_pair(clean,proposed,clean.shape[1:],sn,tn,names,vm,dataset,
                                   ('DIR','FLG'),RANGES,FinalAttackBudget('linf',.01),applicable=applicable)
    assert bool(c and all(r[k] for k in ('D','G','P','S','Q'))) == (condition=='effective')
    if condition=='source_noop': assert r['P'] and not r['S']
    if condition=='target_noop': assert r['P'] and r['S'] and not r['Q']
    if condition=='tiny_iat': assert r['P'] and not r['S'] and not r['Q']
    if condition=='budget_two': assert not r['G'] and any('budget' in rule for rule in r['gate_rules'])
    if condition in {'physical_noop','signed_zero','victim_only','padding_only','immutable_only'}:
        assert not r['P']
    frozen=np.broadcast_to((~vm | (clean.reshape(1,20,6)[...,2]==1.))[...,None],(1,20,6)).copy()
    frozen[..., [2,4]]=True
    np.testing.assert_array_equal(physical.reshape(1,20,6).view('u8')[frozen],clean.reshape(1,20,6).view('u8')[frozen])
    assert physical.dtype==np.float64 and encoded.dtype==np.float32
    if condition=='effective':
        assert physical.reshape(1,20,6)[0,0,1].view('u8') == np.float64(1e-230).view('u8')


@pytest.mark.parametrize('over_boundary',[False,True])
def test_exact_float32_epsilon_boundary(over_boundary):
    from types import SimpleNamespace
    from test_fgsm_physical_projection import fixture
    from core.normalization import FeatureNormalization
    from constraints.budget import FinalAttackBudget
    from workflow.calibrate_detector import _admit_pair
    x,vm,names,mean,std=fixture()
    x[0,0,1]=0.; p=x.copy()
    epsilon=np.float32(.01)
    p[0,0,1]=float(np.nextafter(epsilon,np.float32(np.inf)) if over_boundary else epsilon)
    norm=FeatureNormalization(mean,std,names)
    r,_,_=_admit_pair(x,p,x.shape[1:],norm,norm,names,vm,SimpleNamespace(),
                      ('DIR','FLG'),RANGES,FinalAttackBudget('linf',.01),
                      applicable=synthetic_applicability(vm))
    assert r['G'] != over_boundary


@pytest.mark.parametrize('flat',[False,True])
@pytest.mark.parametrize('per_position',[False,True])
def test_target_virtual_masks_refuse_normalizer_ownership_alias(flat,per_position):
    from test_fgsm_physical_projection import fixture
    from core.normalization import FeatureNormalization
    from workflow.calibrate_detector import _validate_target_ownership_domain
    clean,_,names,mean,std=fixture(flat=flat,per_position=per_position)
    _validate_target_ownership_domain(FeatureNormalization(mean,std,names),names,clean.shape[1:],('DIR','FLG'))
    mean.reshape(-1,6)[:,2]=np.float32(1e16)
    std.reshape(-1,6)[:,2]=1.
    with pytest.raises(Exception,match='ownership'):
        _validate_target_ownership_domain(FeatureNormalization(mean,std,names),names,clean.shape[1:],('DIR','FLG'))


def test_registered_split_missing_validation_class_is_rejected(registered_pairs):
    # Full registered class coverage is a split precondition, not a population
    # that detector calibration may silently repair or recalibrate around.
    from core.provenance import validate_split_manifest
    _, ds, _, labels, directory = registered_pairs
    manifest = json.loads((directory/'experiment/checkpoints/targets/mlp/none/seed7/split_manifest.json').read_text())
    positions = {identifier: index for index, identifier in enumerate(ds.sample_ids)}
    missing = [i for i in manifest['validation_ids'] if labels[positions[i]] == 1]
    replacements = [i for i in manifest['train_ids'] if labels[positions[i]] == 0][:len(missing)]
    assert missing and len(replacements) == len(missing)
    for from_val, from_train in zip(missing, replacements):
        manifest['validation_ids'][manifest['validation_ids'].index(from_val)] = from_train
        manifest['train_ids'][manifest['train_ids'].index(from_train)] = from_val
    # Keep TRAIN's reported support internally consistent; prove the actual
    # validation class-coverage gate, not a prior bookkeeping mismatch.
    train_labels = [int(labels[positions[i]]) for i in manifest['train_ids']]
    manifest['split_policy']['class_support']['train'] = {
        str(k): train_labels.count(k) for k in (0, 1)}
    with pytest.raises(ConfigurationError, match='validation missing required class support'):
        validate_split_manifest(manifest, labels, ds)
    assert not (directory/'experiment/checkpoints/targets/mlp/none/seed7/detector.pt').exists()


@pytest.mark.parametrize('kind',['no_clean_class','no_editable_class','invalid_train','nonfinite_train'])
def test_registered_physical_source_mismatch_refuses_before_model_work(registered_pairs,monkeypatch,kind):
    _source_binding_refusal(registered_pairs,monkeypatch,kind)


def _source_binding_refusal(fixture,monkeypatch,kind):
    import workflow.calibrate_detector as w
    from defenses.multilayer_mahalanobis import LeeMultilayerMahalanobis
    from attacks.feature_space.fgsm import FGSMAttack
    cfg,ds,raw,labels,directory=fixture
    manifest=json.loads((directory/'experiment/checkpoints/targets/mlp/none/seed7/split_manifest.json').read_text())
    idx={value:i for i,value in enumerate(ds.sample_ids)}
    modified=raw.copy().reshape(len(raw),20,6)
    for i in manifest['validation_ids']:
        n=idx[i]
        if labels[n]==1 and kind=='no_clean_class': modified[n,:3,3]=-1.
        if labels[n]==1 and kind=='no_editable_class': modified[n,:3,2]=1.
    if kind in {'invalid_train','nonfinite_train'}:
        modified[idx[manifest['train_ids'][0]],0,3] = -1. if kind=='invalid_train' else np.nan
    monkeypatch.setattr(ds,'raw_arrays',lambda:(modified.reshape(raw.shape),labels.copy()))
    monkeypatch.setattr(w,'_instantiate_dataset',lambda _cfg, _seed:ds)
    calls=[]
    def forbidden(*_a,**_kw): calls.append(True);raise AssertionError('preflight reached model work')
    monkeypatch.setattr(FGSMAttack,'generate',forbidden)
    monkeypatch.setattr(LeeMultilayerMahalanobis,'fit',forbidden)
    # Editing a canonical registered row without editing its immutable source
    # must fail at the stronger source-binding boundary, before Lee preflight.
    with pytest.raises(ValueError, match='HOLD: clean reference physical64/occupancy mismatch'):
        run_calibration(fixture)
    assert not calls
    assert not (directory/'calibration/lee_calibration_receipt.json').exists()
    assert not (directory/'experiment/checkpoints/targets/mlp/none/seed7/detector.pt').exists()


@pytest.mark.parametrize('kind',['zero_a','class_missing_a','generation_error','physical32','forbidden_target','invalid_candidate'])
def test_post_attempt_refusal_retains_all_costs(registered_pairs,monkeypatch,kind):
    import workflow.calibrate_detector as w
    from attacks.feature_space.fgsm import FGSMAttack
    from core.dual_representation import encode_normalized32
    from defenses.multilayer_mahalanobis import LeeMultilayerMahalanobis
    cfg,ds,raw,labels,directory=registered_pairs
    original=FGSMAttack.generate; build=w._build_model; captured={}; calls=[]
    def observed_build(config,*args,**kwargs):
        model=build(config,*args,**kwargs)
        if config['name']=='mlp': captured.setdefault('target',model)
        return model
    monkeypatch.setattr(w,'_build_model',observed_build)
    def generate(self,x,y,**kw):
        result=original(self,x,y,**kw);calls.append(True)
        if kind=='generation_error': raise RuntimeError('injected failure after charged source forwards')
        if kind=='forbidden_target': captured['target'].predict(x,valid_mask=kw['valid_mask'])
        if kind in {'zero_a','invalid_candidate'} or (kind=='class_missing_a' and int(y[0])==1):
            p=kw['_clean_authoritative_physical'].copy()
            if kind=='invalid_candidate': p.reshape(1,20,6)[0,0,0]=-1.
            result.authoritative_physical=p
            result.adversarial=encode_normalized32(p,NAMES,kw['normalization_mean'],kw['normalization_std'])
        if kind=='physical32': result.authoritative_physical=result.authoritative_physical.astype(np.float32)
        return result
    monkeypatch.setattr(FGSMAttack,'generate',generate)
    def forbidden(*a,**kw): raise AssertionError('invalid accepted support reached Gaussian fit')
    monkeypatch.setattr(LeeMultilayerMahalanobis,'fit',forbidden)
    with pytest.raises(Exception,match='membership|accepted|pairs'):
        run_calibration(registered_pairs)
    r=json.loads((directory/'calibration/lee_calibration_receipt.json').read_text())
    assert r['status']=='post_attempt_refused'
    assert len(calls)==len(r['validation_ids'])==len(r['attempts'])
    assert r['summary']['total']['generation_attempted']==len(calls)
    assert r['summary']['total']['inference_records']==r['summary']['total']['gradient_forward_records']==len(calls)
    assert not any(r['target_generation_work'].values())
    if kind=='forbidden_target': assert all('Frozen evaluation target' in row['error'] for row in r['attempts'])
    if kind=='invalid_candidate':
        union=sum(row['D'] and not row['G'] for row in r['attempts'])
        assert r['summary']['total']['gate_rejection_union']==union
        assert 0 < union <= len(calls)  # Every malformed candidate remains a rejection.
        assert sum(r['summary']['total']['gate_rule_counts'].values())>union


@pytest.mark.parametrize('kind',['constant','solver'])
def test_failed_logistic_fit_keeps_generation_receipt(registered_pairs,monkeypatch,kind):
    import defenses.multilayer_mahalanobis as module
    from sklearn.exceptions import ConvergenceWarning
    import warnings
    if kind=='constant':
        monkeypatch.setattr(module.LeeMultilayerMahalanobis,'raw_layer_scores',
                            lambda self,x,*a,**kw: np.zeros((len(x),len(self.layers_))))
    else:
        cls=module.LogisticRegression
        class Nonconverging(cls):
            def fit(self,*a,**kw): warnings.warn('injected nonconvergence',ConvergenceWarning)
        monkeypatch.setattr(module,'LogisticRegression',Nonconverging)
    with pytest.raises((ValueError,ConvergenceWarning),match='constant|nonconvergence'):
        run_calibration(registered_pairs)
    directory=registered_pairs[-1]
    r=json.loads((directory/'calibration/lee_calibration_receipt.json').read_text())
    assert r['status']=='fit_refused' and r['accepted_validation_ids']
    assert r['summary']['total']['gradient_forward_records']==len(r['validation_ids'])
    assert r['defender_model_work']['gaussian_fit']


@pytest.mark.parametrize('change',[
    dict(calibration_population_policy='legacy'),dict(calibration_projection_policy='legacy_round_v1'),
    dict(calibration_support_policy='subset'),dict(calibration_epsilon=.02),dict(calibration_epsilon=True),
    dict(variant='legacy'),dict(checkpoint='old/detector.pt'),dict(unknown_option=True),
    dict(params={'covariance_ridge':float('nan')}),dict(params={'preprocessing_magnitude':-1}),
    dict(params={'score_batch_size':True}),dict(params={'score_batch_size':1.5})])
def test_unknown_or_legacy_policy_fails_closed(change):
    from defenses.lee_contract import validate_config
    cfg=canonical_config();cfg.update(change)
    with pytest.raises(Exception,match='canonical|Canonical'):
        validate_config(cfg)


def test_canonical_hydra_profile_is_complete():
    from hydra import initialize_config_dir,compose
    from omegaconf import OmegaConf
    from defenses.lee_contract import validate_config
    with initialize_config_dir(version_base='1.3',config_dir=str(Path(__file__).resolve().parents[1]/'configs')):
        cfg=compose(config_name='config',overrides=['detector=lee_multilayer'])
        actual=OmegaConf.to_container(cfg.detector,resolve=True)
    validate_config(actual)
    assert all(actual[k]==v for k,v in POLICIES.items())


@pytest.mark.parametrize('field',['full_v','accepted_order','test_overlap','train_content','mask',
    'cost','policy','producer','normalizer','source_state','target_state','class_schema','v2','numerics'])
def test_core_reload_rejects_tampered_or_self_consistent_claims(field):
    from defenses.multilayer_mahalanobis import LeeMultilayerMahalanobis
    det,target,clean,adv=lee_fixture();calibrate_lee(det,target,clean,adv)
    original=det.state_dict();state=copy.deepcopy(original);r=state['calibration_receipt']
    if field=='full_v': r['validation_ids']=r['validation_ids'][:-1]
    if field=='accepted_order': r['accepted_validation_ids']=list(reversed(r['accepted_validation_ids']))
    if field=='test_overlap': r['test_ids']=[r['train_ids'][0]]
    if field=='train_content': r['train_content'][0]['encoded_sha256']='0'*64
    if field=='mask': r['attempts'][0]['mask_sha256']='0'*64
    if field=='cost': r['attempts'][0]['inference_records']+=1
    if field=='policy': r['policies']['calibration_population_policy']='legacy'
    if field=='producer': r['context']['producer']['epsilon']=.02
    if field=='normalizer': r['context']['source']['normalizer']['mean']=[3.]
    if field=='source_state': r['context']['source']['model_state_sha256']='9'*64
    if field=='target_state': r['context']['target']['model_state_sha256']='9'*64
    if field=='class_schema': r['context']['class_mapping']['extra']=2
    if field=='v2': state['version']=2
    if field=='numerics': state['calibration_coef'][0]=np.nan
    r['summary']=summarize(r['attempts'],sorted(r['context']['class_mapping'].values()),r['train_content'])
    state['calibration_receipt_sha256']=digest(r)
    with pytest.raises(ValueError):
        LeeMultilayerMahalanobis().load_state_dict(state,
            expected_context=original['calibration_receipt']['context'],
            expected_receipt_sha256=original['calibration_receipt_sha256'])


@pytest.mark.parametrize('field',['detector_bytes','v2_resigned','ledger_resigned','source_normalizer_resigned',
    'data_bytes','schema_config','split_bytes','json_publication','missing_external_receipt','variant_locator'])
def test_registered_reload_and_publication_provenance(registered_pairs,field):
    from runtime.experiment import ExperimentStore
    from workflow.lee_registration import load_registered_lee_detector, publish_detector
    from defenses.multilayer_mahalanobis import LeeMultilayerMahalanobis
    cfg,ds,raw,labels,directory=registered_pairs
    run_calibration(registered_pairs)
    store=ExperimentStore(cfg['experiment_dir'],dataset='ciciomt2024')
    target=store.model_path('mlp','none',7);path=store.detector_path(target)
    payload=torch.load(path,weights_only=False)
    def resign(kind,p):
        registry=json.loads(store.manifest_file.read_text())
        registry['artifacts'][store.record_key(kind,p)]['sha256']=_file_sha256(p)
        store.manifest_file.write_text(json.dumps(registry))
    if field=='detector_bytes': payload['state_dict']['calibration_coef'][0]+=.1;torch.save(payload,path)
    if field=='v2_resigned': payload['state_dict']['version']=2;torch.save(payload,path);resign('detector',path)
    if field=='ledger_resigned':
        state=payload['state_dict'];r=state['calibration_receipt'];r['attempts'][0]['inference_records']+=1
        r['summary']=summarize(r['attempts'],[0,1],r['train_content'])
        state['calibration_receipt_sha256']=digest(r);torch.save(payload,path);resign('detector',path)
    if field=='source_normalizer_resigned':
        src=store.model_path('jmila_surrogate','none',11,role='surrogates')
        saved=torch.load(src,weights_only=False);saved['normalization_std']=saved['normalization_std']*np.float32(2.)
        torch.save(saved,src);resign('model',src)
    if field=='data_bytes': (Path(cfg['dataset']['params']['collection_root'])/'flows.parquet').write_bytes(b'changed synthetic source')
    if field=='schema_config': cfg['dataset']['params']['fields']=tuple(reversed(NAMES))
    if field=='split_bytes':
        split=target.with_name('split_manifest.json');manifest=json.loads(split.read_text())
        manifest['validation_ids'].reverse();split.write_text(json.dumps(manifest))
    if field=='variant_locator': path.rename(path.with_name('detector.variant.pt'))
    if field=='json_publication':
        manifest = store.read()
        key = store.record_key('detector', path)
        del manifest['artifacts'][key]
        store.manifest_file.write_text(json.dumps(manifest))
        path.unlink()
        with pytest.raises(Exception,match='workflow population evidence'):
            publish_detector(store,path,payload,seed=7,target_state_sha256=payload['target_model_state_sha256'],
                split_hash=payload['split_manifest_sha256'],configuration=cfg,workflow_seed=4,population_evidence={})
        assert not path.exists() and key not in store.read()['artifacts']
        return
    if field=='missing_external_receipt':
        with pytest.raises(ValueError,match='independently verified'):
            LeeMultilayerMahalanobis().load_state_dict(payload['state_dict'],
                expected_context=payload['state_dict']['calibration_receipt']['context'])
        return
    with pytest.raises(Exception,match='changed|differs|differ|mismatch|version|schema|missing|registered|context|receipt|recalibrat'):
        load_registered_lee_detector(store,target,cfg,4)


def test_lee_reloads_after_source_only_change_without_recalibration(registered_pairs, monkeypatch):
    from runtime.experiment import ExperimentStore
    from workflow import lee_registration
    from workflow.lee_registration import load_registered_lee_detector

    cfg, _, _, _, _ = registered_pairs
    store = ExperimentStore(cfg['experiment_dir'], dataset='ciciomt2024')
    target = store.model_path('mlp', 'none', 7)
    run_calibration(registered_pairs)
    detector_path = store.detector_path(target)
    detector_bytes = _file_sha256(detector_path)

    manifest = store.read()
    manifest['source_revision_sha256'] = '0' * 64
    store.manifest_file.write_text(json.dumps(manifest))
    monkeypatch.setattr(lee_registration, 'source_revision_sha256', lambda: '1' * 64)
    file_sha = lee_registration._file_sha256
    monkeypatch.setattr(lee_registration, '_file_sha256',
                        lambda path: '2' * 64 if Path(path).name == 'gatekeeper.py' else file_sha(path))

    loaded = load_registered_lee_detector(store, target, cfg, 4)
    assert loaded.calibration_receipt['context']['source_revision_sha256'] != '1' * 64
    assert _file_sha256(detector_path) == detector_bytes
    assert store.require('detector', detector_path, seed=7)['sha256'] == detector_bytes


def test_core_observed_loader_content_cannot_be_replaced():
    from lee_test_contract import equation_receipt
    det,target,clean,adv=lee_fixture()
    receipt=equation_receipt(det,clean,adv)
    # The receipt authorizes original content; swapping real tensors must fail.
    adv.dataset.tensors[0].add_(.5)
    with pytest.raises(ValueError,match='Observed validation.*content'):
        det.calibrate(clean,adv,target,partition='validation',membership_sha256=_digest_strings(receipt['validation_ids']),
            registered_validation_ids=receipt['validation_ids'],registered_split_manifest_sha256=det.split_manifest_sha256,
            attack_source='registered_independent_surrogate:nids.pt:'+'b'*64+':targeted_fgsm_eps0.01',
            calibration_receipt=receipt)


def test_calibration_never_selects_test_physical_rows(registered_pairs,monkeypatch):
    import workflow.calibrate_detector as w
    from runtime.experiment import ExperimentStore
    from workflow.lee_registration import load_registered_lee_detector
    cfg,ds,raw,labels,directory=registered_pairs
    manifest=json.loads((directory/'experiment/checkpoints/targets/mlp/none/seed7/split_manifest.json').read_text())
    forbidden={i for i,value in enumerate(ds.sample_ids) if value in set(manifest['test_ids'])}
    accessed=[]
    class GuardedPhysical(np.ndarray):
        def __array_finalize__(self,source): self.root_guard=False
        def __getitem__(self,key):
            if self.root_guard:
                selected=np.arange(len(self))[key[0] if isinstance(key,tuple) else key]
                selected=np.asarray(selected).reshape(-1).tolist()
                assert not forbidden.intersection(selected), 'Calibration accessed TEST physical features'
                accessed.extend(selected)
            return super().__getitem__(key)
    guarded=raw.view(GuardedPhysical);guarded.root_guard=True
    monkeypatch.setattr(ds,'raw_arrays',lambda:(guarded,labels.copy()))
    monkeypatch.setattr(w,'_instantiate_dataset',lambda _cfg, _seed:ds)
    run_calibration(registered_pairs)
    assert accessed and not forbidden.intersection(accessed)
    def no_features(*a,**kw): raise AssertionError('Reload must use membership/identity only')
    monkeypatch.setattr(w,'_instantiate_dataset',no_features)
    store=ExperimentStore(cfg['experiment_dir'],dataset='ciciomt2024')
    load_registered_lee_detector(store,store.model_path('mlp','none',7),cfg,4)


@pytest.mark.parametrize('kind',['integer_mask','float_mask','float_labels'])
def test_canonical_source_types_refuse_before_checkpoint_access(registered_pairs,monkeypatch,kind):
    import workflow.calibrate_detector as w
    cfg,ds,raw,labels,_=registered_pairs
    if kind.endswith('mask'):
        ds.valid_mask=ds.valid_mask.astype(np.int64 if kind=='integer_mask' else np.float32)
    else:
        monkeypatch.setattr(ds,'raw_arrays',lambda:(raw,labels.astype(np.float64)))
    monkeypatch.setattr(w,'_instantiate_dataset',lambda _cfg, _seed:ds)
    def forbidden(*a,**kw): raise AssertionError('source type defect reached checkpoint access')
    monkeypatch.setattr(w,'_load_checkpoint_metadata',forbidden)
    with pytest.raises(Exception,match='Boolean|integer native'):
        run_calibration(registered_pairs)


def test_calibration_producer_ignores_ordinary_attack_config(registered_pairs,monkeypatch):
    from attacks.feature_space.pgd import PGDAttack
    cfg,_,_,_,directory=registered_pairs
    cfg['attack']=dict(name='pgd',epsilon=.9,targeted=True,target_label=1)
    def forbidden(*a,**kw): raise AssertionError('ordinary cfg.attack entered Lee generation')
    monkeypatch.setattr(PGDAttack,'generate',forbidden)
    run_calibration(registered_pairs)
    r=json.loads((directory/'calibration/lee_calibration_receipt.json').read_text())
    assert r['context']['producer']['name']=='fgsm'
    assert r['context']['producer']['epsilon']==.01 and r['context']['producer']['target_label']==0
