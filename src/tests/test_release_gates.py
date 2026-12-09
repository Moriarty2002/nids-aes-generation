"""Failure-first original-method release-gate regressions against source contracts."""
from __future__ import annotations

from pathlib import Path
import copy

import numpy as np
import pytest
import torch

from test_post_audit import trained_active_pair
from defenses.lee_contract import POLICIES


def test_cw_uses_declared_physical_box_transformed_forward_not_image_defaults():
    from attacks.feature_space.cw import _normalized_wire_bounds
    x = torch.tensor([[0.0, 0.0, -1., 0., 2., 64.]], dtype=torch.float32)
    editable = torch.tensor([[True, True, False, True, False, True]])
    names = ('PL','IAT','DIR','WIN','FLG','TTL')
    lower, upper = _normalized_wire_bounds(
        x, names, {'PL':(0.,1500.), 'IAT':(0.,1.e6), 'WIN':(0.,65535.), 'TTL':(0.,255.)},
        np.array([100.,0.,0.,200.,0.,60.],np.float32),
        np.array([10.,2.,1.,100.,1.,2.],np.float32),editable)
    assert float(lower[0,0]) == pytest.approx(-10.)
    assert float(upper[0,1]) == pytest.approx(500000.)
    assert torch.isfinite(lower[0,2]) and lower[0,2] < upper[0,2]  # masked dummy interval only
    assert float(upper[0,5]) == pytest.approx(97.5)
    assert _normalized_wire_bounds(x, names, {'IAT':(0.,1.e6)},
        np.zeros(6,np.float32), np.ones(6,np.float32),editable) is None


@pytest.mark.parametrize('preprocessing_magnitude', [0., .001])
def test_lee_calibrate_detector_action_publishes_registered_validation_bound_state(
        trained_active_pair, preprocessing_magnitude):
    from workflow.calibrate_detector import calibrate_detector_seed
    from runtime.experiment import ExperimentStore
    from workflow.evaluate import evaluate_attack_seed
    config, surrogate, directory = trained_active_pair
    cfg = copy.deepcopy(config)
    cfg['dataset']['immutable_features'] = ['DIR','FLG']
    cfg['dataset']['clip_ranges'] = {'PL':[0,1500],'IAT':[0,1e6],'WIN':[0,65535],'TTL':[0,255]}
    cfg['detector'] = {'name':'mahalanobis_multilayer_val_calibrated', 'enabled':True,
                       'params':{'covariance_ridge':.01,'score_batch_size':4,
                                 'preprocessing_magnitude':preprocessing_magnitude},
                       **POLICIES}
    cfg['output_dir'] = str(directory/'lee_calibration')
    done = calibrate_detector_seed(config=cfg, seed=4, gpu='cpu')
    assert done['lee_validation_sample_count'] > 0
    assert done['lee_calibration_accepted_count'] > 0
    store=ExperimentStore(directory/'experiment',dataset='ciciomt2024')
    path = store.detector_path(store.model_path('mlp','none',4))
    assert store.require('detector',path,seed=4)['validation_membership_sha256']
    state = torch.load(path,weights_only=False,map_location='cpu')
    assert state['state_dict']['calibration_coef'] is not None
    cfg['attack']={'name':'fgsm','epsilon':.01,'targeted':True,'target_label':0,
                  'immutable_features':['DIR','FLG'], 'clip_ranges':cfg['dataset']['clip_ranges'],
                  'physical_finalizer':'lattice'}
    cfg['output_dir'] = str(directory/'lee_evaluate')
    result=evaluate_attack_seed(config=cfg,seed=4,gpu='cpu')
    assert result['target_adversarial_scored_inference_records']==result['scored_sample_count']
    assert 'detection_auroc' in result
    if preprocessing_magnitude:
        assert result['target_detector_clean_gradient_forward_records'] > 0
        assert result['target_detector_adversarial_scored_gradient_forward_records'] >= 0


def test_lee_detector_preflight_requires_separate_registered_calibration(trained_active_pair):
    from runtime.experiment import ExperimentStore
    from workflow.preflight import preflight_action
    cfg,_,directory=trained_active_pair
    cfg=copy.deepcopy(cfg)
    cfg['detector']={'name':'mahalanobis_multilayer_val_calibrated','enabled':True,
                     **POLICIES,
                     'params':{'covariance_ridge':.01,'score_batch_size':4,'preprocessing_magnitude':0.}}
    cfg['dataset']['clip_ranges']={'PL':[0,1500],'IAT':[0,1e6],'WIN':[0,65535],'TTL':[0,255]}
    store=ExperimentStore(directory/'experiment',dataset='ciciomt2024')
    preflight_action(store,cfg,'calibrate_detector',[4])
    with pytest.raises(Exception,match='Unregistered detector'):
        preflight_action(store,cfg,'evaluate_attack',[4])


def test_amd_registered_distributional_action_uses_only_heldout_records_and_no_target_oracle(trained_active_pair, monkeypatch):
    from attacks.feature_space.amd_gan import AMDGANFeatureAttack
    from workflow.train import train_attack_seed
    from workflow.distribution_stress import distribution_stress_seed
    from runtime.experiment import ExperimentStore
    from workflow.preflight import preflight_action
    config, _, directory = trained_active_pair
    cfg = copy.deepcopy(config)
    generator = directory / 'experiment' / 'checkpoints' / 'generators' / 'amd_gan' / 'small_cpu' / 'seed{seed}.pt'
    cfg['attack'] = {
        'name': 'amd_gan', 'variant': 'small_cpu',
        'continuous_idx': [1], 'categorical_idx': [0,2,3,4,5],
        'latent_dim': 4, 'gumbel_tau': .7, 'max_categories': 100,
        'training_steps_large': 1, 'training_steps_small': 1, 'training_steps_nano': 1,
        'critic_steps_large': 1, 'critic_steps_small': 1, 'critic_steps_nano': 1,
        'xai_threshold': .0, 'xai_samples': 4, 'xai_trees': 2,
        'checkpoint': str(generator), 'immutable_features': ['DIR','FLG'],
        'clip_ranges': {'PL':[0,1500],'IAT':[0,1e6],'WIN':[0,65535],'TTL':[0,255]},
    }
    cfg['output_dir'] = str(directory/'amd_train')
    monkeypatch.setattr(AMDGANFeatureAttack, '_xai_correlation', lambda *args,**kwargs: .99)
    fitted = train_attack_seed(config=cfg, seed=4, gpu='cpu')
    assert fitted['amd_gan_accepted_classes'] >= 2
    cfg['distribution_stress']={'samples_per_class':4,'classifier_trees':5,'count_scale':1.,
        'populations':{'Scenario_A':{'benign':4,'attack':4},'Scenario_B':{'benign':2,'attack':8},
                       'Scenario_C':{'benign':2,'attack':8},'Scenario_D':{'benign':1,'attack':8}}}
    cfg['output_dir'] = str(directory/'amd_distribution')
    store=ExperimentStore(directory/'experiment',dataset='ciciomt2024')
    preflight_action(store,cfg,'evaluate_distribution_stress',[4])
    result=distribution_stress_seed(config=cfg,seed=4,gpu='cpu')
    assert 0<=result['amd_tstr_real_macro_f1']<=1
    assert result['amd_target_oracle_queries']==0
    report=(directory/'amd_distribution'/'per_seed'/'amd_distribution_seed4.json')
    import json
    evidence=json.loads(report.read_text())
    assert evidence['ordered_heldout_sample_ids']
    assert evidence['target_oracle_queries']==0
    assert evidence['heldout_real_packet_count']>0
    bad=copy.deepcopy(cfg)
    bad['attack']['training_steps_small']=2
    with pytest.raises(Exception,match='configuration differs'):
        preflight_action(store,bad,'evaluate_distribution_stress',[4])


def _write_synthetic_tcp_capture(path, *, payload_size: int, variant: int):
    """Authoritative fixture: three IPv4/TCP packets with one complete ACK block."""
    import struct
    from attacks.problem_space.deepred import PcapFlow, CaptureRecord, _checksum, _write_pcap
    source = bytes((10,0,0,1)); victim=bytes((10,0,0,2))
    def packet(src,dst,sport,dport,seq,ack,flags,payload):
        addr=src+dst
        tcp=bytearray(struct.pack('!HHIIHHHH',sport,dport,seq,ack,
                                 (5<<12)|flags,4096+variant,0,0))
        length=len(tcp)+len(payload)
        struct.pack_into('!H',tcp,16,_checksum(addr+struct.pack('!BBH',0,6,length)+tcp+payload))
        ip=bytearray(struct.pack('!BBHHHBBH4s4s',0x45,0,20+length,0,0x4000,64,6,0,src,dst))
        struct.pack_into('!H',ip,10,_checksum(ip))
        return bytes(ip+tcp+payload)
    p0=bytes([65+variant%20])*payload_size
    p1=bytes([97+variant%20])*payload_size
    first=100+variant*20
    frames=(packet(source,victim,1111,2222,first,1,0x18,p0),
            packet(source,victim,1111,2222,first+len(p0),1,0x18,p1),
            packet(victim,source,2222,1111,1000,first+len(p0)+len(p1),0x10,b''))
    header=struct.pack('<IHHIIII',0xa1b2c3d4,2,4,0,0,65535,101)
    records=tuple(CaptureRecord(1,100000*j,frame,len(frame)) for j,frame in enumerate(frames))
    _write_pcap(path,PcapFlow(header,records))


def test_registered_offline_mirage_pcap_train_generate_gate_evaluate(tmp_path):
    """Real workflow registration, strict re-extraction and held-out scoring."""
    import json
    from core.registry import discover_all
    from workflow.train import train_nids_seed, train_attack_seed
    from workflow.evaluate import evaluate_attack_seed
    from runtime.experiment import ExperimentStore
    from workflow.preflight import preflight_action
    from preprocessing.offline_packet_pcap import OfflinePcapPacketPrefix
    from attacks.problem_space.deepred import _read_pcap
    discover_all()
    torch.set_num_threads(1)
    rows=[]
    for i in range(40):
        name=f'flow_{i:03}.pcap'
        _write_synthetic_tcp_capture(tmp_path/name,payload_size=3+(i%2),variant=i)
        rows.append({'id':str(i),'label':i%2,'pcap':name})
    manifest=tmp_path/'flows.json';manifest.write_text(json.dumps({'samples':rows}))
    extracted=OfflinePcapPacketPrefix(attacker_ip='10.0.0.1').transform([_read_pcap(tmp_path/rows[0]['pcap'])])
    assert extracted.physical_features.dtype==np.float64
    assert extracted.valid_mask[0].tolist()==[True,True,True]+[False]*17
    assert extracted.physical_features[0,1,1]==pytest.approx(.1)
    assert extracted.physical_features[0,3,2]==-1.
    directory=tmp_path/'registered'
    def model_config(name):
        return {'dataset':{'name':'offline_pcap_study','params':{'path':str(manifest),'attacker_ip':'10.0.0.1'}},
            'model':{'name':name,'params':{'hidden_dims':[12,8],'dropout':0.},
                'checkpoint':str(directory/'checkpoints'/('surrogates' if name=='jmila_surrogate' else 'targets')/
                                 name/'none'/'seed{seed}'/'nids.pt'),
                'training':{'defense_mode':'none','strategy':'pytorch','epochs':1,
                            'batch_size':8,'lr':.001,'early_stopping_patience':0}},
            'data_split':{'test_fraction':.2,'validation_fraction':.25},
            'experiment_dir':str(directory),'output_dir':str(tmp_path/'train'),
            'budget':{'name':'smoke'},'detector':{'enabled':False},
        }
    surrogate=model_config('jmila_surrogate')
    target=model_config('mlp')
    train_nids_seed(config=surrogate,seed=4,gpu='cpu')
    train_nids_seed(config=target,seed=4,gpu='cpu')
    target['surrogate_model']={'enabled':True,'name':'jmila_surrogate',
                               'params':{'hidden_dims':[12,8],'dropout':0.},
                               'checkpoint':surrogate['model']['checkpoint']}
    target['evaluation']={'attack_access':'transfer','strict_constraints':True,
                          'strict_multiclass':True,'benign_label':0,'batch_size':4}
    target['preprocessing']={'name':'offline_ipv4_packet_prefix','params':{'attacker_ip':'10.0.0.1'}}
    path=directory/'checkpoints'/'generators'/'mirage'/'small_cpu'/'seed{seed}.pt'
    target['attack']={'name':'mirage','variant':'small_cpu',
                      'params':{'checkpoint':str(path),'min_payload':1,'max_payload':20,
                                'length_actions':[4],'time_factors':[1.],
                                'max_history':3,'time_scale':1.,'target_label':0},
                      'training':{'max_train_flows':36,'simulator_epochs':1,'batch_size':8,
                                  'episodes_per_class':1,'dqn_batch_size':2,
                                  'target_sync_episodes':1,'replay_capacity':10}}
    target['output_dir']=str(tmp_path/'mirage_train')
    training=train_attack_seed(config=target,seed=4,gpu='cpu')
    assert training['mirage_trained_classes']==2
    store=ExperimentStore(directory,dataset='offline_pcap_study')
    artifact=store.generator_path('mirage','small_cpu',4)
    store.require('generator',artifact,seed=4,configuration=target['attack'])
    target['output_dir']=str(tmp_path/'mirage_eval')
    preflight_action(store,target,'evaluate_attack',[4])
    results=evaluate_attack_seed(config=target,seed=4,gpu='cpu')
    assert results['full_test_sample_count']==8.
    assert results['target_adversarial_scored_inference_records']==results['scored_sample_count']
    assert results['surrogate_generation_inference_records']==0.
    assert results['surrogate_generation_gradient_forward_records']==0.


def _write_synthetic_udp_capture(path, *, payload_size: int, variant: int):
    import struct
    from attacks.problem_space.deepred import PcapFlow,CaptureRecord,_packet,_Datagram,_write_pcap
    source=bytes((10,0,0,1)); victim=bytes((10,0,0,2))
    sender=_Datagram(src=source,dst=victim,sport=1111,dport=2222,
                     ip_length=28,identification=variant+1,ttl=64,tos=0,l2_header=b'')
    responder=_Datagram(src=victim,dst=source,sport=2222,dport=1111,
                        ip_length=28,identification=variant+10,ttl=64,tos=0,l2_header=b'')
    frames=(_packet(sender,28+payload_size,variant+1),
            _packet(responder,28,variant+10))
    header=struct.pack('<IHHIIII',0xa1b2c3d4,2,4,0,0,65535,101)
    records=tuple(CaptureRecord(1,100000*index, frame,len(frame))
                  for index,frame in enumerate(frames))
    _write_pcap(path,PcapFlow(header,records))


def test_registered_offline_deepred_pcap_train_and_evaluate(tmp_path, monkeypatch):
    import json
    from core.registry import discover_all
    from workflow.train import train_nids_seed,train_attack_seed
    from workflow.evaluate import evaluate_attack_seed
    from runtime.experiment import ExperimentStore
    from workflow.preflight import preflight_action
    discover_all()
    torch.set_num_threads(1)
    rows=[]
    for i in range(40):
        name=f'udp_{i}.pcap'
        _write_synthetic_udp_capture(tmp_path/name, payload_size=12+(i%2)*70+i//2, variant=i)
        rows.append({'id':str(i),'label':i%2,'pcap':name})
    manifest=tmp_path/'udp_manifest.json'
    manifest.write_text(json.dumps({'samples':rows}))
    experiment=tmp_path/'experiment'
    def base(name):
        return {'dataset':{'name':'offline_pcap_study','params':{'path':str(manifest),'attacker_ip':'10.0.0.1'}},
            'model':{'name':name,'params':{'hidden_dims':[12,8],'dropout':0.},
                'checkpoint':str(experiment/'checkpoints'/('surrogates' if name=='jmila_surrogate' else 'targets')/
                                 name/'none'/'seed{seed}'/'nids.pt'),
                'training':{'defense_mode':'none','strategy':'pytorch','epochs':4,
                            'batch_size':8,'lr':.005,'early_stopping_patience':0}},
            'data_split':{'test_fraction':.2,'validation_fraction':.25},
            'experiment_dir':str(experiment),'output_dir':str(tmp_path/'train'),
            'budget':{'name':'smoke'},'detector':{'enabled':False}}
    source=base('jmila_surrogate');target=base('mlp')
    # DeepRed requires both correctly detected TRAIN populations. A small
    # independently fitted forest learns this fixture deterministically; no
    # predictions are relabeled and no held-out rows supply GAN support.
    source['model'].update(name='random_forest', artifact_role='surrogates',
        params=dict(n_estimators=8, max_depth=3, min_samples_split=2,
                    min_samples_leaf=1, bootstrap=False),
        checkpoint=str(experiment/'checkpoints'/'surrogates'/'random_forest'/'none'/'seed{seed}'/'nids.pt'))
    source['model']['training']['strategy']='sklearn'
    train_nids_seed(config=source,seed=4,gpu='cpu')
    train_nids_seed(config=target,seed=4,gpu='cpu')
    target['surrogate_model']={'enabled':True,'name':source['model']['name'],
                               'params':source['model']['params'],
                               'checkpoint':source['model']['checkpoint']}
    target['evaluation']={'attack_access':'transfer','strict_constraints':True,
                          'strict_multiclass':True,'benign_label':0,'batch_size':4}
    target['preprocessing']={'name':'offline_ipv4_packet_prefix','params':{'attacker_ip':'10.0.0.1'}}
    generator=experiment/'checkpoints'/'generators'/'deepred'/'small_cpu'/'seed{seed}.pt'
    target['attack']={'name':'deepred','variant':'small_cpu',
        'checkpoint':str(generator),'attacker_ip':'10.0.0.1',
        'attack_features':['src2dst_bytes'], 'latent_dim':4,'batch_size':4,
        'gan_epochs':1,'max_delta_bytes':120,
        'max_delta_max_ps':64,'max_added_packets':2,'mtu':1500,
        'output_dir':str(tmp_path/'raw_output')}
    target['output_dir']=str(tmp_path/'generator_train')
    from attacks.problem_space import deepred
    observed=[]
    population_mask=deepred._gan_population_mask
    def capture_population(truth, oracle):
        mask=population_mask(truth, oracle)
        observed.append((truth.copy(), oracle.copy(), mask.copy()))
        return mask
    monkeypatch.setattr(deepred, '_gan_population_mask', capture_population)
    result=train_attack_seed(config=target,seed=4,gpu='cpu')
    split=json.loads(Path(source['model']['checkpoint'].format(seed=4)).with_name('split_manifest.json').read_text())
    assert len(observed)==1
    truth, oracle, population=observed[0]
    np.testing.assert_array_equal(truth, [int(identity)%2 for identity in split['train_ids']])
    assert set(split['train_ids']).isdisjoint(split['validation_ids'] + split['test_ids'])
    assert np.count_nonzero((truth==1)&population)>=2
    assert np.count_nonzero((truth==0)&population)>=1
    np.testing.assert_array_equal(truth[population], oracle[population])
    assert result['deepred_independent_surrogate_oracle_records']==len(split['train_ids'])
    store=ExperimentStore(experiment,dataset='offline_pcap_study')
    preflight_action(store,target,'evaluate_attack',[4])
    target['output_dir']=str(tmp_path/'deepred_evaluation')
    summary=evaluate_attack_seed(config=target,seed=4,gpu='cpu')
    assert summary['full_test_sample_count']==8
    assert summary['target_adversarial_scored_inference_records']==summary['scored_sample_count']
    assert summary['surrogate_generation_inference_records']==0
    assert summary['surrogate_generation_gradient_forward_records']==0
    target['output_dir']=str(tmp_path/'deepred_reload')
    reloaded=evaluate_attack_seed(config=target,seed=4,gpu='cpu')
    for key in ('asr', 'scored_sample_count', 'target_adversarial_scored_inference_records',
                'surrogate_generation_inference_records', 'surrogate_generation_gradient_forward_records'):
        assert reloaded[key]==summary[key]


@pytest.mark.parametrize('labels', [[0,0,0], [0,0,1]])
def test_deepred_refuses_insufficient_malicious_train_support(labels):
    from attacks.problem_space.deepred import _fit_gan
    with pytest.raises(ValueError, match='benign and >=2 malicious TRAIN'):
        _fit_gan(np.ones((3,2), dtype=np.float64), np.array(labels),
                 latent_dim=4, indices=(0,), epochs=1, batch_size=2,
                 learning_rate=.001, seed=4, device=torch.device('cpu'))


def test_cw_native_yaml_resolves_to_physical_feature_bounds():
    """The *active* C&W recipe must not silently use the old delta-only branch."""
    import yaml
    from omegaconf import OmegaConf
    from attacks.feature_space.cw import CWL2Attack
    yaml_path = Path(__file__).resolve().parents[1] / 'configs' / 'attack' / 'cw.yaml'
    fields = {'PL':[0,1500], 'IAT':[0,1000000], 'WIN':[0,65535], 'TTL':[0,255]}
    combined=OmegaConf.create({'dataset':{'immutable_features':['DIR','FLG'],
                                           'clip_ranges':fields},
                               'attack':yaml.safe_load(yaml_path.read_text())})
    resolved=OmegaConf.to_container(combined,resolve=True)['attack']
    assert resolved['clip_ranges']==fields
    # Test the actual class accepts the declared bounds in its scientific policy.
    attack=CWL2Attack(clip_ranges=resolved['clip_ranges'],
                      immutable_features=tuple(combined.dataset.immutable_features),
                      feature_names=('PL','IAT','DIR','WIN','FLG','TTL'))
    assert attack.clip_ranges['WIN'] == [0,65535]
