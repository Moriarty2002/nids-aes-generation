"""Source-equation and removal regressions for the new no-legacy research revision."""
from pathlib import Path

import numpy as np
import pytest
import torch

from test_post_audit import trained_active_pair
from models.wrapper import PyTorchModelWrapper
from attacks.feature_space.deepfool import DeepFoolAttack
from core.registry import ATTACKS, discover_all


def test_retired_square_is_not_runnable_or_configured():
    discover_all()
    assert 'square' not in ATTACKS.names()
    assert not (Path(__file__).resolve().parents[1] / 'configs/attack/square.yaml').exists()
    assert 'nids_constrained_pointwise' in ATTACKS.names()


def test_deepfool_nearest_boundary_can_be_nonbenign():
    # Class 1 is clean winner; class 2's boundary is x=.05, benign's is x=2.2.
    model = torch.nn.Linear(1, 3)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.], [0.], [2.]]))
        model.bias.copy_(torch.tensor([-2., .2, .1]))
    attack = DeepFoolAttack(target_label=0, max_steps=2, overshoot=.02,
                            feature_names=('IAT',))
    attack.bind_model(PyTorchModelWrapper(model))
    answer = attack.generate(np.array([[0.]], dtype=np.float32), np.array([1]),
                             normalization_mean=np.array([0.], dtype=np.float32),
                             normalization_std=np.array([1.], dtype=np.float32),
                             _clean_authoritative_physical=np.array([[0.]], dtype=np.float64))
    assert 0.045 < float(answer.adversarial[0,0]) < 0.2
    assert not bool(answer.success_mask[0])  # Other attack family != benign success


def test_cw_source_tanh_parameterization_roundtrip_for_bounded_features():
    from attacks.feature_space.cw import _inverse_tanh_box, _tanh_box_candidate
    baseline = torch.tensor([[0.2, -0.5], [0.8, 0.3]], dtype=torch.float32)
    lower = torch.tensor([[0., -1.]])
    upper = torch.tensor([[1., 1.]])
    reconstructed = _tanh_box_candidate(_inverse_tanh_box(baseline, lower, upper), lower, upper)
    torch.testing.assert_close(reconstructed, baseline, rtol=0, atol=1e-6)
    assert bool(((reconstructed >= lower) & (reconstructed <= upper)).all())


def test_tdtce_registered_synthetic_train_reload_and_strict_evaluation(trained_active_pair):
    """A complete small-budget train -> registered state -> held-out evaluator run."""
    from workflow.train import train_attack_seed
    from workflow.evaluate import evaluate_attack_seed
    from runtime.experiment import ExperimentStore
    import copy
    config, surrogate, directory = trained_active_pair
    store = ExperimentStore(directory / 'experiment', dataset='ciciomt2024')
    cfg = copy.deepcopy(config)
    cfg['attack'] = {
        'name': 'tdtce', 'variant': 'equation_smoke_n6_p4_t2',
        'epsilon': .04, 'timesteps': 2, 'hidden_dim': 16, 'num_blocks': 6,
        'patch_size': 4, 'adaln_mode': 'adaln_g', 'learning_rate': .001,
        'epochs': 1, 'batch_size': 4, 'latent_dim': 8, 'num_heads': 2,
        'attention_window': 4, 'dropout': 0., 'weight_rec': 1.,
        'weight_kl': .01, 'weight_adv': 1., 'weight_pre': 1.,
        'weight_mahal': .1, 'targeted': True, 'target_label': 0,
        'physical_finalizer': 'continuous', 'immutable_features': ['DIR','FLG'],
        'mahalanobis_full_cov_max_dim': 512, 'mahalanobis_ridge': .001,
        'gradient_clip_norm': 1.,
        'checkpoint': str(store.generator_path('tdtce', 'equation_smoke_n6_p4_t2', 4)).replace('seed4.pt','seed{seed}.pt'),
    }
    cfg['output_dir'] = str(directory / 'tdtce_fit')
    fit = train_attack_seed(config=cfg, seed=4, gpu='cpu')
    assert store.require('generator', store.generator_path('tdtce', cfg['attack']['variant'], 4), seed=4)
    cfg['output_dir'] = str(directory / 'tdtce_eval')
    outcome = evaluate_attack_seed(config=cfg, seed=4, gpu='cpu')
    assert outcome['full_test_sample_count'] == 8
    assert outcome['target_adversarial_scored_inference_records'] == outcome['scored_sample_count']


def test_nidsgan_registered_synthetic_train_reload_and_strict_evaluation(trained_active_pair):
    from workflow.train import train_attack_seed
    from workflow.evaluate import evaluate_attack_seed
    from runtime.experiment import ExperimentStore
    import copy
    cfg, _, directory = trained_active_pair
    store = ExperimentStore(directory / 'experiment', dataset='ciciomt2024')
    run = copy.deepcopy(cfg)
    run['attack'] = {
        'name': 'nids_gan', 'variant': 'source_smoke_e1_h16',
        'params': {
            'epsilon': .3, 'target_label': 0, 'hidden_dim': 16, 'depth': 1,
            'epochs': 1, 'batch_size': 4, 'critic_steps': 1,
            'generator_lr': .001, 'critic_lr': .001, 'adam_beta1': .5,
            'adam_beta2': .9, 'alpha': .1, 'beta': .2,
            'gradient_penalty': 10., 'checkpoint': str(store.generator_path('nids_gan','source_smoke_e1_h16',4)).replace('seed4.pt','seed{seed}.pt'),
            'surrogate_requires_flatten': None,
        }, 'immutable_features': ['DIR','FLG'], 'physical_finalizer': 'continuous',
    }
    run['output_dir'] = str(directory / 'nidsgan_fit')
    fit = train_attack_seed(config=run, seed=4, gpu='cpu')
    assert fit['training_steps'] > 0
    store.require('generator', store.generator_path('nids_gan','source_smoke_e1_h16',4), seed=4)
    run['output_dir'] = str(directory / 'nidsgan_eval')
    outcome = evaluate_attack_seed(config=run, seed=4, gpu='cpu')
    assert outcome['full_test_sample_count'] == 8
    assert outcome['target_adversarial_scored_inference_records'] == outcome['scored_sample_count']


def test_amd_gan_distributional_sampling_and_tstr_never_calls_the_target(monkeypatch):
    """Original AMD-GAN is class-distribution synthesis, not benign-target evasion."""
    from attacks.feature_space.amd_gan import AMDGANFeatureAttack, _Generator
    attack = AMDGANFeatureAttack(continuous_idx=[1], categorical_idx=[0,2,3,4,5],
                latent_dim=4, device='cpu', feature_names=['PL','IAT','DIR','WIN','FLG','TTL'],
                immutable_features=['DIR','FLG'], xai_threshold=0.)
    codebooks = {j: np.array([0.], dtype=np.float32) for j in (0,2,3,4,5)}
    def specialist(label):
        g = _Generator(4, 6, (8,8,8), [1], codebooks, attack.gumbel_tau)
        return {'state': g.state_dict(), 'hidden': (8,8,8),
                'min': torch.tensor([10.,0.,float(label),0.,0.,64.], dtype=torch.float64),
                'span': torch.ones(6, dtype=torch.float64),
                'constant': torch.tensor([True,False,True,True,True,True]),
                'categories': {j:torch.tensor([0.],dtype=torch.float32) for j in codebooks},
                'physical_categories': {j:torch.tensor([10. if j==0 else
                                 float(label) if j==2 else 0. if j in (3,4) else 64.],
                                  dtype=torch.float64) for j in codebooks}}
    attack._checkpoints = {(label,(float(label),0.)) : specialist(label) for label in (0,1)}
    attack.training_summary = {(label,(float(label),0.)): {'sample_count': 4} for label in (0,1)}
    monkeypatch.setattr(attack, '_load_generator', lambda device, seed: None)
    a = attack.sample_class_distribution(class_label=1,count=6,seed=42)
    b = attack.sample_class_distribution(class_label=1,count=6,seed=42)
    np.testing.assert_array_equal(a,b)
    assert a.dtype == np.float64 and a.shape == (6,6)
    assert np.all(a[:,2] == 1.) and np.all(a[:,0] == 10.)
    with pytest.raises(ValueError,match='No accepted'):
        attack.sample_class_distribution(class_label=2,count=3,seed=3)
    test_packets = np.zeros((4,20,6),dtype=np.float64)
    test_packets[:,0,:] = np.array([10,0,0,0,0,64],dtype=np.float64)
    test_packets[2:,0,2] = 1.
    valid = np.zeros((4,20),dtype=bool)
    valid[:,0] = True
    report = attack.synthetic_train_test_real(train_sample_ids=['t0','t1'],
        test_sample_ids=['x0','x1','x2','x3'], real_test_packets=test_packets,
        real_test_labels=np.array([0,0,1,1]),real_test_valid_mask=valid,
        classes=[0,1], samples_per_class=8, seed=5, classifier_trees=5)
    assert report['study_role']=='amd_gan_distributional_tstr'
    assert report['heldout_real_packet_count']==4
    assert report['target_oracle_queries']==report['surrogate_oracle_queries']==0
    assert 0 <= report['tstr_real_macro_f1'] <= 1
    with pytest.raises(ValueError,match='disjoint'):
        attack.synthetic_train_test_real(train_sample_ids=['x0'],test_sample_ids=['x0','x1','x2','x3'],
            real_test_packets=test_packets,real_test_labels=np.array([0,0,1,1]),
            real_test_valid_mask=valid,classes=[0,1],samples_per_class=4,seed=5)


def test_mirage_offline_tcp_pcap_ack_block_roundtrip(tmp_path, monkeypatch):
    """Source Mirage packet-block replay retains bytes and ACK on real PCAP records."""
    import struct
    from attacks.problem_space.deepred import (PcapFlow, CaptureRecord, _checksum,
                                                _write_pcap, _read_pcap)
    from attacks.problem_space.mirage import _pcap_tcp_packets

    def packet(source, destination, sport, dport, seq, ack, flags, payload):
        ipaddr = bytes(source) + bytes(destination)
        tcp = bytearray(struct.pack('!HHIIHHHH', sport, dport, seq, ack,
                                    (5<<12)|flags, 4096, 0, 0))
        length = len(tcp)+len(payload)
        pseudo = ipaddr + struct.pack('!BBH',0,6,length)
        struct.pack_into('!H',tcp,16,_checksum(pseudo+tcp+payload))
        ip = bytearray(struct.pack('!BBHHHBBH4s4s',0x45,0,20+length,0,0x4000,64,6,0,
                                   bytes(source),bytes(destination)))
        struct.pack_into('!H',ip,10,_checksum(bytes(ip)))
        return bytes(ip+tcp+payload)

    source = [10,0,0,1]; victim=[10,0,0,2]
    frames = [packet(source,victim,1111,2222,100,1,0x18,b'abc'),
              packet(source,victim,1111,2222,103,1,0x18,b'def'),
              packet(victim,source,2222,1111,1000,106,0x10,b'')]
    header = struct.pack('<IHHIIII',0xa1b2c3d4,2,4,0,0,65535,101)
    capture = PcapFlow(header, tuple(CaptureRecord(1, idx*50000, frame, len(frame))
                                      for idx,frame in enumerate(frames)))
    infile = tmp_path/'original.pcap'
    _write_pcap(infile,capture)
    before, _, _ = _pcap_tcp_packets(_read_pcap(infile))
    assert b''.join(p['payload'] for p in before[:2]) == b'abcdef'
    assert before[-1]['ack'] == 106

    # With first packet/count/endpoints fixed, a two-packet block is a no-op.
    from attacks.problem_space import mirage as mod
    class FixedQ(torch.nn.Module):
        def forward(self, obs, lengths):
            return torch.ones((len(obs),1),device=obs.device)
    attack = mod.MirageProblemSpaceAttack(min_payload=1,max_payload=20,
            length_actions=(4,),time_factors=(1.,),target_label=0)
    monkeypatch.setattr(attack,'_load',lambda seed: None)
    attack._networks = {0: FixedQ()}
    out = attack.generate_raw([infile],np.array([1]),seed=7)
    assert bool(out.intrinsic_feasible_mask[0])
    rebuilt = out.raw_adversarial[0]
    assert isinstance(rebuilt,PcapFlow)
    assert rebuilt.records[2] == capture.records[2]  # victim ACK byte-identical
    assert rebuilt.records[0].frame == capture.records[0].frame
    after, _, _ = _pcap_tcp_packets(rebuilt)  # independent checksum/PCAP reparse
    assert [len(p['payload']) for p in after[:2]] == [3,3]
    assert b''.join(p['payload'] for p in after[:2]) == b'abcdef'
    assert after[-1]['ack'] == 106
    outfile = tmp_path/'candidate.pcap'
    _write_pcap(outfile, rebuilt)
    assert _read_pcap(outfile) == rebuilt
    assert not outfile.samefile(infile)


def test_unregistered_lee_calibration_cannot_publish_an_unusable_detector(tmp_path):
    """Model training precedes Lee calibration; absent target must fail closed."""
    from runtime.experiment import ExperimentStore
    from workflow.preflight import preflight_action
    from core.exceptions import ConfigurationError
    from defenses.lee_contract import POLICIES
    store = ExperimentStore(tmp_path/'experiment', dataset='ciciomt2024', create=True)
    model_path = store.model_path('mlp','none',1)
    config = {'model': {'name':'mlp','checkpoint':str(model_path),
                        'training':{'defense_mode':'none'}},
              'attack':{'name':'pgd'},
              'detector':{'enabled':True,'name':'mahalanobis_multilayer_val_calibrated',**POLICIES}}
    preflight_action(store,config,'train_nids',[1])  # Registered calibration is a separate stage.
    with pytest.raises(ConfigurationError,match='Unregistered model'):
        preflight_action(store,config,'calibrate_detector',[1])


def test_original_amd_gan_stress_cannot_be_submitted_as_per_flow_asr_matrix():
    shell=(Path(__file__).resolve().parents[1]/'scripts/run_matrix_benchmark.sh').read_text()
    assert 'amd_gan) echo' in shell
    assert 'distributional' in shell and 'not per-flow' in shell
