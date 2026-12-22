"""Source-alignment regressions: original-method mechanisms without target leakage."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import pytest
import torch

from attacks.feature_space.a2pm import A2PMAttack
from attacks.feature_space.transformer_gan import _TransformerGenerator, _TransformerDiscriminator

NAMES = ("PL", "IAT", "DIR", "WIN", "FLG", "TTL")


def test_a2pm_source_ratios_and_patience_explicit():
    attack=A2PMAttack(feature_names=NAMES,patience=2)
    assert attack.patterns[0]['ratio']==.1 and attack.patterns[0]['max_ratio']==.3
    assert attack.patience==2
    with pytest.raises(ValueError,match='max_ratio'):
        A2PMAttack(patterns=[dict(type='interval',features=[1],ratio=.5,max_ratio=.3)])


def test_a2pm_reference_interval_ratio_never_exceeds_valid_range():
    from attacks.feature_space.a2pm import _fit_patterns, _transform_patterns
    specs=[dict(type='interval',features=[0],probability=1.,ratio=.1,max_ratio=.3)]
    before=np.array([[.5],[.8]])
    out=_transform_patterns(before,specs,_fit_patterns(np.array([[0.],[1.]]),specs),
                             [np.random.default_rng(5)],np.ones_like(before,dtype=bool))
    assert np.all(out>=0) and np.all(out<=1) and np.all(np.abs(out-before)<=.3)


def test_transformer_nids_model2_exposes_feedforward_width_and_attention_mask():
    generator = _TransformerGenerator(6, model_dim=16, num_heads=2, num_layers=1,
                                      noise_dim=2, feedforward_dim=32).eval()
    discriminator = _TransformerDiscriminator(6, model_dim=16, num_heads=2,
                                               num_layers=1, feedforward_dim=32).eval()
    assert generator.encoder.layers[0].linear1.out_features == 32
    assert discriminator.encoder.layers[0].linear1.out_features == 32
    assert generator.encoder.layers[0].self_attn.num_heads == 2
    mask = torch.tensor([[True, True, False, False]])
    clean = torch.zeros((1, 4, 6), dtype=torch.float32)
    noise = torch.zeros((1, 4, 2), dtype=torch.float32)
    out = generator(clean, noise, mask)
    assert torch.equal(out[:, 2:], torch.zeros_like(out[:, 2:]))
    assert torch.isfinite(discriminator(clean, mask)).all()


def test_publication_roles_distinguish_distributional_and_evasion_methods():
    inventory = Path(__file__).resolve().parents[1] / 'attacks' / 'PRIMARY_METHOD_FIDELITY.csv'
    with inventory.open(newline='', encoding='utf-8') as handle:
        rows = {row['method']: row for row in csv.DictReader(handle)}
    assert rows['amd_gan']['publication_role'] == 'distributional_stress'
    assert 'square' not in rows  # retired non-original coordinate search
    assert rows['problem_space_dummy']['publication_role'] == 'diagnostic'
    assert rows['trades']['publication_role'] == 'defense_only'
    assert rows['a2pm']['publication_role'] in ('primary_evasion', 'adapted_evasion')
    assert all(row['paper_section_or_code'] for row in rows.values())


def test_a2pm_stops_after_real_consecutive_unsuccessful_queries_with_clean_physical():
    from attacks.feature_space.a2pm import A2PMAttack, _fit_patterns
    class Oracle:
        def __init__(self): self.records=0
        def predict(self,values): self.records+=len(values); return np.ones(len(values),dtype=int)
    specs=[dict(type='interval',features=[1],probability=1.,ratio=.1,max_ratio=.3)]
    attack=A2PMAttack(patterns=specs,feature_names=NAMES,max_iterations=6,patience=2)
    attack._load_patterns=lambda seed:None; attack._input_shape=(6,)
    attack._normalization_mean=torch.zeros(6); attack._normalization_std=torch.ones(6)
    train=np.array([[100.,.1,0.,300.,0.,32.],[100.,.9,0.,300.,0.,32.]],dtype=np.float64)
    attack._states={1:_fit_patterns(train,specs)}; attack._class_specs={1:specs}
    oracle=Oracle(); attack.bind_model(oracle)
    source=np.array([[100.,.5,0.,300.,0.,32.]],dtype=np.float64)
    result=attack.generate(source,np.array([1]),seed=3,normalization_mean=np.zeros(6),
        normalization_std=np.ones(6),valid_mask=np.array([[True]]),_clean_authoritative_physical=source)
    assert result.metadata['iterations']==2 and result.metadata['stop_reason']=='no_new_evasions'
    assert result.queries.tolist()==[3] and oracle.records==3
    np.testing.assert_array_equal(result.authoritative_physical[:,[0,2,3,4,5]],source[:,[0,2,3,4,5]])


@pytest.mark.held_workstream
def test_mirage_offline_ack_block_reconstruction_keeps_bytes_and_victim_unchanged():
    from attacks.problem_space.mirage import _parse_blocks, _reconstruct_flow, _topology_verified
    class ConstantQ(torch.nn.Module):
        def forward(self, observations, lengths):
            return torch.ones((len(observations), 1), dtype=torch.float32)
    flow = [
        {'direction': 0, 'timestamp': 1., 'payload': b'abc', 'seq': 100, 'ack': 0, 'flags': 'PA'},
        {'direction': 0, 'timestamp': 1.1, 'payload': b'def', 'seq': 103, 'ack': 0, 'flags': 'PA'},
        {'direction': 0, 'timestamp': 1.2, 'payload': b'ghi', 'seq': 106, 'ack': 0, 'flags': 'PA'},
        {'direction': 1, 'timestamp': 1.3, 'payload': b'', 'seq': 444, 'ack': 109, 'flags': 'A'},
    ]
    blocks = _parse_blocks(flow, 2, 5)
    assert blocks == [(0, 1, 2)]
    candidate, trace = _reconstruct_flow(flow, blocks, ConstantQ(), length_actions=(4,),
        time_factors=(1.,), min_payload=2, max_payload=5, max_history=8, time_scale=1.)
    assert candidate is not None and len(trace) == 2
    assert candidate[3] is flow[3]
    assert [len(p['payload']) for p in candidate[:3]] == [3, 4, 2]
    assert b''.join(p['payload'] for p in candidate[:3]) == b'abcdefghi'
    assert _topology_verified(flow, candidate, blocks, 2, 5)
    candidate[0]['payload'] = b'corrupt'
    assert not _topology_verified(flow, candidate, blocks, 2, 5)


def test_tdtce_record_loss_ignores_padded_gradients():
    from attacks.feature_space.tdtce import _record_sum_mean
    values = torch.tensor([[[2., 4.], [300., 400.]]], requires_grad=True)
    mask = torch.tensor([[[True, True], [False, False]]])
    loss = _record_sum_mean(values, mask)
    loss.backward()
    assert loss.item() == pytest.approx(6.)
    assert torch.equal(values.grad[0, 1], torch.zeros(2))


def test_nidsgan_source_soft_hinge_has_no_radial_replacement():
    from attacks.feature_space.nids_gan import NIDSGANAttack
    attack=NIDSGANAttack(epsilon=.3)
    attack._class_bounds={1:(torch.full((3,),-10.),torch.full((3,),10.))}
    delta=torch.tensor([[3.,4.,0.],[0.,0.,0.]])
    out=attack._constrained_candidate(torch.zeros_like(delta),delta,torch.ones_like(delta),torch.ones(2,dtype=torch.long))
    torch.testing.assert_close(out,delta)
    assert torch.relu(delta.norm(dim=1)-.3).mean()==pytest.approx(2.35)


def test_report_publication_admission_is_label_only():
    from scripts.native_recipe_report import _publication_role
    assert _publication_role('pgd') == 'primary_evasion'
    with pytest.raises(ValueError, match='missing/ambiguous'):
        _publication_role('square')
    for name in ('amd_gan', 'trades', 'problem_space_dummy'):
        assert _publication_role(name) != 'primary_evasion'
    with pytest.raises(ValueError, match='missing/ambiguous'):
        _publication_role('unregistered_attack')


def _check_method_yaml_inventory(*, defense_only: bool) -> None:
    """Keep active source metadata strict; defer only defense-only comparisons."""
    import json
    import yaml

    inventory = Path(__file__).resolve().parents[1] / 'attacks' / 'PRIMARY_METHOD_FIDELITY.csv'
    base = inventory.parents[1]
    with inventory.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if not row['configuration'].endswith('.yaml'):
                continue
            if (row['publication_role'] == 'defense_only') != defense_only:
                continue
            config_path = base / row['configuration']
            recorded = json.loads(row['native_yaml_settings_json'])
            actual = yaml.safe_load(config_path.read_text(encoding='utf-8'))
            assert recorded == actual, f"Stale {row['method']} setting inventory: {config_path}"


def test_method_yaml_inventory_matches_current_native_settings():
    _check_method_yaml_inventory(defense_only=False)


@pytest.mark.held_workstream
def test_deferred_defense_yaml_inventory_matches_current_native_settings():
    """Retain the complete defense snapshot contract for later defense qualification."""
    _check_method_yaml_inventory(defense_only=True)


def test_a2pm_old_checkpoint_fails_closed_after_pattern_policy_change(tmp_path):
    from attacks.feature_space.a2pm import _FORMAT_VERSION
    assert _FORMAT_VERSION==6
    checkpoint=tmp_path/'a2pm.pt'; torch.save(dict(attack_name='a2pm',format_version=4,seed=1),checkpoint)
    attack=A2PMAttack(feature_names=NAMES,checkpoint=str(checkpoint))
    with pytest.raises(ValueError,match='format'): attack._load_patterns(1)
