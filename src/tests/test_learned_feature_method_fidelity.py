"""Independent source contracts for the learned feature-space packet adaptations (no user data)."""
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

NAMES = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')
ROOT = Path(__file__).resolve().parents[2]


def test_tdtce_paper_figure3_final_rms_normalization():
    from attacks.feature_space.tdtce import TDiTBackbone
    net=TDiTBackbone(2,8,6,3,2,num_heads=2)
    assert isinstance(net.final_norm,nn.RMSNorm)


@pytest.fixture
def author_a2pm(monkeypatch):
    author_root = ROOT / 'research_sources/authors/a2pm-main'
    if not (author_root / 'a2pm/a2pm.py').is_file():
        pytest.skip('Optional local author A2PM reference is unavailable')
    monkeypatch.syspath_prepend(str(author_root))
    # Author release predates NumPy 2. This alias only restores the removed
    # membership API; author algorithm files remain untouched.
    monkeypatch.setattr(np, 'in1d', np.isin, raising=False)
    from a2pm.a2pm import A2PMethod
    return A2PMethod


@pytest.mark.author_reference
@pytest.mark.parametrize('reverse', [False, True])
def test_a2pm_order_and_physical_draws_match_author(author_a2pm, reverse):
    from attacks.feature_space.a2pm import _fit_patterns, _transform_patterns
    specs = [dict(type='interval', features=[0, 1], integer_features=[0],
                  probability=.7, ratio=.15, max_ratio=.3),
             dict(type='combination', features=[0, 1, 2], locked_features=[2], probability=.8)]
    if reverse:
        specs.reverse()
    train = np.array([[10., .1, 0.], [20., .2, 0.], [30., .3, 1.], [40., .4, 1.]])
    values = train.copy()
    author = author_a2pm(tuple(specs), seed=31).fit(train, np.ones(4,dtype=int))
    states = _fit_patterns(train, specs)
    rngs = [np.random.default_rng(31) for _ in specs]
    for _ in range(4):
        values = _transform_patterns(values, specs, states, rngs, np.ones_like(values, dtype=bool))
        expected = author.transform(train, np.ones(4,dtype=int))
        np.testing.assert_array_equal(values, expected)
        train = expected


def test_a2pm_pattern_locks_do_not_globally_freeze_interval_features():
    from attacks.feature_space.a2pm import _fit_patterns, _transform_patterns
    specs = [dict(type='interval', features=[0], integer_features=[0], probability=1., ratio=.5),
             dict(type='combination', features=[0, 1], locked_features=[0], probability=1.)]
    train = np.array([[10., 100.], [20., 200.]])
    out = _transform_patterns(train[:1], specs, _fit_patterns(train, specs),
                              [np.random.default_rng(3) for _ in specs], np.ones((1,2),bool))
    # 15 has no legal locked tuple: constrained no-op, never cross-lock fallback.
    np.testing.assert_array_equal(out, [[15.,100.]])


@pytest.mark.author_reference
def test_a2pm_public_candidate_matches_author_direction_draw(author_a2pm):
    from attacks.feature_space.a2pm import A2PMAttack
    physical=np.array([[100.,.5,0.,300.,2.,64.]],np.float64)
    training=np.repeat(physical,2,axis=0); training[:,1]=[.1,.9]
    spec=[dict(type='interval',features=[1],probability=1.,ratio=.1)]
    author=author_a2pm(tuple(spec),seed=4).fit(training,np.ones(2,dtype=int))
    expected=author.transform(physical,np.ones(1,dtype=int))
    from attacks.feature_space.a2pm import _fit_patterns
    attack = A2PMAttack(patterns=spec, feature_names=NAMES, patience=0, max_iterations=1)
    attack._states = {1: _fit_patterns(training, spec)}
    attack._class_specs = {1: spec}
    attack._input_shape=(6,); attack._normalization_mean=torch.zeros(6); attack._normalization_std=torch.ones(6)
    attack._load_patterns=lambda seed:None
    class Oracle:
        def predict(self,values,valid_mask=None): return np.ones(len(values),dtype=int)
    attack.bind_model(Oracle())
    result=attack.generate(physical,np.ones(1,dtype=int),
        seed=4,normalization_mean=np.zeros(6),normalization_std=np.ones(6),
        valid_mask=np.ones((1,1),bool),_clean_authoritative_physical=physical)
    np.testing.assert_allclose(np.asarray(result.authoritative_physical),expected,rtol=0,atol=1e-7)


def test_a2pm_physical_class_controller_and_unchanged_query_patience():
    from attacks.feature_space.a2pm import A2PMAttack, _fit_patterns
    spec = [dict(type='interval', features=[1], probability=1., ratio=.1)]
    attack = A2PMAttack(patterns=spec, feature_names=NAMES, max_iterations=3, patience=0)
    physical = np.array([[[100.,1e-13,0.,300.,0.,64.]]], dtype=np.float64)
    attack._states = {1:_fit_patterns(physical.reshape(-1,6),spec), 0:None}
    attack._class_specs = {1:spec, 0:None}
    attack._input_shape=(1,6)
    attack._normalization_mean=torch.zeros(6)
    attack._normalization_std=torch.ones(6)
    attack._load_patterns=lambda seed:None
    class Oracle:
        def __init__(self):
            self.masks=[]
        def predict(self, x, valid_mask=None):
            self.masks.append(np.array(valid_mask))
            return np.ones(len(x),dtype=int)
    oracle=Oracle()
    attack.bind_model(oracle)
    result=attack.generate(physical,np.array([1]),seed=3,valid_mask=np.ones((1,1),bool),
        normalization_mean=np.zeros(6),normalization_std=np.ones(6),
        _clean_authoritative_physical=physical)
    assert attack.operates_on_physical_features
    assert result.queries.tolist()==[4] and result.metadata['iterations']==3
    assert len(oracle.masks)==4 and all(m.tolist()==[[True]] for m in oracle.masks)
    np.testing.assert_array_equal(result.authoritative_physical,physical)
    with pytest.raises(ValueError,match='Unknown class'):
        attack.generate(physical,np.array([2]),seed=3,valid_mask=np.ones((1,1),bool),
            normalization_mean=np.zeros(6),normalization_std=np.ones(6),
            _clean_authoritative_physical=physical)


def test_nidsgan_source_hinge_is_not_replaced_by_radial_projection():
    from attacks.feature_space.nids_gan import NIDSGANAttack
    attack=NIDSGANAttack(epsilon=.3)
    attack._class_bounds={1:(torch.tensor([-10.,-10.]),torch.tensor([10.,10.]))}
    x=torch.zeros(1,2)
    delta=torch.tensor([[3.,4.]],requires_grad=True)
    out=attack._constrained_candidate(x,delta,torch.ones_like(x),torch.tensor([1]))
    torch.testing.assert_close(out,delta)
    out.sum().backward()
    torch.testing.assert_close(delta.grad,torch.ones_like(delta))


def test_nidsgan_gp_and_alternating_component_goldens():
    from attacks.feature_space.nids_gan import NIDSGANAttack, _gradient_penalty
    attack=NIDSGANAttack(epsilon=.3,alpha=.1,beta=.2,gradient_penalty=2.)
    generator=nn.Linear(2,2,bias=False)
    critic=nn.Linear(2,1,bias=False)
    with torch.no_grad():
        generator.weight.copy_(torch.eye(2))
        critic.weight.copy_(torch.tensor([[3.,4.]]))
    x=torch.tensor([[1.,2.],[2.,1.]])
    mask=torch.tensor([[1.,0.],[1.,0.]])
    attack._class_bounds={1:(torch.tensor([-10.,-10.]),torch.tensor([10.,10.]))}
    labels=torch.ones(2,dtype=torch.long)
    assert _gradient_penalty(critic,x,x+1).item()==pytest.approx(16.)
    attack._surrogate_logits=lambda a,v:torch.stack((a[:,0],-a[:,0]),1)
    g_before=generator.weight.detach().clone()
    c_before=critic.weight.detach().clone()
    total,adv,wgan,hinge=attack._generator_step(generator,critic,
        torch.optim.SGD(generator.parameters(),lr=.01),x,mask,None,labels)
    fake=x+(x*mask)
    expected_adv=torch.nn.functional.cross_entropy(torch.stack((fake[:,0],-fake[:,0]),1),torch.zeros(2,dtype=torch.long))
    expected_wgan=-(fake @ c_before.T).mean()
    assert adv==pytest.approx(expected_adv.item())
    assert wgan==pytest.approx(expected_wgan.item())
    assert hinge==pytest.approx(1.2)
    assert total==pytest.approx((expected_adv+.1*expected_wgan+.2*1.2).item())
    torch.testing.assert_close(critic.weight,c_before)
    assert not torch.equal(generator.weight,g_before)
    g_before=generator.weight.detach().clone()
    attack._critic_step(generator,critic,torch.optim.SGD(critic.parameters(),lr=.01),x,mask,labels)
    torch.testing.assert_close(generator.weight,g_before)
    assert not torch.equal(critic.weight,c_before)


@pytest.mark.parametrize('mode',['full','diagonal'])
def test_tdtce_mahalanobis_metric_scale_and_padding_gradient(mode):
    from attacks.feature_space.tdtce import _mahalanobis_loss
    inverse=torch.tensor([[2.,1.],[1.,2.]]) if mode=='full' else torch.tensor([2.,2.])
    x=torch.tensor([[[1.],[9.]]],requires_grad=True)
    loss=_mahalanobis_loss(x,torch.zeros(2),inverse,mode,torch.tensor([[True,False]]))
    assert loss.item()==pytest.approx(2.)
    torch.testing.assert_close(torch.autograd.grad(loss,x)[0],torch.tensor([[[4.],[0.]]]))
    all_valid=torch.ones((1,2),dtype=torch.bool)
    torch.testing.assert_close(_mahalanobis_loss(x,torch.zeros(2),inverse,mode,all_valid),
                               _mahalanobis_loss(x,torch.zeros(2),inverse,mode))


def test_tdtce_dataset_uses_canonical_float64_forward_encoding():
    from attacks.feature_space.tdtce import _NormalizedArrayDataset
    from core.dual_representation import encode_normalized32
    physical=np.array([[100000001.]],dtype=np.float64)
    data=_NormalizedArrayDataset(physical,np.array([1]),np.array([0]),
                                 np.array([1e8],np.float32),np.ones(1,np.float32))
    expected=encode_normalized32(physical,('IAT',),np.array([1e8]),np.ones(1))
    np.testing.assert_array_equal(data[0][0].numpy(),expected[0])


def test_tdtce_vae_loss_reductions_and_gradients():
    from attacks.feature_space.tdtce import _vae_losses
    rec=torch.tensor([[[2.,3.],[100.,200.]]],requires_grad=True)
    mu=torch.tensor([[[1.,2.],[50.,60.]]],requires_grad=True)
    logvar=torch.zeros_like(mu,requires_grad=True)
    pred=torch.tensor([[[3.,4.],[100.,200.]]],requires_grad=True)
    losses=_vae_losses(rec,torch.zeros_like(rec),mu,logvar,pred,torch.zeros_like(pred),torch.tensor([[True,False]]))
    assert {k:v.item() for k,v in losses.items()}==pytest.approx(dict(rec=13.,kl=5.,pre=25.))
    sum(losses.values()).backward()
    torch.testing.assert_close(rec.grad,torch.tensor([[[4.,6.],[0.,0.]]]))
    torch.testing.assert_close(mu.grad,torch.tensor([[[2.,4.],[0.,0.]]]))
    assert torch.isfinite(logvar.grad).all()
    torch.testing.assert_close(pred.grad,torch.tensor([[[6.,8.],[0.,0.]]]))


def test_tdtce_six_blocks_execute_gru_conditioning_and_source_class():
    from attacks.feature_space.tdtce import TDiTBackbone
    torch.manual_seed(4)
    net=TDiTBackbone(2,8,6,3,2,patch_size=4,num_heads=2)
    assert sum(isinstance(m,nn.GRU) for m in net.modules())==6
    # Make the conditioned path observably nonzero without relying on initialization training.
    for name,p in net.named_parameters():
        if 'modulation.weight' in name:
            nn.init.normal_(p,std=.1)
    calls=[]
    hooks=[b.register_forward_hook(lambda *args:calls.append(1)) for b in net.blocks]
    z=torch.randn(2,20,2,requires_grad=True)
    valid=torch.zeros(2,20,dtype=torch.bool)
    valid[1,:3]=True
    out=net(z,torch.tensor([1,2]),torch.tensor([1,2]),valid_mask=valid)
    assert len(calls)==6 and torch.count_nonzero(out[0])==0 and torch.count_nonzero(out[1,3:])==0
    out.sum().backward()
    assert net.class_embedding.weight.grad[2].abs().sum()>0
    assert z.grad[1,3:].abs().sum()==0
    for hook in hooks:
        hook.remove()


@pytest.mark.held_workstream
def test_amd_author_densification_retains_original_and_noisy_copies():
    from attacks.feature_space.amd_gan import _densify
    x=np.array([[-1.,.1],[1.,.2]],dtype=np.float32)
    out=_densify(x,factor=3,sigma=.02,rng=np.random.default_rng(4))
    assert out.shape==(6,2) and np.all(np.abs(out)<=1.)
    assert sum(np.array_equal(row,x[0]) for row in out)==1
    assert sum(np.array_equal(row,x[1]) for row in out)==1
    np.testing.assert_array_equal(out,_densify(x,factor=3,sigma=.02,rng=np.random.default_rng(4)))


@pytest.mark.held_workstream
def test_amd_large_regime_does_not_draw_or_shuffle_during_densification():
    from attacks.feature_space.amd_gan import _densify
    rng=np.random.default_rng(4)
    before=rng.bit_generator.state
    x=np.arange(12,dtype=np.float32).reshape(6,2)/12
    actual=_densify(x,factor=1,sigma=0.,rng=rng)
    assert rng.bit_generator.state==before
    np.testing.assert_array_equal(actual,x)


@pytest.mark.held_workstream
def test_amd_named_population_plan_and_native_support():
    from attacks.feature_space.amd_gan import plan_class_populations, ciciomt_scenarios
    populations=ciciomt_scenarios()
    names=tuple(populations['Scenario_A'])
    mapping={name:i for i,name in enumerate(names)}
    plan=plan_class_populations(populations,mapping,scale=.001)
    assert len(names)==13 and sum(plan['Scenario_A'].values())==13
    assert sum(plan['Scenario_B'].values())==55
    assert sum(plan['Scenario_C'].values())==85
    assert sum(plan['Scenario_D'].values())==61
    with pytest.raises(ValueError,match='class'):
        plan_class_populations(populations,{'benign':0,'attack':1})
    with pytest.raises(ValueError):
        plan_class_populations({'A':{'benign':float('nan')}},mapping)


def test_amd_per_record_evasion_fails_closed():
    from attacks.feature_space.amd_gan import AMDGANFeatureAttack
    attack=AMDGANFeatureAttack(continuous_idx=[1],categorical_idx=[0,2,3,4,5],feature_names=NAMES)
    with pytest.raises(NotImplementedError,match='distribution'):
        attack.generate(np.zeros((1,20,6),np.float64),np.ones(1,dtype=int))


def test_transformer_exception_remains_single_and_excluded():
    import csv
    with (ROOT/'src/attacks/PRIMARY_METHOD_FIDELITY.csv').open() as f:
        rows={r['method']:r for r in csv.DictReader(f)}
    assert rows['transformer_gan']['publication_role']=='custom_placeholder'
    assert rows['amd_gan']['publication_role']=='distributional_stress'
    source=(ROOT/'src/attacks/feature_space/transformer_gan.py').read_text()
    assert source.count('@register_attack(')==1


def test_original_mechanism_admission_and_named_exceptions():
    import csv
    from scripts.native_recipe_report import _paper_admitted
    with (ROOT/'src/attacks/PRIMARY_METHOD_FIDELITY.csv').open() as stream:
        rows={row['method']:row for row in csv.DictReader(stream)}
    assert all(_paper_admitted(rows[name]) for name in ('a2pm','nids_gan','tdtce'))
    assert all(not _paper_admitted(rows[name]) for name in ('amd_gan','transformer_gan','tantra'))
    assert all(rows[name]['fidelity_label']!='paper_exact' for name in rows)


@pytest.mark.author_reference
@pytest.mark.parametrize('value', [-.2, 0., .5, 1., 1.2])
def test_a2pm_author_interval_boundaries_and_missing_values(author_a2pm, value):
    from attacks.feature_space.a2pm import _fit_patterns, _transform_patterns
    specs=[dict(type='interval',features=[0],probability=1.,ratio=.1,missing_value=.5)]
    train=np.array([[0.],[1.]])
    source=np.array([[value]])
    author=author_a2pm(tuple(specs),seed=4).fit(train,np.ones(2,dtype=int))
    actual=_transform_patterns(source,specs,_fit_patterns(train,specs),[np.random.default_rng(4)],np.ones_like(source,dtype=bool))
    np.testing.assert_array_equal(actual,author.transform(source,np.ones(1,dtype=int)))


@pytest.mark.parametrize('flat',[False,True])
def test_a2pm_mixed_masks_and_exact_physical_tiny_iat(flat):
    from attacks.feature_space.a2pm import A2PMAttack, _fit_patterns
    from core.dual_representation import encode_normalized32
    lengths=[0,1,3,19,20]
    valid=np.arange(20)[None,:]<np.array(lengths)[:,None]
    x=np.zeros((5,20,6),np.float64)
    x[:]=[100.,1e-13,0.,300.,2.,64.]
    x[:,1,2]=1.
    x[~valid]=[0.,0.,-1.,-1.,-1.,0.]
    specs=[dict(type='interval',features=[0,1,2,3,4,5],probability=1.,ratio=.1)]
    train=np.array([[80.,1e-14,0.,100.,0.,32.],[200.,1e-12,1.,1000.,5.,128.]])
    source=x.reshape(5,-1) if flat else x
    attack=A2PMAttack(patterns=specs,feature_names=NAMES,patience=0,max_iterations=2)
    attack._states={1:_fit_patterns(train,specs)}
    attack._class_specs={1:specs}
    attack._input_shape=source.shape[1:]
    attack._normalization_mean=torch.zeros(6)
    attack._normalization_std=torch.ones(6)
    attack._load_patterns=lambda seed:None
    class Oracle:
        def predict(self,values,valid_mask=None):
            assert np.array_equal(valid_mask,valid)
            protected=(~valid)|(x[:,:,2]==1.)
            shaped=values.reshape(x.shape)
            expected=encode_normalized32(x,NAMES,np.zeros(6),np.ones(6))
            np.testing.assert_array_equal(shaped[protected],expected[protected])
            np.testing.assert_array_equal(shaped[:,:,[2,4]],expected[:,:,[2,4]])
            return np.ones(5,dtype=int)
    attack.bind_model(Oracle())
    result=attack.generate(source,np.ones(5,dtype=int),seed=4,valid_mask=valid,
        normalization_mean=np.zeros(6),normalization_std=np.ones(6),_clean_authoritative_physical=source)
    physical=np.asarray(result.authoritative_physical).reshape(x.shape)
    protected=(~valid)|(x[:,:,2]==1.)
    np.testing.assert_array_equal(physical[protected].view('u8'),x[protected].view('u8'))
    assert result.queries.tolist()==[3]*5


@pytest.mark.parametrize('flat',[False,True])
def test_tdtce_reverse_generation_protects_victim_before_masked_surrogate(flat):
    from attacks.feature_space.tdtce import TDTCEAttack
    from models.wrapper import PyTorchModelWrapper
    from core.query_meter import ModelQueryMeter
    from core.dual_representation import encode_normalized32
    lengths=[0,1,3,19,20]
    valid=np.arange(20)[None,:]<np.array(lengths)[:,None]
    physical=np.zeros((5,20,6),np.float64)
    physical[:]=[100.,1e-13,0.,300.,2.,64.]
    physical[:,1,2]=1.
    physical[~valid]=[0.,0.,-1.,-1.,-1.,0.]
    x=encode_normalized32(physical,NAMES,np.zeros(6),np.ones(6))
    if flat:
        x=x.reshape(5,-1)
        physical=physical.reshape(5,-1)
    seen=[]
    conditions=[]
    class Model(nn.Module):
        def forward(self,values,valid_mask=None):
            assert valid_mask.shape==(len(values),20)
            seen.append((values.detach().numpy(),valid_mask.detach().numpy()))
            return torch.zeros(len(values),3)
    class VAE(nn.Module):
        def encode(self,values):
            return values[:,:,:2]*0,values[:,:,:2]*0
        def decode(self,values,output_ndim=3):
            return torch.full((*values.shape[:2],6),1000.)
    class Noise(nn.Module):
        def forward(self,values,t,labels,valid_mask=None):
            conditions.extend(labels.tolist())
            return values*0
    attack=TDTCEAttack(feature_names=NAMES,immutable_features=('DIR','FLG'),timesteps=2,batch_size=2)
    attack._generator_checkpoint=dict(input_shape=list(x.shape[1:]),feature_names=NAMES,
        immutable_features=['DIR','FLG'],is_flattened_sequence=flat,sequence_length=20,
        feature_dim=6,num_classes=3,target_label=0,model_config=dict(timesteps=2))
    attack._vae=VAE()
    attack._tdiT=Noise()
    attack._load_generator=lambda device,seed:None
    attack._betas,attack._alphas,attack._alpha_bars=attack._diffusion_schedule(2,torch.device('cpu'))
    class Wrapper(PyTorchModelWrapper):
        def _forward(self, values, valid_mask=None):
            # Same bijective packet view as the existing transfer adapter.
            return super()._forward(self._tensor(values).reshape(-1,20,6),valid_mask=valid_mask)
    wrapper=Wrapper(Model())
    attack.bind_model(wrapper)
    with ModelQueryMeter(wrapper) as meter:
        result=attack.generate(x,np.array([1,2,1,2,1]),seed=5,valid_mask=valid,
            normalization_mean=np.zeros(6),normalization_std=np.ones(6),_clean_authoritative_physical=physical)
    assert conditions==[1,2,1,2,1,2,1,2,1,1]  # two reverse steps per bounded slice
    candidate=np.concatenate([v for v,m in seen]).reshape(5,20,6)
    pristine=x.reshape(candidate.shape)
    protected=(~valid)|(pristine[:,:,2]==1.)
    np.testing.assert_array_equal(candidate[protected],pristine[protected])
    np.testing.assert_array_equal(candidate[:,:,[2,4]],pristine[:,:,[2,4]])
    assert meter.counts.inference_records==5 and meter.counts.gradient_forward_records==0
    assert result.queries.tolist()==[1]*5


def test_tdtce_train_gaussian_population_psd_and_padding_independence():
    from attacks.feature_space.tdtce import _estimate_train_mahalanobis
    x=np.array([[[1.],[900.]],[[3.],[5.]],[[1000.],[2000.]]],np.float64)
    valid=np.array([[True,False],[True,True],[True,True]])
    args=dict(mean=np.zeros(1),std=np.ones(1),valid_mask=valid,batch_size=1,
              full_covariance_max_dim=5,ridge=.1,feature_names=('IAT',))
    center,inverse,mode=_estimate_train_mahalanobis(x,np.array([0,1]),**args)
    np.testing.assert_allclose(center,[2.,5.])
    assert mode=='full' and np.linalg.eigvalsh(inverse).min()>0
    expected=np.diag([1/2.1,10.])
    np.testing.assert_allclose(inverse,expected,rtol=1e-6)
    x[0,1,0]=-1e10
    x[2]=1e10
    a,b,_=_estimate_train_mahalanobis(x,np.array([0,1]),**args)
    np.testing.assert_array_equal(a,center)
    np.testing.assert_array_equal(b,inverse)


def test_tdtce_vae_stochastic_reparameterization_and_all_five_gradient_paths():
    from attacks.feature_space.tdtce import TrafficVAE,TDiTBackbone,_vae_losses,_mahalanobis_loss,_forward_targeted_loss
    torch.manual_seed(3)
    vae=TrafficVAE(2,2,8)
    net=TDiTBackbone(2,8,6,3,2,num_heads=2)
    x=torch.randn(2,3,2)
    valid=torch.tensor([[True,False,False],[True,True,True]])
    rec,mu,lv,z=vae(x)
    a=vae.reparameterize(mu,lv)
    b=vae.reparameterize(mu,lv)
    assert not torch.equal(a,b)
    predicted=net(z,torch.tensor([1,2]),torch.tensor([1,2]),valid)
    generated=vae.decode(z-predicted)
    losses=_vae_losses(rec,x,mu,lv,predicted,torch.ones_like(predicted),valid)
    losses['adv']=_forward_targeted_loss(torch.stack((generated.sum((1,2)),-generated.sum((1,2))),1),torch.ones(2,dtype=torch.long),0)
    losses['mahal']=_mahalanobis_loss(generated,torch.zeros(6),torch.eye(6),'full',valid)
    for name,loss in losses.items():
        grads=torch.autograd.grad(loss,tuple(vae.parameters())+tuple(net.parameters()),retain_graph=True,allow_unused=True)
        assert any(g is not None and g.abs().sum()>0 for g in grads),name
        assert all(g is None or torch.isfinite(g).all() for g in grads),name


@pytest.mark.held_workstream
def test_amd_multicategory_gumbel_sampling_is_seeded_and_restores_ambient_rng(monkeypatch):
    from attacks.feature_space.amd_gan import AMDGANFeatureAttack,_Generator
    attack=AMDGANFeatureAttack(continuous_idx=[1],categorical_idx=[0,2,3,4,5],latent_dim=4,feature_names=NAMES)
    codes={j:np.array([-1.,1.],np.float32) for j in (0,2,3,4,5)}
    g=_Generator(4,6,(8,8,8),[1],codes,.7)
    key=(1,(0.,2.)); attack._checkpoints={key:dict(state=g.state_dict(),hidden=(8,8,8),
        min=torch.zeros(6,dtype=torch.float64),span=torch.ones(6,dtype=torch.float64),
        constant=torch.zeros(6,dtype=torch.bool),categories={j:torch.from_numpy(v) for j,v in codes.items()},
        physical_categories={j:torch.tensor([10.,20.],dtype=torch.float64) for j in codes})}
    attack.training_summary={key:dict(sample_count=4)}
    monkeypatch.setattr(attack,'_load_generator',lambda *args:None)
    state=torch.get_rng_state()
    first=attack.sample_class_distribution(class_label=1,count=12,seed=42)
    assert torch.equal(torch.get_rng_state(),state)
    torch.rand(300)
    second=attack.sample_class_distribution(class_label=1,count=12,seed=42)
    np.testing.assert_array_equal(first,second)
    assert set(first[:,0])=={10.,20.}


@pytest.mark.author_reference
@pytest.mark.held_workstream
def test_amd_author_scenario_counts_all_three_profiles():
    import ast
    from attacks.feature_space.amd_gan import plan_class_populations
    # Extract literal DATASETS only; never execute imports, TensorFlow, IO or main.
    reference = ROOT / 'research_sources/authors/AMD-GAN-main/tests/05_stress_test_nids.py'
    if not reference.is_file():
        pytest.skip('Optional local author AMD-GAN reference is unavailable')
    source = reference.read_text()
    tree=ast.parse(source)
    assignment=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='DATASETS' for t in n.targets))
    # Only SCENARIOS is evaluated, with restricted builtins needed by the
    # Edge-IIoT literal comprehension. All other source expressions stay inert.
    total_expected={'cicids2017':[22000,55000,85000,61000],
                    'unsw-nb15':[25000,55000,85000,61000],
                    'edgeiiot':[20000,55000,99900,71000]}
    for key,profile in zip(assignment.value.keys,assignment.value.values):
        name=ast.literal_eval(key)
        scenarios=next(v for k,v in zip(profile.keys,profile.values) if ast.literal_eval(k)=='SCENARIOS')
        raw=eval(compile(ast.Expression(scenarios),'<author scenario literals>','eval'),{'__builtins__':{},'enumerate':enumerate})
        counts={k:v['distribution'] for k,v in raw.items()}
        classes=tuple(counts['Scenario_A'])
        mapping={c:i for i,c in enumerate(classes)}
        planned=plan_class_populations(counts,mapping)
        assert [sum(c.values()) for c in planned.values()]==total_expected[name]
        for scenario,named in counts.items():
            assert planned[scenario]=={mapping[k]:v for k,v in named.items()}


def test_a2pm_combination_respects_mandatory_locks_beyond_pattern_declaration():
    from attacks.feature_space.a2pm import _fit_patterns, _transform_patterns
    specs=[dict(type='combination',features=[0,1],probability=1.)]
    train=np.array([[10.,2.],[20.,4.]])
    out=_transform_patterns(train[:1],specs,_fit_patterns(train,specs),
        [np.random.default_rng(3)],np.array([[True,False]]))
    np.testing.assert_array_equal(out,[[10.,2.]])


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-.1,1.1])
def test_tdtce_ddpm_rejects_invalid_marginals(bad):
    from attacks.feature_space.tdtce import ddpm_forward_noising
    with pytest.raises(ValueError):
        ddpm_forward_noising(torch.ones(1,1,1),torch.zeros(1,1,1),torch.tensor(bad))


def test_nidsgan_soft_hinge_does_not_bypass_independent_final_budget():
    from types import SimpleNamespace
    from attacks.feature_space.nids_gan import NIDSGANAttack
    from models.wrapper import PyTorchModelWrapper
    from evaluator.engine import EvaluationEngine
    from constraints.gatekeeper import UniversalConstraintGatekeeper
    from core.dual_representation import encode_normalized32
    physical=np.array([[100.,.5,0.,2048.,2.,64.],[120.,.5,0.,2048.,2.,64.]],np.float64)
    from fixtures.ciciomt2024.numerical_source import single_tcp_rows, tcp_source_view
    physical, occupied = single_tcp_rows(physical)
    stats=SimpleNamespace(mean=np.zeros(6,np.float32),std=np.ones(6,np.float32))
    class Generator(nn.Module):
        def forward(self,values):
            delta=torch.zeros_like(values)
            delta[:,1]=5.
            return delta
    class Target:
        def __init__(self):
            self.calls=[]
        def predict(self,values):
            self.calls.append(len(values))
            return np.ones(len(values),dtype=int)
    target=Target()
    source=PyTorchModelWrapper(nn.Linear(120,2))
    attack=NIDSGANAttack(epsilon=.3,feature_names=NAMES)
    attack._generator=Generator()
    attack._loaded_seed=1
    attack._input_shape=(120,)
    attack._class_bounds={1:(torch.full((120,), -100.),torch.full((120,),1e6))}
    # The independent gate must reject an over-budget raw optimizer proposal
    # even if a producer bypasses its own native L2 finalizer.
    # A deliberately noncompliant generator still returns both mandatory forms.
    from attacks.result import AttackResult
    def over_budget_pair(x, y, **kwargs):
        candidate = np.array(kwargs['_clean_authoritative_physical'], dtype=np.float64, copy=True)
        candidate[:, 1] += 5.0
        return AttackResult(
            adversarial=encode_normalized32(candidate, NAMES, stats.mean, stats.std),
            authoritative_physical=candidate,
            feature_names=NAMES,
        )
    attack.generate = over_budget_pair
    engine=EvaluationEngine(target,attack,UniversalConstraintGatekeeper(strict=True,
        normalization_mean=stats.mean,normalization_std=stats.std),attack_model=source,
        target_normalization=stats,attack_normalization=stats,class_labels=(0,1),strict_constraints=True)
    result=engine.run(encode_normalized32(physical,NAMES,stats.mean,stats.std),np.ones(2,dtype=int),
        feature_names=NAMES,clean_physical=physical,valid_mask=occupied, source_view=tcp_source_view(physical, occupied))
    assert result.accepted_mask.tolist()==[False,False]
    assert target.calls==[2] and result.metrics['attack_eligible_sample_count']==2
    assert result.metrics['asr']==0 and result.metrics['scored_sample_count']==0


@pytest.mark.held_workstream
def test_amd_actual_training_uses_source_densification_and_isolated_optimizer_steps(monkeypatch):
    import attacks.feature_space.amd_gan as module
    attack=module.AMDGANFeatureAttack(continuous_idx=[1],categorical_idx=[0,2,3,4,5],
        feature_names=NAMES,latent_dim=4,training_steps_nano=1,critic_steps_nano=2)
    models={}
    steps=[]
    generator_type=module._Generator
    critic_type=module._Critic
    adam=torch.optim.Adam
    def generator(*args,**kwargs):
        models['G']=generator_type(*args,**kwargs)
        return models['G']
    def critic(*args,**kwargs):
        models['D']=critic_type(*args,**kwargs)
        return models['D']
    def optimizer(params,**kwargs):
        params=list(params)
        kind='G' if params[0] is next(models['G'].parameters()) else 'D'
        result=adam(params,**kwargs)
        step=result.step
        def observed(*args,**kwargs):
            other=models['D' if kind=='G' else 'G']
            before=[p.detach().clone() for p in other.parameters()]
            value=step(*args,**kwargs)
            for p,q in zip(other.parameters(),before):
                torch.testing.assert_close(p,q,rtol=0,atol=0)
            steps.append(kind)
            return value
        result.step=observed
        return result
    densifications=[]
    densify=module._densify
    def observed_densify(values,**kwargs):
        result=densify(values,**kwargs)
        densifications.append((len(values),len(result),kwargs['sigma']))
        return result
    monkeypatch.setattr(module,'_Generator',generator)
    monkeypatch.setattr(module,'_Critic',critic)
    monkeypatch.setattr(torch.optim,'Adam',optimizer)
    monkeypatch.setattr(module,'_densify',observed_densify)
    monkeypatch.setattr(attack,'_xai_correlation',lambda *args:.99)
    x=np.array([[[100.,1e-14,0.,2048.,2.,64.]],[[120.,2e-14,0.,2048.,2.,64.]]],np.float64)
    accepted,summary=attack._fit_clusters(x,np.array([1,1]),np.ones((2,1),bool),torch.device('cpu'),None)
    assert steps==['D','D','G'] and densifications==[(2,40,.03)]
    state=next(iter(accepted.values()))
    assert not state['constant'][1] and 0<state['span'][1]<1e-12
    assert next(iter(summary.values()))['sample_count']==2


@pytest.mark.held_workstream
def test_amd_fixed_real_train_diagnostic_metrics_and_missing_support(monkeypatch):
    from attacks.feature_space.amd_gan import AMDGANFeatureAttack
    attack=AMDGANFeatureAttack(continuous_idx=[1],categorical_idx=[0,2,3,4,5],feature_names=NAMES)
    attack._checkpoints={(0,(0.,2.)):{},(1,(0.,2.)):{}}
    monkeypatch.setattr(attack,'_load_generator',lambda *args:None)
    def sample(*,class_label,count,seed):
        # Controlled distribution shift: both synthetic classes have PL=0.
        return np.tile(np.array([0.,.1,0.,2048.,2.,64.],np.float64),(count,1))
    monkeypatch.setattr(attack,'sample_class_distribution',sample)
    train=np.tile(np.array([0.,.1,0.,2048.,2.,64.],np.float64),(20,1,1))
    train[10:,0,0]=100.
    labels=np.repeat([0,1],10)
    args=dict(train_packets=train,train_labels=labels,train_valid_mask=np.ones((20,1),bool),
        train_sample_ids=[f't{i}' for i in range(20)],test_packets=train.copy(),test_labels=labels.copy(),
        test_valid_mask=np.ones((20,1),bool),test_sample_ids=[f'x{i}' for i in range(20)],
        class_mapping={'benign':0,'attack':1},populations={'Scenario_A':{'benign':2,'attack':2},
            'Scenario_B':{'benign':1,'attack':3}},scale=1.,seed=4,classifier_trees=5)
    report=attack.distribution_stress(**args)
    assert report['real_test_baseline']['macro_f1']==1.
    a=report['stress_scenarios']['Scenario_A']
    b=report['stress_scenarios']['Scenario_B']
    assert a['macro_f1']==pytest.approx(1/3) and b['macro_f1']==pytest.approx(.2)
    assert b['macro_precision']==pytest.approx(.125) and b['macro_recall']==pytest.approx(.5)
    assert b['class_support']=={'0':1,'1':3} and b['confusion_matrix']==[[1,0],[3,0]]
    assert b['delta_macro_f1_vs_real_test']==pytest.approx(-.8)
    attack._checkpoints.pop((1,(0.,2.)))
    with pytest.raises(ValueError,match='Missing required'):
        attack.distribution_stress(**args)
