"""Regression tests for free-rollout policy state, spectral mixing and conservative discharge."""
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from surrogate.deeponet import PlantNormalisation
from surrogate.dynamics import DynamicsEnsemble, FourierLayer, make_model
from surrogate.train_plant import geometry_from_sumo_config

ROOT = Path(__file__).resolve().parents[1]


def config(family):
    cfg = yaml.safe_load((ROOT / 'configs' / f'{family}.yaml').read_text())
    scenario = yaml.safe_load((ROOT / 'configs/scenario.yaml').read_text())
    cfg['data'].update(geometry=geometry_from_sumo_config(scenario), K=120)
    return cfg


@pytest.mark.parametrize('family', ['mlp', 'fno', 'ctm_residual'])
def test_independent_rows_and_prefixes(family):
    if family == 'ctm_residual':
        pytest.importorskip('numba')
    torch.manual_seed(492)
    torch.set_num_threads(1)
    cfg, norm = config(family), PlantNormalisation(21., 17.)
    models = [make_model(cfg).eval() for _ in range(2)]
    if family == 'ctm_residual':
        models[1].coeff.copy_(torch.tensor([.4, 0., 4., 5., 1.]))
    ens = DynamicsEnsemble(models, norm, cfg, {}, 'cpu')
    rng = np.random.default_rng(591)
    history = rng.uniform(.2, 1.2, (3, 2, 120)).astype(np.float32)
    rho, q = ens.predict_full(history)
    cache = ens.new_branch_cache(3)
    rows = np.arange(3)
    for k, members in [([0,0,0], [0,1,0]), ([1,1,1], [0,1,0]), ([8,2,5], [0,0,1]),
                       ([0,3,6], [1,0,1])]:
        k, members = np.array(k), np.array(members)
        changed = history.copy()
        for i in rows:
            changed[i,:,k[i]+1:] = 100.
        r,s = ens.predict_step_cached(changed, k, members, cache)
        np.testing.assert_allclose(r, rho[members,rows,:,k], rtol=3e-5, atol=2e-4)
        np.testing.assert_allclose(s, q[members,rows,k], rtol=3e-5, atol=3e-3)
    cache.reset_rows(1)
    k = np.array([1,0,7])
    r,s = ens.predict_all_members_step_cached(history,k,cache)
    for m in range(2):
        np.testing.assert_allclose(r[m],rho[m,rows,:,k],rtol=3e-5,atol=2e-4)
        np.testing.assert_allclose(s[m],q[m,rows,k],rtol=3e-5,atol=3e-3)


def test_fourier_truncation_matches_explicit_padding():
    torch.manual_seed(17)
    layer = FourierLayer(4, 5)
    x = torch.randn(3, 24, 4)
    y = torch.fft.rfft(x,dim=1)
    expected = torch.zeros_like(y)
    expected[:,:5] = torch.einsum('bmi,mio->bmo', y[:,:5], torch.view_as_complex(layer.weights))
    expected = torch.nn.functional.gelu(torch.fft.irfft(expected,n=24,dim=1)+layer.local(x))
    torch.testing.assert_close(layer(x), expected)


def test_ctm_zero_correction_and_conservation():
    pytest.importorskip('numba')
    from surrogate.ctm import CTMPlant
    cfg = config('ctm_residual')
    calibrated = CTMPlant(cfg['model']['scenario'], cfg['model']['params'])
    hybrid = make_model(cfg)
    norm = calibrated.norm
    rng = np.random.default_rng(143)
    u = rng.uniform(.25,1.0,(3,2,120)).astype(np.float32)
    main = u[:,0].astype(float)*norm.demand_scale
    ramp = u[:,1].astype(float)*norm.inflow_scale
    r,q = hybrid.replay(u,norm)
    rr,qq = calibrated.rollout(main,ramp)
    np.testing.assert_allclose(r,rr.transpose(0,2,1),rtol=3e-6,atol=2e-5)
    np.testing.assert_allclose(q,qq,rtol=3e-6,atol=5e-4)
    hybrid.coeff.copy_(torch.tensor([.4,-.1,2.,1.,1.]))
    state = hybrid.initial(3)
    exit_mass = np.zeros(3)
    for k in range(120):
        _, out = hybrid.step_cached(state,np.arange(3),u[:,:,k],norm)
        exit_mass += out.astype(float)*calibrated.dt/3600.
        offered = (main[:,:k+1]+ramp[:,:k+1]).sum(1)*calibrated.dt/3600.
        np.testing.assert_allclose(offered,exit_mass+state.sum(1),atol=2e-5,rtol=1e-8)
    assert np.max(abs(out-q[:,-1]))>1.


def test_direct_checkpoint_and_manifestless_member_loading(tmp_path):
    from surrogate.deeponet import DeepONetEnsemble, load_plant_checkpoint
    cfg = config('mlp')
    norm = PlantNormalisation(20.,15.)
    path = tmp_path/'member_0/best.pt'
    path.parent.mkdir()
    torch.save(dict(config=cfg, normalization=norm.to_dict(), model_state_dict=make_model(cfg).state_dict()),path)
    model, _, _ = load_plant_checkpoint(path)
    ensemble = DeepONetEnsemble.load(tmp_path)
    assert ensemble.M == 1 and type(ensemble.members[0]) is type(model)
