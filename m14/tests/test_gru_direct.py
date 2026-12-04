"""GRU-direct baseline: drop-in contracts with the GRU DeepONet (causality, read-out at the detector grid,
training, ensemble stepping, surrogate environment). Torch + numpy only, no SUMO."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from surrogate.deeponet import DeepONetEnsemble, PlantGRUDirect, PlantNormalisation, build_plant_model, load_plant_checkpoint  # noqa: E402
from test_plant_surrogate import K, NX, X_GRID, _make_synthetic_store, _tiny_cfg  # noqa: E402

GEOMETRY = {"x_grid_m": X_GRID.tolist(), "highway_length_m": 2000.0}
SMALL = {"branch": {"type": "gru_direct", "hidden": 16, "layers": 2}, "head": {"hidden_dim": 32, "layers": 2}}


def _model(cfg=SMALL):
    return build_plant_model(cfg, geometry=GEOMETRY).eval()


def test_build_and_parameter_budget():
    from utils.config import load_config

    cfg = load_config(str(ROOT / "configs/gru_direct.yaml"))
    direct = build_plant_model(cfg["model"], geometry=GEOMETRY)
    deeponet = build_plant_model(load_config(str(ROOT / "configs/deeponet.yaml"))["model"])
    assert isinstance(direct, PlantGRUDirect) and direct.p == NX + 1
    n_direct = sum(p.numel() for p in direct.parameters())
    n_deeponet = sum(p.numel() for p in deeponet.parameters())
    assert 0.5 * n_deeponet < n_direct < n_deeponet          # same encoder; the head is a smaller decoder than the trunk
    linear = build_plant_model({"branch": {"type": "gru_direct"}, "head": {"layers": 0}}, geometry=GEOMETRY)
    assert isinstance(linear.branch.out, torch.nn.Linear) and linear.branch.out.out_features == NX + 1


def test_causal_and_reads_out_the_selected_node():
    torch.manual_seed(0)
    m = _model()
    x = torch.randn(2, 2, K)
    x2 = x.clone(); x2[:, :, 50:] += 3.0
    nodes = torch.cat([torch.tensor(X_GRID / 2000.0, dtype=torch.float32), torch.tensor([1.0])])
    query_k = torch.tensor([[10, 40, 49], [0, 60, 119]])
    query_xt = torch.stack([nodes[[0, 7, 19]], torch.rand(3)], -1).unsqueeze(0).expand(2, -1, -1)
    with torch.no_grad():
        out = m.branch(x)                                     # (2, K, Nx + 1)
        rho, q = m(x, query_k, query_xt)
        rho2, _ = m(x2, query_k, query_xt)
    assert torch.equal(rho, q)
    torch.testing.assert_close(rho[0], out[0, [10, 40, 49], [0, 7, 19]])
    torch.testing.assert_close(rho[1], out[1, [0, 60, 119], [0, 7, 19]])
    torch.testing.assert_close(rho2[0], rho[0])               # queries before step 50 ignore later inputs
    with torch.no_grad():
        t_free = m(x, query_k, torch.stack([query_xt[..., 0], torch.zeros_like(query_xt[..., 1])], -1))[0]
    torch.testing.assert_close(t_free, rho)                   # no time input: the history alone


def test_combined_training_targets_and_gradients_match_separate_queries():
    from surrogate.train_plant import predict_training_targets

    torch.manual_seed(7)
    model = _model({**SMALL, "head": {**SMALL["head"], "include_time": True}})
    x = torch.randn(2, 2, K)
    k = torch.randint(K, (2, 32))
    t = torch.arange(K).expand(2, -1)
    xq = model.x_nodes[torch.randint(NX, k.shape)]
    xt = torch.stack((xq, k / K), -1)
    exit_xt = torch.stack((torch.ones_like(t), t / K), -1)
    batch = {"branch": x, "query_k": k, "query_xt": xt, "exit_k": t, "exit_xt": exit_xt}
    dense = predict_training_targets(model, batch, "cpu")
    reference = (model(x, k, xt)[0], model(x, t, exit_xt)[1])
    for actual, expected in zip(dense, reference):
        torch.testing.assert_close(actual, expected)
    def gradients(outputs):
        return torch.autograd.grad(sum(v.square().mean() for v in outputs), tuple(model.parameters()))
    for actual, expected in zip(gradients(dense), gradients(reference)):
        torch.testing.assert_close(actual, expected)


def test_rejects_queries_off_the_detector_grid():
    m = _model()
    with pytest.raises(ValueError, match="detector stations"):
        m(torch.randn(1, 2, K), torch.zeros(1, 1, dtype=torch.long), torch.tensor([[[0.525, 0.1]]]))


@pytest.mark.parametrize("include_time", [False, True])
def test_ensemble_cached_step_matches_full(include_time):
    torch.manual_seed(1)
    cfg = {**SMALL, "head": {**SMALL["head"], "include_time": include_time}}
    members = [_model(cfg) for _ in range(2)]
    branch = members[0].branch
    h = torch.zeros(2, branch.gru.hidden_size)
    y = branch.readout(h, torch.tensor([0, K-1]))
    assert (not torch.equal(y[0], y[1])) == include_time
    ens = DeepONetEnsemble(members, PlantNormalisation(20.0, 15.0), {"model": SMALL}, X_GRID, 2000.0, 3600.0, 30.0)
    rng = np.random.default_rng(0)
    n = 4
    hist = rng.random((n, 2, K)).astype(np.float32)
    member = rng.integers(0, 2, n)
    cache = ens.new_branch_cache(n)
    rho_full, q_full = ens.predict_full(hist)
    for k in range(K):
        r_step, q_step = ens.predict_step(hist, np.full(n, k), member)
        r_inc, q_inc = ens.predict_step_cached(hist, np.full(n, k), member, cache)
        np.testing.assert_allclose(r_inc, r_step, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(q_inc, q_step, rtol=1e-5, atol=1e-2)
        np.testing.assert_allclose(r_step, rho_full[member, np.arange(n), :, k], rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(q_step, q_full[member, np.arange(n), k], rtol=1e-5, atol=1e-2)
    with torch.no_grad():
        raw = members[0].branch(torch.from_numpy(hist[:1]))[0]       # (K, Nx + 1) normalised outputs
    np.testing.assert_allclose(rho_full[0, 0], ens.norm.z_to_density(raw[:, :NX].numpy()).T, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(q_full[0, 0], raw[:, NX].numpy() * ens.norm.flow_scale, rtol=1e-5, atol=1e-2)


@pytest.fixture(scope="module")
def tiny_direct_ensemble(tmp_path_factory):
    from surrogate.train_plant import train_member
    from train_ensemble import write_manifest

    root = tmp_path_factory.mktemp("direct")
    store = _make_synthetic_store(root / "store")
    cfg = _tiny_cfg(store)
    cfg["model"] = {"branch": {"type": "gru_direct", "hidden": 16, "layers": 1}, "head": {"hidden_dim": 32, "layers": 1, "include_time": True}}
    out = root / "ens"
    for m in range(2):
        train_member(cfg, m, m, out / f"member_{m}", project_root=ROOT)
    write_manifest(out, cfg, "tiny", str(store))
    return out, store, cfg


def test_train_checkpoint_roundtrip_and_finetune(tiny_direct_ensemble, tmp_path):
    from sumo_env.rollout_store import RolloutStore
    from surrogate.train_plant import train_member

    out, store, cfg = tiny_direct_ensemble
    model, ckpt, _ = load_plant_checkpoint(out / "member_0" / "best.pt")
    assert isinstance(model, PlantGRUDirect) and ckpt["config"]["model"]["branch"]["type"] == "gru_direct"
    np.testing.assert_allclose(model.x_nodes.numpy()[:NX], X_GRID / 2000.0, rtol=1e-6)
    ens = DeepONetEnsemble.load(out)
    rho, q = ens.predict_step(np.full((2, 2, K), 0.5, np.float32), np.array([3, 90]), np.array([0, 1]))
    assert rho.shape == (2, NX) and q.shape == (2,) and np.all(np.isfinite(rho))
    # fine-tuning on an aggregation round resumes the architecture from the checkpoint
    fork = RolloutStore(store).fork(tmp_path / "fork")
    first = fork.files(split="train")[0]
    fork.append_round([(store / first, {"round": 1, "controller": {"type": "policy"}})])
    best = train_member(cfg, 0, 0, tmp_path / "ft", resume=out / "member_0" / "best.pt", finetune=True,
                        new_rounds=[1], project_root=ROOT)
    assert np.isfinite(best["metric"])
    assert isinstance(load_plant_checkpoint(tmp_path / "ft" / "best.pt")[0], PlantGRUDirect)


def test_surrogate_env_runs_on_gru_direct(tiny_direct_ensemble):
    from rl.surrogate_vec_env import SurrogateVecEnv

    out, _, _ = tiny_direct_ensemble
    cfg = {"project_root": str(ROOT), "ensemble_dir": str(out), "n_envs": 2, "ensemble_mode": "sample", "seed": 0,
           "profiles": {"family": "configs/demand.yaml"}, "sumo_config": "configs/scenario.yaml",
           "reward": {"form": "tts", "warmup_s": 90}, "symmetric_action": True, "observation": {"lookahead_steps": 0}}
    fast, slow = SurrogateVecEnv(cfg), SurrogateVecEnv({**cfg, "incremental_branch": False})
    np.testing.assert_allclose(fast.reset(), slow.reset(), rtol=1e-5, atol=1e-5)
    rng = np.random.default_rng(1)
    for _ in range(K + 5):
        a = rng.uniform(-1, 1, (2, 1)).astype(np.float32)
        of, rf, _, _ = fast.step(a)
        os_, rs, _, _ = slow.step(a)
        np.testing.assert_allclose(of, os_, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(rf, rs, rtol=1e-4, atol=1e-4)
        assert np.all(np.isfinite(of)) and np.all(np.isfinite(rf))
