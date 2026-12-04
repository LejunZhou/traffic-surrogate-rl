"""M14 causal GRU DeepONet: boundary histories to density and exit flow.

The branch encodes [offered mainline demand / 2500, admitted ramp flow / 1600]
at 30-second intervals. The trunk encodes (x/L, interval-start time/T).
Each query combines the current-index branch features with channel-specific
trunk features. Density is z-scored; exit flow is scaled by 2500 veh/h.
The input scale 1600 is retained from training; physical M14 discharge is 1200.
"""

import torch
import torch.nn as nn
import json as _json
import math as _math
from pathlib import Path as _Path
import numpy as _np


class GRUBranch(nn.Module):
    """Unidirectional GRU read out at every step (causal by construction)."""

    def __init__(self, in_channels: int = 2, hidden: int = 128, layers: int = 2, latent_dim: int = 256) -> None:
        super().__init__()
        self.gru = nn.GRU(in_channels, hidden, num_layers=layers, batch_first=True)
        self.out = nn.Linear(hidden, latent_dim)
        self.latent_dim = int(latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x.transpose(1, 2))
        return self.readout(h, torch.arange(h.shape[1], device=h.device))

    def readout(self, h: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        return self.out(h)




class PlantTrunk(nn.Module):
    """(x/L, t/T) -> 2p latent, optionally with Fourier features of the coordinates."""

    def __init__(self, hidden: int = 512, layers: int = 3, latent_dim: int = 256, fourier_features: int = 0,
                 fourier_scale: float = 4.0) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_fourier = int(fourier_features)
        in_dim = 2
        if self.n_fourier > 0:
            gen = torch.Generator().manual_seed(0)
            self.register_buffer("B", torch.randn(2, self.n_fourier, generator=gen) * fourier_scale)
            in_dim = 2 + 2 * self.n_fourier
        mods = []
        d = in_dim
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        mods.append(nn.Linear(d, 2 * self.latent_dim))
        self.net = nn.Sequential(*mods)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        """xt: (..., 2) -> (..., 2p)"""
        if self.n_fourier > 0:
            proj = 2 * _math.pi * xt @ self.B
            xt = torch.cat([xt, torch.sin(proj), torch.cos(proj)], dim=-1)
        return self.net(xt)


class PlantDeepONet(nn.Module):
    """Two-output DeepONet plant model (density and flow fields)."""

    def __init__(self, branch: nn.Module, trunk: PlantTrunk) -> None:
        super().__init__()
        if branch.latent_dim != trunk.latent_dim:
            raise ValueError("branch and trunk latent_dim must match")
        self.branch = branch
        self.trunk = trunk
        self.p = int(trunk.latent_dim)
        self.bias_rho = nn.Parameter(torch.zeros(1))
        self.bias_q = nn.Parameter(torch.zeros(1))
        self.scale = 1.0 / _math.sqrt(self.p)

    def combine(self, b: torch.Tensor, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """b: (B, Nq, p), tau: (B, Nq, 2p) -> rho_hat (B, Nq), q_hat (B, Nq)"""
        tau_rho, tau_q = tau[..., : self.p], tau[..., self.p:]
        rho = (b * tau_rho).sum(-1) * self.scale + self.bias_rho
        q = (b * tau_q).sum(-1) * self.scale + self.bias_q
        return rho, q

    def gather_branch(self, b_all: torch.Tensor, query_k: torch.Tensor) -> torch.Tensor:
        """b_all: (B, K, p); query_k: (B, Nq) long -> (B, Nq, p)"""
        idx = query_k.unsqueeze(-1).expand(-1, -1, b_all.shape[-1])
        return torch.gather(b_all, 1, idx)

    def forward(self, branch_in: torch.Tensor, query_k: torch.Tensor, query_xt: torch.Tensor):
        """
        branch_in: (B, 2, K); query_k: (B, Nq) long; query_xt: (B, Nq, 2)
        Returns (rho_hat, q_hat), each (B, Nq).
        """
        b_all = self.branch(branch_in)
        b = self.gather_branch(b_all, query_k)
        tau = self.trunk(query_xt)
        return self.combine(b, tau)

    @torch.no_grad()
    def trunk_table(self, x_norm: torch.Tensor, t_norm: torch.Tensor) -> torch.Tensor:
        """Cache tau for a grid: x_norm (Nx,), t_norm (K,) -> (K, Nx, 2p)."""
        K, Nx = t_norm.shape[0], x_norm.shape[0]
        xt = torch.stack(torch.meshgrid(t_norm, x_norm, indexing="ij"), dim=-1)   # (K, Nx, 2) as (t, x)
        xt = xt[..., [1, 0]]                                                     # -> (x, t)
        return self.trunk(xt.reshape(-1, 2)).reshape(K, Nx, 2 * self.p)


class GRUDirectBranch(GRUBranch):
    """GRU encoder with an MLP read-out straight to the fixed outputs (no trunk).

    `head_layers` = 0 keeps GRUBranch's single linear read-out.
    """

    def __init__(self, in_channels: int, hidden: int, layers: int, n_outputs: int,
                 head_hidden: int = 512, head_layers: int = 3, time_steps: int | None = None) -> None:
        super().__init__(in_channels, hidden, layers, n_outputs)
        self.time_steps = time_steps
        input_dim = hidden + int(time_steps is not None)
        if head_layers > 0:
            mods, d = [], input_dim
            for _ in range(head_layers):
                mods += [nn.Linear(d, head_hidden), nn.GELU()]
                d = head_hidden
            mods.append(nn.Linear(d, n_outputs))
            self.out = nn.Sequential(*mods)
        elif time_steps is not None:
            self.out = nn.Linear(input_dim, n_outputs)

    def readout(self, h: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        if self.time_steps is not None:
            t = (steps.to(h) / self.time_steps).expand(h.shape[:-1]).unsqueeze(-1)
            h = torch.cat((h, t), dim=-1)
        return self.out(h)


class PlantGRUDirect(nn.Module):
    """Non-operator baseline: GRU history encoder -> the Nx detector densities and the exit flow.

    Same inputs, targets, loss and causal read-out as PlantDeepONet, but without the trunk: output j is the
    prediction at node j of `x_nodes` = (detector positions / L, then the exit 1.0), and a query (x, t) selects
    its node. The optional clock uses the interval index k/K before the decoder. It exposes PlantDeepONet's interface, with one-hot selectors in place of trunk
    features, so the trainer, DeepONetEnsemble, the surrogate environment and Surrogate-MPC use it unchanged.
    """

    def __init__(self, branch: GRUDirectBranch, x_nodes) -> None:
        super().__init__()
        self.branch = branch
        self.register_buffer("x_nodes", torch.as_tensor(_np.asarray(x_nodes, dtype=_np.float32)))
        self.p = int(self.x_nodes.shape[0])
        if branch.latent_dim != self.p:
            raise ValueError("GRU-direct branch outputs must match the number of output nodes")

    def selector(self, x_norm: torch.Tensor) -> torch.Tensor:
        """x_norm (...,) -> one-hot output node (..., p); queries off the detector/exit grid are an error."""
        dist = (x_norm.unsqueeze(-1) - self.x_nodes).abs()
        min_dist, idx = dist.min(-1)
        if bool((min_dist > 1e-3).any()):
            raise ValueError("GRU-direct predicts only at the detector stations and the exit")
        return torch.nn.functional.one_hot(idx, self.p).to(x_norm.dtype)

    def combine(self, b: torch.Tensor, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """b: (B, Nq, p) outputs, tau: (B, Nq, 2p) selectors -> the selected output, for both channels."""
        v = (b * tau[..., : self.p]).sum(-1)
        return v, v

    gather_branch = PlantDeepONet.gather_branch

    def forward(self, branch_in: torch.Tensor, query_k: torch.Tensor, query_xt: torch.Tensor):
        b = self.gather_branch(self.branch(branch_in), query_k)
        v = (b * self.selector(query_xt[..., 0])).sum(-1)
        return v, v

    @torch.no_grad()
    def trunk_table(self, x_norm: torch.Tensor, t_norm: torch.Tensor) -> torch.Tensor:
        """Selectors for a grid: (K, Nx, 2p), the same at every time."""
        sel = self.selector(x_norm.to(self.x_nodes.device))
        return torch.cat([sel, sel], -1).unsqueeze(0).expand(t_norm.shape[0], -1, -1).clone()


def build_plant_model(model_cfg: dict, K: int = 120, geometry: dict | None = None) -> PlantDeepONet:
    bcfg = dict(model_cfg.get("branch", {}))
    tcfg = dict(model_cfg.get("trunk", {}))
    p = int(bcfg.get("latent_dim", tcfg.get("latent_dim", 256)))
    btype = str(bcfg.get("type", "gru"))
    if btype == "gru_direct":
        geometry = geometry or {}
        x_grid = _np.asarray(geometry.get("x_grid_m", (_np.arange(19) + 1) * 100.0), dtype=_np.float64)
        x_nodes = _np.append(x_grid / float(geometry.get("highway_length_m", 2000.0)), 1.0)
        head = dict(model_cfg.get("head", {}))
        branch = GRUDirectBranch(int(bcfg.get("in_channels", 2)), int(bcfg.get("hidden", 128)), int(bcfg.get("layers", 2)),
                                 len(x_nodes), int(head.get("hidden_dim", 512)), int(head.get("layers", 3)),
                                 time_steps=K if head.get("include_time", False) else None)
        return PlantGRUDirect(branch, x_nodes)
    if btype != "gru":
        raise ValueError(f"M14 supports the causal GRU branch, got {btype!r}")
    branch = GRUBranch(int(bcfg.get("in_channels", 2)), int(bcfg.get("hidden", 128)), int(bcfg.get("layers", 2)), p)
    trunk = PlantTrunk(int(tcfg.get("hidden_dim", 512)), int(tcfg.get("layers", 3)), p,
                       int(tcfg.get("fourier_features", 0)), float(tcfg.get("fourier_scale", 4.0)))
    return PlantDeepONet(branch, trunk)


class PlantNormalisation:
    """Scales shared by the dataset, trainer, environment and evaluation."""

    def __init__(self, density_mean: float, density_std: float, demand_scale: float = 2500.0,
                 inflow_scale: float = 1600.0, flow_scale: float = 2500.0,
                 outflow_clip_max: float = 3000.0, *, initial_state: dict | None = None) -> None:
        self.density_mean = float(density_mean)
        self.density_std = max(float(density_std), 1e-6)
        self.demand_scale = float(demand_scale)
        self.inflow_scale = float(inflow_scale)
        self.flow_scale = float(flow_scale)
        self.initial_state = dict(initial_state or {})
        self.outflow_clip_max = float(outflow_clip_max)

    def to_dict(self) -> dict:
        data = {"mean_density": self.density_mean, "std_density": self.density_std,
                "demand_scale": self.demand_scale, "inflow_scale": self.inflow_scale,
                "flow_scale": self.flow_scale, "initial_state": self.initial_state}
        if self.outflow_clip_max != 3000.0:
            data["outflow_clip_max"] = self.outflow_clip_max
        return data

    @classmethod
    def from_dict(cls, d: dict) -> "PlantNormalisation":
        return cls(d["mean_density"], d["std_density"], d.get("demand_scale", 2500.0),
                   d.get("inflow_scale", 1600.0), d.get("flow_scale", 2500.0),
                   d.get("outflow_clip_max", 3000.0), initial_state=d.get("initial_state"))

    def branch_input(self, mainline_vph, ramp_inflow_vph) -> _np.ndarray:
        return _np.stack([_np.asarray(mainline_vph, dtype=_np.float32) / self.demand_scale,
                          _np.asarray(ramp_inflow_vph, dtype=_np.float32) / self.inflow_scale], axis=-2)

    def density_to_z(self, rho):
        return (rho - self.density_mean) / self.density_std

    def z_to_density(self, z):
        return z * self.density_std + self.density_mean


def load_plant_checkpoint(path: str | _Path, device: str = "cpu") -> tuple[PlantDeepONet, dict, PlantNormalisation]:
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    K = int(cfg.get("data", {}).get("K", 120))
    if cfg["model"].get("family") in {"mlp", "fno", "ctm_residual", "ctm_calibrated"}:
        from surrogate.dynamics import make_model
        model = make_model(cfg)
    else:
        model = build_plant_model(cfg["model"], K=K, geometry=cfg.get("data", {}).get("geometry"))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt, PlantNormalisation.from_dict(ckpt["normalization"])


class BranchCache:
    """GRU hidden state of every (member, row) pair for step-by-step prediction.

    h[m] (layers, n, hidden) is member m's state after steps[m, i] inputs of row i. `reset_rows` must be called
    when a row starts a new history (the environment does this on every slot reset).
    """

    def __init__(self, n_members: int, layers: int, n_rows: int, hidden: int, device: torch.device) -> None:
        self.h = torch.zeros(n_members, layers, n_rows, hidden, device=device)
        self.steps = _np.zeros((n_members, n_rows), dtype=_np.int64)

    def reset_rows(self, rows) -> None:
        rows = _np.atleast_1d(_np.asarray(rows, dtype=_np.int64))
        self.h[:, :, torch.from_numpy(rows).to(self.h.device)] = 0.0
        self.steps[:, rows] = 0


class DeepONetEnsemble:
    """M GRU DeepONet members loaded from <dir>/manifest.json.

    predict_step(branch (n, 2, K), k (n,), member (n,)) -> rho (n, Nx), q_out (n,)
    predict_step_cached(..., cache)  same outputs, GRU advanced one input per call (environment stepping)
    predict_full(branch (n, 2, K)) -> rho (M, n, Nx, K), q_out (M, n, K)
    """

    def __init__(self, members: list[PlantDeepONet], norm: PlantNormalisation, config: dict,
                 x_grid_m: _np.ndarray, highway_length_m: float, duration_s: float, dt_ctrl_s: float,
                 manifest: dict | None = None, device: str = "cpu") -> None:
        self.members = members
        self.norm = norm
        self.config = config
        self.manifest = manifest or {}
        self.device = torch.device(device)
        self.x_grid = _np.asarray(x_grid_m, dtype=_np.float32)
        self.L = float(highway_length_m)
        self.T = float(duration_s)
        self.dt = float(dt_ctrl_s)
        self.K = int(round(self.T / self.dt))
        self.Nx = int(len(self.x_grid))
        t_norm = torch.arange(self.K, dtype=torch.float32) * self.dt / self.T
        x_norm = torch.cat([torch.from_numpy(self.x_grid / self.L), torch.tensor([1.0])])   # detectors + exit
        self.tables = [m.trunk_table(x_norm, t_norm).to(self.device) for m in self.members]   # (K, Nx+1, 2p)
        self.x_norm, self.t_norm = x_norm, t_norm

    @property
    def M(self) -> int:
        return len(self.members)

    @classmethod
    def load(cls, ensemble_dir: str | _Path, device: str = "cpu", members: list[int] | None = None) -> "DeepONetEnsemble":
        d = _Path(ensemble_dir)
        man_path = d / "manifest.json"
        if man_path.exists():
            manifest = _json.loads(man_path.read_text())
            paths = [d / m for m in manifest["members"]]
        else:
            paths = sorted(d.glob("member_*/best.pt"))
            manifest = {"members": [str(p.relative_to(d)) for p in paths]}
        if members is not None:
            paths = [paths[i] for i in members]
        if not paths:
            raise FileNotFoundError(f"no ensemble members under {d}")
        model_cfg = manifest.get("model")
        if model_cfg is None:
            model_cfg = torch.load(paths[0], map_location="cpu", weights_only=False)["config"]["model"]
        if model_cfg.get("family") in {"mlp", "fno", "ctm_residual", "ctm_calibrated"}:
            from surrogate.dynamics import DynamicsEnsemble
            return DynamicsEnsemble.load(paths, manifest, device)
        models, norm, cfg = [], None, None
        for p in paths:
            m, ckpt, n = load_plant_checkpoint(p, device)
            models.append(m.to(device)); norm = norm or n; cfg = cfg or ckpt["config"]
        data = cfg.get("data", {})
        geometry = manifest.get("geometry") or data.get("geometry") or {}
        x_grid = _np.asarray(geometry.get("x_grid_m", data.get("x_grid_m", (_np.arange(19) + 1) * 100.0)), dtype=_np.float32)
        return cls(models, norm, cfg, x_grid, float(geometry.get("highway_length_m", data.get("highway_length_m", 2000.0))),
                   float(geometry.get("duration_s", data.get("duration_s", 3600.0))),
                   float(geometry.get("dt_ctrl_s", data.get("dt_ctrl_s", 30.0))), manifest, device)

    @torch.no_grad()
    def branch_all(self, branch_in: torch.Tensor, member: int) -> torch.Tensor:
        return self.members[member].branch(branch_in)

    @torch.no_grad()
    def predict_step(self, branch_in: _np.ndarray, k: _np.ndarray, member: _np.ndarray) -> tuple[_np.ndarray, _np.ndarray]:
        """Physical density at the detectors and exit flow (veh/h) at step k for each row."""
        n = branch_in.shape[0]
        rho = _np.zeros((n, self.Nx), dtype=_np.float32)
        q = _np.zeros(n, dtype=_np.float32)
        x = torch.from_numpy(_np.asarray(branch_in, dtype=_np.float32)).to(self.device)
        k = _np.asarray(k, dtype=_np.int64)
        member = _np.asarray(member, dtype=_np.int64)
        for m in _np.unique(member):
            rows = _np.where(member == m)[0]
            b_all = self.members[int(m)].branch(x[rows])                     # (r, K, p)
            kk = torch.from_numpy(k[rows]).to(self.device)
            b = b_all[torch.arange(len(rows)), kk]   # (r, p)
            rho[rows], q[rows] = self._read_out(int(m), b, kk)
        return rho, q

    def _read_out(self, m: int, b: torch.Tensor, kk: torch.Tensor) -> tuple[_np.ndarray, _np.ndarray]:
        """Branch features b (r, p) at steps kk (r,) -> physical density (r, Nx) and exit flow (r,)."""
        tau = self.tables[m][kk]                                             # (r, Nx+1, 2p)
        r_hat, q_hat = self.members[m].combine(b.unsqueeze(1).expand(-1, tau.shape[1], -1), tau)
        return (self.norm.z_to_density(r_hat[:, : self.Nx]).cpu().numpy(),
                (q_hat[:, self.Nx] * self.norm.flow_scale).cpu().numpy())

    def new_branch_cache(self, n: int) -> "BranchCache":
        gru = self.members[0].branch.gru
        return BranchCache(self.M, gru.num_layers, n, gru.hidden_size, self.device)

    @torch.no_grad()
    def predict_step_cached(self, branch_in: _np.ndarray, k: _np.ndarray, member: _np.ndarray,
                            cache: "BranchCache") -> tuple[_np.ndarray, _np.ndarray]:
        """predict_step with the GRU advanced by one input per call instead of rerun over the whole history.

        The branch is causal, so its read-out at step k depends only on the hidden state after inputs 0..k-1
        and on input k: the outputs equal predict_step's up to float round-off, at O(1) instead of O(K) cost.
        Contract: history entries a row has already consumed are not changed without `cache.reset_rows`.
        """
        n = branch_in.shape[0]
        rho = _np.zeros((n, self.Nx), dtype=_np.float32)
        q = _np.zeros(n, dtype=_np.float32)
        hist = _np.asarray(branch_in, dtype=_np.float32)
        k = _np.asarray(k, dtype=_np.int64)
        member = _np.asarray(member, dtype=_np.int64)
        for m in _np.unique(member):
            m = int(m)
            rows = _np.where(member == m)[0]
            branch = self.members[m].branch
            self._sync_cache(cache, m, rows, hist, k)
            idx = torch.from_numpy(rows).to(self.device)
            x_t = torch.from_numpy(hist[rows, :, k[rows]]).unsqueeze(1).to(self.device)     # (r, 1, 2): input k only
            out, h = branch.gru(x_t, cache.h[m][:, idx].contiguous())
            cache.h[m][:, idx] = h
            cache.steps[m, rows] = k[rows] + 1
            steps = torch.from_numpy(k[rows]).to(self.device)
            rho[rows], q[rows] = self._read_out(m, branch.readout(out[:, 0], steps), steps)
        return rho, q

    @torch.no_grad()
    def predict_all_members_step_cached(self, branch_in: _np.ndarray, k: _np.ndarray,
                                        cache: "BranchCache") -> tuple[_np.ndarray, _np.ndarray]:
        """predict_all_members_step through the incremental GRU (see predict_step_cached)."""
        outs = [self.predict_step_cached(branch_in, k, _np.full(len(k), m), cache) for m in range(self.M)]
        return _np.stack([r for r, _ in outs]), _np.stack([q for _, q in outs])

    def _sync_cache(self, cache: "BranchCache", m: int, rows: _np.ndarray, hist: _np.ndarray, k: _np.ndarray) -> None:
        """Rebuild the hidden state of rows whose member m has not consumed exactly inputs 0..k-1
        (a member that was not queried at the previous step, or a row queried out of order)."""
        stale = rows[cache.steps[m, rows] != k[rows]]
        for kb in _np.unique(k[stale]):
            sel = stale[k[stale] == kb]
            idx = torch.from_numpy(sel).to(self.device)
            if kb == 0:
                cache.h[m][:, idx] = 0.0
            else:
                x = torch.from_numpy(hist[sel, :, :kb]).to(self.device).transpose(1, 2)    # (r, kb, 2)
                _, h = self.members[m].branch.gru(x)
                cache.h[m][:, idx] = h
            cache.steps[m, sel] = kb

    @torch.no_grad()
    def predict_all_members_step(self, branch_in: _np.ndarray, k: _np.ndarray) -> tuple[_np.ndarray, _np.ndarray]:
        """(M, n, Nx) densities and (M, n) exit flows at step k for every member."""
        outs_r, outs_q = [], []
        for m in range(self.M):
            r, q = self.predict_step(branch_in, k, _np.full(len(k), m))
            outs_r.append(r); outs_q.append(q)
        return _np.stack(outs_r), _np.stack(outs_q)

    @torch.no_grad()
    def predict_full(self, branch_in: _np.ndarray, members: list[int] | None = None) -> tuple[_np.ndarray, _np.ndarray]:
        """Full space-time fields: rho (M, n, Nx, K) veh/km, q_out (M, n, K) veh/h."""
        x = torch.from_numpy(_np.asarray(branch_in, dtype=_np.float32)).to(self.device)
        n = x.shape[0]
        members = list(range(self.M)) if members is None else members
        rho_out = _np.zeros((len(members), n, self.Nx, self.K), dtype=_np.float32)
        q_out = _np.zeros((len(members), n, self.K), dtype=_np.float32)
        for j, m in enumerate(members):
            model = self.members[m]
            b_all = model.branch(x)                                          # (n, K, p)
            tau = self.tables[m]                                             # (K, Nx+1, 2p)
            b = b_all.unsqueeze(2).expand(-1, -1, tau.shape[1], -1)          # (n, K, Nx+1, p)
            r_hat, q_hat = model.combine(b, tau.unsqueeze(0).expand(n, -1, -1, -1))
            rho_out[j] = self.norm.z_to_density(r_hat[:, :, : self.Nx]).permute(0, 2, 1).cpu().numpy()
            q_out[j] = (q_hat[:, :, self.Nx] * self.norm.flow_scale).cpu().numpy()
        return rho_out, q_out
