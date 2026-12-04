"""Autoregressive surrogates for a fixed detector grid and admitted ramp flow."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from surrogate.deeponet import PlantNormalisation


class MLP(nn.Module):
    def __init__(self, nx, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(nx + 4, width), nn.GELU(),
                                 nn.Linear(width, width), nn.GELU(), nn.Linear(width, width),
                                 nn.GELU(), nn.Linear(width, nx + 1))

    def forward(self, state, forcing):
        return state + self.net(torch.cat((state, forcing), dim=-1))


class FourierLayer(nn.Module):
    """Truncated spectral convolution plus a learned pointwise map."""
    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        self.weights = nn.Parameter(torch.randn(modes, width, width, 2) / width)
        self.local = nn.Linear(width, width)

    def forward(self, x):
        spectrum = torch.fft.rfft(x, dim=1)
        active = spectrum[:, :self.modes].transpose(0, 1).contiguous()
        mixed = torch.bmm(active, torch.view_as_complex(self.weights))
        filtered = torch.fft.irfft(mixed.transpose(0, 1), n=x.shape[1], dim=1)
        return torch.nn.functional.gelu(filtered + self.local(x))


class SpatialFNO(nn.Module):
    def __init__(self, geometry, cfg):
        super().__init__()
        width, modes = cfg['width'], cfg['modes']
        stations = torch.tensor(geometry['x_grid_m'], dtype=torch.float32)
        upstream, merge = torch.zeros_like(stations), torch.zeros_like(stations)
        upstream[0] = 1
        merge[(stations - geometry['ramp_position_m']).abs().argmin()] = 1
        self.register_buffer('stations', stations / geometry['highway_length_m'])
        self.register_buffer('upstream', upstream)
        self.register_buffer('merge', merge)
        self.padding = cfg['padding']
        self.lift = nn.Linear(6, width)
        self.layers = nn.ModuleList(FourierLayer(width, modes) for _ in range(cfg['layers']))
        self.density = nn.Linear(width, 1)
        self.outflow = nn.Linear(width, 1)

    def forward(self, state, forcing):
        rho = state[:, :-1]
        channels = torch.stack((rho, state[:, -1:].expand_as(rho), self.stations.expand_as(rho),
                                forcing[:, :1] * self.upstream, forcing[:, 1:2] * self.merge,
                                forcing[:, 2:].expand_as(rho)), dim=-1)
        x = torch.nn.functional.pad(self.lift(channels), (0, 0, 0, self.padding))
        for layer in self.layers:
            x = layer(x)
        x = x[:, :rho.shape[1]]
        residual = torch.cat((self.density(x).squeeze(-1), self.outflow(x[:, -1])), dim=1)
        return state + residual


def make_model(cfg):
    model, geometry = cfg['model'], cfg['data']['geometry']
    if model['family'] == 'mlp':
        return MLP(len(geometry['x_grid_m']), model['width'])
    if model['family'] == 'fno':
        return SpatialFNO(geometry, model)
    if model['family'] in ('ctm_residual', 'ctm_calibrated'):
        from surrogate.ctm_residual import HybridCTM
        return HybridCTM(cfg)
    raise ValueError(model['family'])


def empty_state(n, nx, norm, device):
    state = torch.full((n, nx + 1), norm.density_to_z(0.), device=device)
    state[:, -1] = 0.
    return state


def bounded(pred, norm):
    return torch.cat((pred[:, :-1].clamp(norm.density_to_z(0.), norm.density_to_z(143.)),
                      pred[:, -1:].clamp(0., norm.outflow_clip_max / norm.flow_scale)), dim=-1)


def controls(branch, step, k_total):
    return torch.cat((branch, step.reshape(-1, 1).to(branch.dtype) / k_total), dim=1)


@torch.no_grad()
def free_rollout(model, forcing, norm, nx):
    n, horizon, _ = forcing.shape
    state = empty_state(n, nx, norm, forcing.device)
    outputs = []
    for k in range(horizon):
        state = bounded(model(state, forcing[:, k]), norm)
        outputs.append(state)
    return torch.stack(outputs, dim=1)


class DynamicsCache:
    def __init__(self, ensemble, n):
        self.steps = np.zeros((ensemble.M, n), dtype=int)
        self.states = [ensemble.initial(n, m) for m in range(ensemble.M)]

    def reset_rows(self, rows):
        # State is initialized lazily at step zero, even after an out-of-order query.
        self.steps[:, rows] = 0


class DynamicsEnsemble:
    def __init__(self, members, norm, cfg, manifest, device):
        self.members, self.norm, self.config = members, norm, cfg
        self.manifest, self.device, self.M = manifest, torch.device(device), len(members)
        geo = cfg['data']['geometry']
        self.x_grid = np.asarray(geo['x_grid_m'], dtype=np.float32)
        self.Nx, self.K = len(self.x_grid), cfg['data']['K']
        self.L, self.dt, self.T = geo['highway_length_m'], geo['dt_ctrl_s'], geo['duration_s']
        self.hybrid = cfg['model']['family'] in ('ctm_residual', 'ctm_calibrated')
        if self.hybrid and self.device.type != 'cpu':
            raise ValueError('the finite-volume hybrid uses a CPU solver')

    @classmethod
    def load(cls, paths, manifest, device):
        models = []
        for p in paths:
            ckpt = torch.load(p, map_location=device, weights_only=False)
            cfg = ckpt['config']
            model = make_model(cfg)
            model.load_state_dict(ckpt['model_state_dict'])
            models.append(model.to(device).eval())
        return cls(models, PlantNormalisation.from_dict(ckpt['normalization']), cfg, manifest, device)

    def initial(self, n, m):
        if self.hybrid:
            return self.members[m].initial(n)
        return empty_state(n, self.Nx, self.norm, self.device)

    def new_branch_cache(self, n):
        return DynamicsCache(self, n)

    @torch.inference_mode()
    def _steps(self, history, k, rows, m, cache):
        pos = cache.steps[m]
        pos[rows[pos[rows] != k[rows]]] = 0
        restart = rows[pos[rows] == 0]
        state = cache.states[m]
        if len(restart):
            state[restart] = self.initial(len(restart), m)
        active = rows
        rho, q = np.empty((len(k), self.Nx), np.float32), np.empty(len(k), np.float32)
        while len(active):
            t = pos[active]
            forcing = history[active, :, t]
            if self.hybrid:
                rho[active], q[active] = self.members[m].step_cached(state, active, forcing, self.norm)
            else:
                u = controls(torch.as_tensor(forcing, device=self.device), torch.as_tensor(t, device=self.device), self.K)
                new = bounded(self.members[m](state[active], u), self.norm)
                state[active] = new
                pred = new.cpu().numpy()
                rho[active] = self.norm.z_to_density(pred[:, :-1])
                q[active] = self.norm.flow_scale * pred[:, -1]
            pos[active] += 1
            active = active[pos[active] <= k[active]]
        return rho[rows], q[rows]

    def predict_step_cached(self, branch_in, k, member, cache):
        k, member = np.asarray(k), np.asarray(member)
        if np.any((k < 0) | (k >= self.K)) or np.any((member < 0) | (member >= self.M)):
            raise ValueError('invalid model or step')
        rho, q = np.empty((len(k), self.Nx), np.float32), np.empty(len(k), np.float32)
        for m in np.unique(member):
            rows = np.flatnonzero(member == m)
            rho[rows], q[rows] = self._steps(branch_in, k, rows, m, cache)
        return rho, q

    def predict_all_members_step_cached(self, branch_in, k, cache):
        result = [self._steps(branch_in, k, np.arange(len(k)), m, cache) for m in range(self.M)]
        return tuple(np.stack(v) for v in zip(*result))

    def predict_step(self, branch_in, k, member):
        return self.predict_step_cached(branch_in, k, member, self.new_branch_cache(len(k)))

    def predict_all_members_step(self, branch_in, k):
        return self.predict_all_members_step_cached(branch_in, k, self.new_branch_cache(len(k)))

    @torch.inference_mode()
    def predict_full(self, branch_in, members=None):
        indices = range(self.M) if members is None else members
        if self.hybrid:
            result = [self.members[m].replay(branch_in, self.norm) for m in indices]
            return tuple(np.stack(v) for v in zip(*result))
        branch = torch.as_tensor(branch_in, dtype=torch.float32, device=self.device).transpose(1, 2)
        t = (torch.arange(self.K, device=self.device) / self.K).expand(len(branch), -1)
        forcing = torch.cat((branch, t.unsqueeze(-1)), dim=-1)
        result = torch.stack([free_rollout(self.members[m], forcing, self.norm, self.Nx) for m in indices]).cpu().numpy()
        return self.norm.z_to_density(result[..., :-1]).transpose(0, 1, 3, 2), result[..., -1] * self.norm.flow_scale
