"""Diagnostic Surrogate-MPC variants with batched candidate evaluation.

Same plant (ensemble-mean DeepONet), same TTS objective, offset correction and terminal term as
rl.surrogate_mpc.SurrogateMPC; only the inner solver differs:
  solver="adam": Adam on sigmoid logits, bounded |z| <= zmax, optional multi-start
                 (warm-shifted, zeros, constants), best predicted cost wins.
  solver="cem":  derivative-free cross-entropy method on u in [0,1] (warm start = shifted previous best).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

from rl.surrogate_mpc import SurrogateMPC, _softmin


def _logit(u: float) -> float:
    u = min(max(float(u), 1e-4), 1.0 - 1e-4)
    return math.log(u / (1.0 - u))


class DiagMPC(SurrogateMPC):
    def __init__(self, ensemble, weights, solver="adam", zmax=4.0, starts=(0.3, 0.7), multistart=True,
                 pop=64, elites=8, cem_iters=6, sigma0=0.3, n_seg=0, du_weight=0.0, robust="mean", **kw):
        self.solver = str(solver); self.zmax = float(zmax); self.starts = tuple(starts or ())
        self.multistart = bool(multistart); self.pop = int(pop); self.elites = int(elites)
        self.cem_iters = int(cem_iters); self.sigma0 = float(sigma0); self.n_seg = int(n_seg)
        self.du_weight = float(du_weight); self.robust = str(robust)
        super().__init__(ensemble, weights, **kw)
        assert self.w.form == "tts"
        self.spec.update(solver=self.solver, zmax=self.zmax, starts=list(self.starts), multistart=self.multistart,
                         pop=self.pop, elites=self.elites, cem_iters=self.cem_iters, n_seg=self.n_seg, du_weight=self.du_weight, robust=self.robust)
        self.label = f"DiagMPC[{self.solver}] H={self.H} it={self.iters} zmax={self.zmax} ms={self.multistart} seg={self.n_seg} du={self.du_weight} rob={self.robust}"
        self.trace = []

    def reset(self, env=None) -> None:
        super().reset(env)
        self.u_prev = None
        self.u_last = None
        self.trace = []

    # ---- shared pieces -------------------------------------------------------
    def _prepare(self, k: int) -> dict:
        H = min(self.H, self.K - k)
        d_t = torch.from_numpy(self.d / self.norm.demand_scale)
        hist_prefix = torch.from_numpy(self.q_r_hist[:k] / self.norm.inflow_scale)
        r_future = torch.from_numpy(self.r[k:k + H].astype(np.float32))
        d_future = torch.from_numpy(self.d[k:k + H].astype(np.float32))
        offset = torch.from_numpy(self.rho_offset) * (self.offset_decay ** torch.arange(H, dtype=torch.float32)).unsqueeze(1)
        prefix_states = []
        for model in self.models:
            with torch.no_grad():
                if k > 0:
                    x_prefix = torch.stack([d_t[:k], hist_prefix]).T.unsqueeze(0)
                    _, h0 = model.branch.gru(x_prefix)
                else:
                    h0 = None
            prefix_states.append(h0)
        return dict(H=H, k=k, d_t=d_t, r_future=r_future, d_future=d_future, offset=offset, prefix_states=prefix_states)

    def _cost(self, u: torch.Tensor, P: dict, members=None, return_fields=False):
        """Objective used by the solvers: plant cost (ensemble mean, or robust over members) + du penalty."""
        if self.robust == "mean" or members is not None:
            cost, rho0 = self._plant_cost(u, P, members=members, return_fields=return_fields)[:2] if not return_fields else (None, None)
            if return_fields:
                return self._plant_cost(u, P, members=members, return_fields=True)
        else:
            per = [self._plant_cost(u, P, members=[m])[0] for m in range(len(self.models))]
            stack = torch.stack(per)                                   # (M, B)
            cost = stack.max(0).values if self.robust == "max" else stack.mean(0) + stack.std(0)
            rho0 = self._plant_cost(u, P)[1]
        if self.du_weight > 0.0:
            u_last = torch.full((u.shape[0], 1), float(self.u_last if self.u_last is not None else u[0, 0].item()))
            du = torch.diff(torch.cat([u_last, u], 1), dim=1)
            cost = cost + self.du_weight * (du ** 2).sum(1)
        return cost, rho0

    def _plant_cost(self, u: torch.Tensor, P: dict, members=None, return_fields=False):
        """u: (B, H) in [0, 1] -> cost (B,), uncorrected h=0 density (B, Nx) [, fields]."""
        B, H = u.shape; k = P["k"]
        dt_h = self.dt / 3600.0
        Q = torch.full((B,), float(self.Q))
        q_r, Qs = [], []
        for h in range(H):
            a = P["r_future"][h] * dt_h
            cap = u[:, h] * self.D * dt_h
            rel = _softmin(Q + a, cap, self.tau * dt_h * 10.0)
            Q = Q + a - rel
            q_r.append(rel / dt_h); Qs.append(Q)
        q_r = torch.stack(q_r, 1); Qs = torch.stack(Qs, 1)                                   # (B, H)
        x_future = torch.stack([P["d_t"][k:k + H].unsqueeze(0).expand(B, -1), q_r / self.norm.inflow_scale], -1)
        idx = list(range(len(self.models))) if members is None else list(members)
        rho_sum = 0.0; q_sum = 0.0
        for j in idx:
            model, table, h0 = self.models[j], self.tables[j], P["prefix_states"][j]
            h0b = None if h0 is None else h0.expand(-1, B, -1).contiguous()
            out, _ = model.branch.gru(x_future, h0b)
            steps = torch.arange(k, k + H, device=out.device)
            b = model.branch.readout(out, steps)                                                        # (B, H, p)
            tau = table[k:k + H]                                                             # (H, Nq, 2p)
            Nq = tau.shape[1]
            bb = b.reshape(B * H, 1, -1).expand(-1, Nq, -1)
            tt = tau.unsqueeze(0).expand(B, -1, -1, -1).reshape(B * H, Nq, -1)
            rho_z, q_hat = model.combine(bb, tt)
            rho_z = rho_z.reshape(B, H, Nq); q_hat = q_hat.reshape(B, H, Nq)
            rho_sum = rho_sum + rho_z[..., : self.Nx]; q_sum = q_sum + q_hat[..., self.Nx]
        M = len(idx)
        rho_raw = self.norm.z_to_density(rho_sum / M)
        rho = torch.clamp(rho_raw + P["offset"].unsqueeze(0), min=0.0)
        q_out = torch.clamp(q_sum / M * self.norm.flow_scale, min=0.0)                      # (B, H)
        on_road = rho.sum(-1) * self.dx_km
        offered = torch.cumsum((P["d_future"] + P["r_future"]) * dt_h, 0).unsqueeze(0) + self.cum_offered
        served = torch.cumsum(q_out * dt_h, 1) + self.cum_served
        backlog = torch.clamp(offered - served - on_road - Qs, min=0.0)
        cost = ((on_road + Qs + backlog) * dt_h).sum(1) / self.w.tts_scale
        cost = cost + self.terminal_weight * (Qs[:, -1] + backlog[:, -1]) * dt_h / self.w.tts_scale
        rho0 = torch.clamp(rho_raw[:, 0], min=0.0)
        if return_fields:
            return cost, rho0, dict(q_r=q_r, Qs=Qs, q_out=q_out, on_road=on_road, backlog=backlog, rho=rho)
        return cost, rho0

    # ---- solvers ---------------------------------------------------------------
    def _solve(self, k: int) -> float:
        t0 = time.time()
        P = self._prepare(k)
        if self.solver == "adam":
            u0, best_u, rho0, extra = self._solve_adam(P)
        elif self.solver == "cem":
            u0, best_u, rho0, extra = self._solve_cem(P)
        else:
            raise ValueError(self.solver)
        self.u_prev = best_u.detach().clone()
        self.u_last = float(u0)
        self.last_pred_rho = rho0.detach().numpy().astype(np.float32)
        self.trace.append(dict(k=int(k), u0=float(u0), solve_s=time.time() - t0, **extra))
        return float(np.clip(u0, 0.0, 1.0))

    def _solve_adam(self, P: dict):
        H = P["H"]
        warm = torch.cat([self.z[1:], self.z[-1:]])[:H].clone()
        rows = [warm]
        if self.multistart:
            rows.append(torch.zeros(H))
            rows += [torch.full((H,), _logit(s)) for s in self.starts]
        z = torch.stack(rows).clamp(-self.zmax, self.zmax).detach().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=self.lr)
        for _ in range(self.iters):
            opt.zero_grad()
            cost, _ = self._cost(torch.sigmoid(z), P)
            cost.sum().backward()
            opt.step()
            with torch.no_grad():
                z.clamp_(-self.zmax, self.zmax)
        with torch.no_grad():
            cost, rho0 = self._cost(torch.sigmoid(z), P)
            i = int(torch.argmin(cost))
            zb = z[i].detach().clone()
            self.z = torch.cat([zb, self.z[H:]]) if H < self.H else zb
            u = torch.sigmoid(zb)
            extra = dict(best_start=i, costs=[float(c) for c in cost], mean_u=float(u.mean()), zmax_abs=float(zb.abs().max()))
            return float(u[0]), u, rho0[i], extra

    def _seg_index(self, H: int) -> torch.Tensor:
        S = min(self.n_seg, H) if self.n_seg > 0 else H
        return torch.arange(H) * S // H                    # step -> segment

    def _solve_cem(self, P: dict):
        H = P["H"]
        if self.u_prev is not None:
            warm = torch.cat([self.u_prev[1:], self.u_prev[-1:]])[:H]
            if warm.shape[0] < H:
                warm = torch.cat([warm, warm[-1:].expand(H - warm.shape[0])])
        else:
            warm = torch.full((H,), 0.5)
        idx = self._seg_index(H); S = int(idx.max()) + 1
        # decision variables: one value per segment (S = H when n_seg == 0)
        warm_seg = torch.stack([warm[idx == s].mean() for s in range(S)])
        mean = warm_seg.clone(); std = torch.full((S,), self.sigma0)
        best_u, best_c, rho_best = None, float("inf"), None
        g = torch.Generator().manual_seed(1234 + int(P["k"]))
        with torch.no_grad():
            for it in range(self.cem_iters):
                pop = (mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(self.pop, S, generator=g)).clamp(0.0, 1.0)
                if it == 0:
                    fixed = torch.stack([warm_seg] + [torch.full((S,), c) for c in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)])
                    pop = torch.cat([fixed, pop[: self.pop - fixed.shape[0]]])
                cost, rho0 = self._cost(pop[:, idx], P)
                order = torch.argsort(cost)
                if float(cost[order[0]]) < best_c:
                    best_c = float(cost[order[0]]); best_u = pop[order[0], idx].clone(); rho_best = rho0[order[0]].clone()
                el = pop[order[: self.elites]]
                mean = el.mean(0); std = el.std(0).clamp(min=0.02)
        extra = dict(best_cost=best_c, mean_u=float(best_u.mean()))
        return float(best_u[0]), best_u, rho_best, extra


def make_diag_mpc(ens_dir: str, env, env_cfg: dict, **kw) -> DiagMPC:
    from surrogate.deeponet import DeepONetEnsemble
    from rl.reward import RewardWeights

    ens = DeepONetEnsemble.load(Path(ens_dir))
    weights = env.reward_weights if env is not None else RewardWeights.from_config(env_cfg.get("reward", {}))
    discharge = float(env.ramp_discharge_vph) if env is not None else float(env_cfg.get("ramp_discharge_vph", 1200.0))
    return DiagMPC(ens, weights, discharge_vph=discharge, **kw)
