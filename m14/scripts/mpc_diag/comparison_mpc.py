"""MPC solver comparison using the existing diagnostic surrogate objective."""
from __future__ import annotations

import time
import numpy as np
import torch
from scipy.optimize import minimize

from diag_mpc import DiagMPC
from rl.surrogate_mpc import SurrogateMPC


class BudgetExpired(Exception):
    pass


class ComparisonMPC(DiagMPC):
    def __init__(self, *args, budget_s=1.0, solver_seed=20261008,
                 max_iterations=300, **kwargs):
        self.budget_s = float(budget_s)
        self.solver_seed = int(solver_seed)
        self.max_iterations = int(max_iterations)
        super().__init__(*args, **kwargs)
        for model in self.models:
            model.eval().requires_grad_(False)
        self.tables = [table.detach() for table in self.tables]
        self.spec.update(budget_s=self.budget_s, solver_seed=self.solver_seed,
                         max_iterations=self.max_iterations, parameterization="bounded_actions")
        if self.solver == "original":
            self.spec.update(budget_s=None, parameterization="historical_sigmoid_logits")

    def snapshot(self, k):
        return dict(k=int(k), Q=self.Q, cum_offered=self.cum_offered,
                    cum_served=self.cum_served, q_r_hist=self.q_r_hist.tolist(),
                    rho_offset=self.rho_offset.tolist(),
                    previous_plan=None if self.u_prev is None else self.u_prev.tolist())

    def restore(self, state):
        self.k = state["k"]
        for key in ("Q", "cum_offered", "cum_served"):
            setattr(self, key, float(state[key]))
        self.q_r_hist = np.asarray(state["q_r_hist"], dtype=np.float32)
        self.rho_offset = np.asarray(state["rho_offset"], dtype=np.float32)
        old = state["previous_plan"]
        self.u_prev = None if old is None else torch.tensor(old, dtype=torch.float32)

    def _starts(self, P):
        H = P["H"]
        idx = self._seg_index(H)
        S = int(idx.max()) + 1
        if self.u_prev is None:
            warm = torch.full((H,), 0.5)
        else:
            warm = torch.cat([self.u_prev[1:], self.u_prev[-1:]])[:H]
            if len(warm) < H:
                warm = torch.cat([warm, warm[-1:].expand(H - len(warm))])
        warm = torch.stack([warm[idx == j].mean() for j in range(S)])
        starts = torch.stack([warm] + [torch.full((S,), v) for v in (0.5, 0.3, 0.7)])
        return idx, starts

    def _solve(self, k):
        began = time.perf_counter()
        state = self.snapshot(k)
        if self.solver == "original":
            # Preserve historical Adam/logit behavior, including its correction timing.
            action = SurrogateMPC._solve(self, k)
            plan = torch.sigmoid(self.z[:min(self.H, self.K-k)]).detach()
            self.u_prev = plan
            self.trace.append(dict(k=k, u0=action, solve_s=time.perf_counter()-began,
                                   termination="fixed_30_adam_steps", state=state,
                                   plan=plan.tolist()))
            return action

        deadline = began + self.budget_s
        P = self._prepare(k)
        idx, starts = self._starts(P)
        best = {"cost": float("inf"), "x": None}
        curve, statuses = [], []
        calls = candidates = iterations = 0

        def evaluate(x, gradient=False):
            nonlocal calls, candidates
            if gradient:
                values, _ = self._cost(x[:, idx], P)
            else:
                with torch.no_grad():
                    values, _ = self._cost(x[:, idx], P)
            if not torch.isfinite(values).all():
                raise FloatingPointError("Non-finite surrogate objective")
            calls += 1
            candidates += len(x)
            j = int(values.detach().argmin())
            val = float(values[j].detach())
            if val < best["cost"]:
                best.update(cost=val, x=x[j].detach().clone())
                curve.append(dict(elapsed_s=time.perf_counter()-began, cost=val,
                                  objective_calls=calls, candidates=candidates))
            return values

        # Identical feasible starting candidates for every new solver. These
        # always run; any budget overrun is recorded, never hidden.
        evaluate(starts)
        initial_cost = best["cost"]
        if self.solver == "projected_adam":
            x = starts.clone().requires_grad_(True)
            opt = torch.optim.Adam([x], lr=self.lr)
            for _ in range(self.max_iterations):
                if time.perf_counter() >= deadline:
                    break
                values = evaluate(x, gradient=True)
                gradient, = torch.autograd.grad(values.sum(), x)
                if not torch.isfinite(gradient).all():
                    raise FloatingPointError("Non-finite Adam gradient")
                opt.zero_grad(set_to_none=True)
                x.grad = gradient
                opt.step()
                with torch.no_grad():
                    x.clamp_(0, 1)
                iterations += 1
            # Retain only evaluated iterates; no unevaluated final step is applied.
            statuses.append("time_budget" if time.perf_counter() >= deadline else "iteration_limit")
        elif self.solver == "lbfgsb":
            # Equal remaining-time shares across the same four starts. Each
            # evaluation is atomic, so a slow call can overrun its time share.
            for i, initial in enumerate(starts):
                now = time.perf_counter()
                if now >= deadline:
                    statuses.append("time_budget")
                    break
                stop = now + (deadline-now)/(len(starts)-i)

                def fun(a):
                    if time.perf_counter() >= stop:
                        raise BudgetExpired()
                    x = torch.tensor(a, dtype=torch.float32).unsqueeze(0).requires_grad_(True)
                    values = evaluate(x, gradient=True)
                    gradient, = torch.autograd.grad(values.sum(), x)
                    if not torch.isfinite(gradient).all():
                        raise FloatingPointError("Non-finite L-BFGS-B gradient")
                    return float(values[0].detach()), gradient[0].detach().numpy().astype(np.float64)

                try:
                    result = minimize(fun, initial.numpy().astype(np.float64), method="L-BFGS-B",
                                      jac=True, bounds=[(0., 1.)]*len(initial),
                                      options=dict(maxiter=self.max_iterations, ftol=1e-7,
                                                   gtol=1e-4, maxls=20))
                    iterations += result.nit
                    statuses.append(str(result.message))
                except BudgetExpired:
                    statuses.append("time_share_exhausted")
        elif self.solver == "cem":
            generator = torch.Generator().manual_seed(self.solver_seed+k)
            mean = best["x"].clone()
            std = torch.full_like(mean, self.sigma0)
            for _ in range(self.max_iterations):
                if time.perf_counter() >= deadline:
                    break
                pop = (mean + std*torch.randn(self.pop, len(mean), generator=generator)).clamp(0, 1)
                pop[0] = best["x"]
                values = evaluate(pop)
                elite = pop[values.argsort()[:self.elites]]
                mean = elite.mean(0)
                std = elite.std(0).clamp(min=0.02)
                iterations += 1
            statuses.append("time_budget" if time.perf_counter() >= deadline else "iteration_limit")
        else:
            raise ValueError(self.solver)

        plan = best["x"][idx]
        with torch.no_grad():
            _, rho, fields = self._plant_cost(plan.unsqueeze(0), P, return_fields=True)
        self.u_prev = plan.clone()
        self.u_last = float(plan[0])
        self.last_pred_rho = rho[0].numpy().astype(np.float32)
        elapsed = time.perf_counter()-began
        self.trace.append(dict(k=k, u0=self.u_last, solve_s=elapsed, budget_s=self.budget_s,
                               budget_overrun_s=max(0., elapsed-self.budget_s),
                               deadline_miss=elapsed > self.dt, iterations=iterations,
                               termination=statuses, objective_calls=calls, candidates=candidates,
                               initial_cost=initial_cost, best_cost=best["cost"], curve=curve,
                               feasible=bool(((plan >= 0) & (plan <= 1)).all()),
                               predicted_first_outflow=float(fields["q_out"][0, 0]),
                               state=state, plan=plan.tolist()))
        return self.u_last
