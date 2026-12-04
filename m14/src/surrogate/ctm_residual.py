"""Calibrated conservative CTM with a learned bounded merge discharge correction."""
import numpy as np
import torch
from numba import njit
from torch import nn

from surrogate.ctm import CTMPlant


@njit(cache=True)
def _advance(states, rows, main, ramp, coeff, physics, layout, obs):
    """Integrate finite-volume fluxes with a FIFO ramp delay and closed mass balance."""
    vf, wave, jam, capacity, throat, priority, ramp_cap, dx, dh, lanes, main_scale = physics
    cells, merge, bottleneck, delay, substeps = layout
    rho = np.zeros((len(rows), obs.shape[1]), np.float32)
    out = np.zeros(len(rows), np.float32)
    for i, row in enumerate(rows):
        state = states[row]
        send = np.empty(cells)
        receive = np.empty(cells)
        flux = np.empty(cells + 1)
        rho_sum = np.zeros(cells)
        exit_rate_sum = 0.
        for _ in range(substeps):
            state[cells] += main[i] * dh
            if delay:
                state[cells+1] += state[cells+2]
                for j in range(delay-1):
                    state[cells+2+j] = state[cells+3+j]
                state[cells+1+delay] = ramp[i] * dh
            else:
                state[cells+1] += ramp[i] * dh
            for j in range(cells):
                density = state[j] / dx
                rho_sum[j] += 0.5 * density
                send[j] = min(vf * density, capacity)
                receive[j] = min(wave * max(jam-density, 0.), capacity)
            approach = max(state[merge-1:max(merge,bottleneck)]) / dx
            z = coeff[1] + coeff[2]*(approach/(30.*lanes)-1.) + coeff[3]*main[i]/main_scale + coeff[4]*ramp[i]/ramp_cap
            effective = throat*(1.-coeff[0]/(1.+np.exp(-min(50.,max(-50.,z)))))
            flux[0] = min(state[cells]/dh, receive[0])
            for j in range(1, cells):
                flux[j] = min(send[j-1], receive[j])
            flux[cells] = send[-1]
            flux[bottleneck] = min(flux[bottleneck], effective)
            supply = min(receive[merge], effective) if bottleneck == merge else receive[merge]
            ramp_merge = min(state[cells+1]/dh, ramp_cap, max(priority*supply, supply-send[merge-1]))
            flux[merge] = min(send[merge-1], supply-ramp_merge)
            for j in range(cells):
                state[j] += dh*(flux[j]-flux[j+1]+(ramp_merge if j == merge else 0.))
                if state[j] < -1e-8 or state[j] > jam*dx + 1e-8:
                    raise ValueError("CTM physical bounds violated")
                state[j] = max(state[j], 0.)
                rho_sum[j] += 0.5*state[j]/dx
            state[cells] = max(0., state[cells] - flux[0]*dh)
            state[cells+1] = max(0., state[cells+1] - ramp_merge*dh)
            exit_rate_sum += flux[cells]
        for j in range(obs.shape[1]):
            value = 0.
            for c in range(cells):
                value += rho_sum[c]*obs[c,j]
            rho[i,j] = value/(substeps*lanes)
        out[i] = exit_rate_sum/substeps
    return rho, out


@njit(cache=True)
def _rollout(main, ramp, coeff, physics, layout, obs):
    n, horizon = main.shape
    states = np.zeros((n, layout[0]+2+layout[3]))
    rho = np.empty((n, obs.shape[1], horizon), np.float32)
    flow = np.empty((n, horizon), np.float32)
    rows = np.arange(n)
    for k in range(horizon):
        r, q = _advance(states, rows, main[:,k], ramp[:,k], coeff, physics, layout, obs)
        rho[:,:,k] = r
        flow[:,k] = q
    return rho, flow


class HybridCTM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        model = cfg['model']
        plant = CTMPlant(model['scenario'], model['params'])
        geometry = cfg['data']['geometry']
        if not (np.array_equal(plant.x_grid, geometry['x_grid_m']) and
                np.isclose(plant.L, geometry['highway_length_m']) and
                np.isclose(plant.dt, geometry['dt_ctrl_s']) and np.isclose(plant.T, geometry['duration_s']) and
                np.isclose(plant.scenario['network']['ramp_position_m'], geometry['ramp_position_m'])):
            raise ValueError('calibrated CTM geometry does not match the trajectory store')
        if plant.params.capacity_drop_fraction != 0:
            raise ValueError('hybrid calibration assumes a plain base CTM')
        p = plant.params
        self.physics = np.array([p.free_flow_speed_kmph, p.backward_wave_speed_kmph, p.jam_density_veh_km * plant.lanes,
                                 p.capacity_vph, p.merge_capacity_vph, p.ramp_priority, plant.ramp_capacity_vph,
                                 plant.dx_km, plant.substep_s/3600., plant.lanes,
                                 cfg["data"].get("normalisers", {}).get("mainline_demand", 2500.)])
        self.layout = np.array([plant.n_cells, plant.merge_cell, plant.bottleneck_cell, plant.delay_steps, plant.substeps])
        self.obs = np.ascontiguousarray(plant._observation)
        self.register_buffer('coeff', torch.zeros(5, dtype=torch.float64))

    def initial(self, n):
        cells, _, _, delay, _ = self.layout
        return np.zeros((n, cells+2+delay))

    def step_cached(self, state, rows, forcing, norm):
        return _advance(state, rows, forcing[:,0].astype(float)*norm.demand_scale,
                        forcing[:,1].astype(float)*norm.inflow_scale, self.coeff.numpy(), self.physics, self.layout, self.obs)

    def replay(self, branch, norm):
        return _rollout(np.ascontiguousarray(branch[:,0],dtype=float)*norm.demand_scale,
                        np.ascontiguousarray(branch[:,1],dtype=float)*norm.inflow_scale,
                        self.coeff.numpy(), self.physics, self.layout, self.obs)


def fit_candidates(model, u, y, vu, vy, norm, cfg, seed, finetune):
    """Search on bootstrap training trajectories. Validate each generation's training winner."""
    from surrogate.train_dynamics import relative_errors
    opts = cfg['model']['fit']
    band = cfg['data']['band']
    rng = np.random.default_rng(seed)
    bounds = np.array(opts['bounds'], dtype=float)
    low, high = bounds.T
    physical = cfg['model']['family'] == 'ctm_calibrated'
    names = opts.get('parameter_names', [])
    baseline = (np.array([cfg['model']['params'][k] for k in names]) if physical else np.zeros(5))
    incumbent = baseline.copy() if physical else model.coeff.numpy().copy()

    def apply(candidate):
        if physical:
            cfg['model']['params'].update({k: float(v) for k, v in zip(names, candidate)})
            fresh = HybridCTM(cfg)
            model.physics, model.layout = fresh.physics, fresh.layout
        else:
            model.coeff.copy_(torch.from_numpy(candidate))

    centre = incumbent.copy() if finetune else bounds.mean(axis=1)
    scale = (high-low) * (.16 if finetune else .3)
    generations = opts['finetune_generations'] if finetune else opts['generations']
    grid = np.array(cfg['data']['geometry']['x_grid_m'])
    for generation in range(1, generations+1):
        ids = rng.choice(len(y), min(opts['batch_trajectories'],len(y)), replace=False)
        branch = u[ids,:,:2].numpy().transpose(0,2,1)
        targets = y[ids].numpy()
        weights = 1. + band['weight']*((targets[:,:,:-1]>norm.density_to_z(band['rho_min'])) & (grid<=band['x_max_m']))
        candidates = np.clip(rng.normal(centre,scale,(opts['population'],len(low))),low,high)
        candidates[0] = incumbent
        candidates[1] = baseline
        losses = []
        for coeff in candidates:
            apply(coeff)
            r,q = model.replay(branch,norm)
            err = norm.density_to_z(r.transpose(0,2,1))-targets[:,:,:-1]
            losses.append((weights*err**2).sum()/weights.sum() +
                          cfg['data']['outflow_weight']*np.mean((q/norm.flow_scale-targets[:,:,-1])**2))
        order = np.argsort(losses)
        elite = candidates[order[:max(2,len(candidates)//4)]]
        centre = elite.mean(axis=0)
        scale = np.maximum(elite.std(axis=0), (high-low)*.04)
        incumbent = candidates[order[0]].copy()
        apply(incumbent)
        r,q = model.replay(vu[:,:,:2].numpy().transpose(0,2,1),norm)
        pred = np.concatenate((norm.density_to_z(r.transpose(0,2,1)),q[:,:,None]/norm.flow_scale),axis=-1)
        yield generation, float(losses[order[0]]), relative_errors(torch.from_numpy(pred),vy,norm)
