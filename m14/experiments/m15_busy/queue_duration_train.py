"""Fine-tune pretrained M15 density operators, with matched batches and checkpoint selection."""

import argparse
import json

import numpy as np
import torch
from merge_density_study import ENSEMBLE, sources
from queue_duration_model import duration_stats, sustained, write_model
from queue_duration_rollouts import OUT, SPLITS
from torch.nn import functional as F

from surrogate.deeponet import DeepONetEnsemble

STEPS = (64, 160, 320)
OLD = ["train", "round3", "extra_train"]


def read_rows(parts, base, *, physical=False):
    entries = []
    keys = []
    policies = []
    names = []
    for part in parts:
        if part.startswith("fresh_"):
            split = part.removeprefix("fresh_")
            files = sorted((OUT / split).glob("*.npz"))
            if len(files) != SPLITS[split][1]:
                raise ValueError(f"Incomplete SUMO split {part}: {len(files)}")
        else:
            files = sources(part)
        for f in files:
            with np.load(f) as z:
                m = json.loads(str(z["meta"]))
                p = m["profile"]
                keys.append(
                    (tuple(p["mainline_vph_blocks"]), tuple(p["ramp_vph_blocks"]))
                )
                policies.append(m["controller"]["type"] == "policy")
                boundaries = np.stack([z["mainline_demand"], z["ramp_inflow_vph"]])
                entries.append((boundaries, z["density"], z["outflow_vph"]))
                names.append(f.stem)
    x, y, q = map(np.stack, zip(*entries))
    if not physical:
        x = base.norm.branch_input(x[:, 0], x[:, 1])
    return x, y, q, np.asarray(policies), keys, names


def readout_grid(base, member):
    # Keep the original nonlinear trunk, allowing updates in the top 16 coordinate-feature directions.
    m = base.members[member]
    xt = torch.stack(
        torch.meshgrid(base.t_norm, base.x_norm[:-1], indexing="ij"), -1
    ).flip(-1)
    with torch.no_grad():
        h = m.trunk.net[:-1](xt)
        flat = h.flatten(0, 1)
        _, vectors = torch.linalg.eigh(flat.T @ flat)
        basis = vectors[:, -16:].contiguous()
        features = h @ basis
        tau = base.tables[member][:, :-1, : m.p].contiguous()
    return basis, features, tau


def loss_for(field, y, yt, mu, sigma):
    rho = field * sigma + mu
    difference = field - (y - mu) / sigma
    w = 1.0 + 2.0 * (y > 25)
    spatial = (w * difference.square()).mean() / w.mean()
    logits = (rho.max(1).values - 30) / 1.8
    # Min in each complete five-minute window, then max over the windows containing this interval.
    weakest = -F.max_pool1d(-logits[:, None], 10, stride=1)
    run_logits = F.max_pool1d(F.pad(weakest, (9, 9), value=-1e4), 10, stride=1).squeeze(
        1
    )
    presence = F.binary_cross_entropy_with_logits(run_logits, yt)
    duration = (run_logits.sigmoid() - yt).sum(1) / 10
    return (
        spatial
        + 0.65 * presence
        + 0.20 * F.smooth_l1_loss(duration, torch.zeros_like(duration))
    )


def fit(arm, member):
    base = DeepONetEnsemble.load(ENSEMBLE, device="cpu")
    parts = OLD + (["fresh_train"] if arm == "augmented" else [])
    x, y, _, policy, _, _ = read_rows(parts, base)
    masks = sustained(y.max(1))
    positive = masks.any(1)
    # Give the less common controller group some coverage without duplicating its few examples excessively.
    probability = np.zeros(len(x))
    for hit in (False, True):
        counts = np.array(
            [((positive == hit) & (policy == v)).sum() for v in (False, True)]
        )
        for v, n in zip((False, True), counts):
            if n:
                probability[(positive == hit) & (policy == v)] = (
                    0.5 * np.sqrt(n) / np.sqrt(counts).sum() / n
                )
    x, y, yt = map(torch.from_numpy, (x, y, masks.astype(np.float32)))
    norm = base.norm
    m = base.members[member]
    basis, h, tau = readout_grid(base, member)
    original_weight = m.trunk.net[-1].weight[: m.p].detach().clone()
    delta = torch.nn.Parameter(torch.zeros(m.p, h.shape[-1]))
    opt = torch.optim.AdamW(
        [
            {"params": m.branch.parameters(), "lr": 0.00012},
            {"params": [delta, m.bias_rho], "lr": 0.0003},
        ],
        weight_decay=0.00001,
    )
    rng = np.random.default_rng(12020 + member)
    folder = OUT / arm
    folder.mkdir(exist_ok=True)
    for step in range(1, STEPS[-1] + 1):
        ids = rng.choice(len(x), 24, p=probability)
        b = m.branch(x[ids])
        field = (
            torch.einsum("btp,txp->bxt", b, tau)
            + torch.einsum("btr,txr->bxt", b @ delta, h)
        ) * m.scale + m.bias_rho
        loss = loss_for(field, y[ids], yt[ids], norm.density_mean, norm.density_std)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*m.branch.parameters(), m.bias_rho, delta], 3)
        opt.step()
        if step in STEPS:
            state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            final_name = f"trunk.net.{len(m.trunk.net) - 1}.weight"
            state[final_name][: m.p] = original_weight + delta.detach() @ basis.T
            tmp = folder / f"m{member}_s{step}.tmp"
            torch.save(state, tmp)
            tmp.replace(tmp.with_suffix(".pt"))
            print(arm, member, step, float(loss.detach()), flush=True)


def rho_est(ensemble, x):
    blocks = []
    for start in range(0, len(x), 12):
        rho, _ = ensemble.predict_full(x[start : start + 12])
        blocks.append(np.maximum(0, rho.mean(0)))
    return np.concatenate(blocks)


def select():
    base = DeepONetEnsemble.load(ENSEMBLE, device="cpu")
    x, y, _, policy, _, _ = read_rows(["val", "extra_val", "fresh_dev"], base)
    cohort = np.zeros(len(x), int)
    cohort[-128:] = 1 + policy[-128:].astype(int)
    dev = {}

    def score(rho):
        ms = [duration_stats(rho[cohort == i], y[cohort == i]) for i in range(3)]
        balanced = np.mean(
            [
                np.mean([v[k] for k in ("jam_mae", "clear_mae") if v[k] is not None])
                for v in ms
            ]
        )
        return {
            "balanced_minutes": float(balanced),
            "pooled": duration_stats(rho, y),
            "cohorts": ms,
        }

    original_rho = rho_est(base, x)
    origin = score(original_rho)

    def qualifies(rec):
        v, b = rec["pooled"], origin["pooled"]
        return bool(
            v["false_positive_rate"] <= b["false_positive_rate"] + 0.05
            and v["field_l2_pct"] <= 1.10 * b["field_l2_pct"]
        )

    base_states = [
        {k: v.clone() for k, v in m.state_dict().items()} for m in base.members
    ]
    for arm in ("control", "augmented"):
        dev[arm] = {}
        best = origin["balanced_minutes"]
        winner = 0
        states = base_states
        fields = {}
        for step in STEPS:
            candidates = [
                torch.load(OUT / arm / f"m{i}_s{step}.pt", weights_only=True)
                for i in range(5)
            ]
            for m, v in zip(base.members, candidates, strict=True):
                m.load_state_dict(v)
            candidate = DeepONetEnsemble(
                base.members,
                base.norm,
                base.config,
                base.x_grid,
                base.L,
                base.T,
                base.dt,
            )
            fields[step] = rho_est(candidate, x)
            rec = score(fields[step])
            eligible = qualifies(rec)
            rec["eligible"] = bool(eligible)
            dev[arm][step] = rec
            if eligible and rec["balanced_minutes"] < best:
                best, winner, states = rec["balanced_minutes"], step, candidates
        write_model(OUT / arm / "selected.pt", states)
        trained_step = min(
            STEPS,
            key=lambda j: (
                not dev[arm][j]["eligible"],
                dev[arm][j]["balanced_minutes"],
            ),
        )
        filename = "selected.pt"
        if winner == 0:
            filename = "trained_trial.pt"
            trial = [
                torch.load(OUT / arm / f"m{i}_s{trained_step}.pt", weights_only=True)
                for i in range(base.M)
            ]
            write_model(OUT / arm / filename, trial)
        mix = {}
        for alpha in (0.0, 0.25, 0.50, 0.75, 1.0):
            row = score(alpha * fields[trained_step] + (1 - alpha) * original_rho)
            row["eligible"] = qualifies(row)
            mix[alpha] = row
        alpha = min(
            (a for a in mix if mix[a]["eligible"]),
            key=lambda a: mix[a]["balanced_minutes"],
        )
        write_model(
            OUT / arm / "calibrated.pt", trial if winner == 0 else states, alpha
        )
        dev[arm]["trained_fraction"] = alpha
        dev[arm]["validation_blends"] = mix
        dev[arm]["selected_step"] = winner
        dev[arm]["trained_step"] = trained_step
        dev[arm]["evaluated_weights"] = filename
    dev["original"] = origin
    (OUT / "development.json").write_text(json.dumps(dev, indent=2) + "\n")
    print(
        "Selected",
        dev["control"]["selected_step"],
        dev["augmented"]["selected_step"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["control", "augmented", "select"])
    parser.add_argument("--member", type=int, choices=range(5))
    args = parser.parse_args()
    torch.set_num_threads(1 if args.arm != "select" else 2)
    if args.arm == "select":
        select()
    else:
        if args.member is None:
            parser.error("fit requires --member")
        fit(args.arm, args.member)
