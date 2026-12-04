"""Continuation budget, selection, parent preservation and resume checks."""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

import extend_ctm_ppo as extension
from utils.ledger import Ledger


def policy(path, steps, tag):
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as z:
        z.writestr("data", json.dumps({"num_timesteps": steps, "tag": tag}))


@pytest.mark.parametrize("child_wins", [False, True])
def test_budget_top_up_selection_and_idempotence(tmp_path, monkeypatch, child_wins):
    base = extension.base
    monkeypatch.setattr(base, "ROOT", tmp_path)
    parent = tmp_path / "parent"
    d = parent / "seed_0"
    policy(d / "policy.zip", 100, "parent")
    original = {"policy": str(d / "policy.zip"), "policy_sha256": base.sha(d / "policy.zip"),
                "selected_policy_training_model": str(parent / "calibration"),
                "selected_policy_training_variant": "ctm_plain", "training_sumo_episodes": 854,
                "ppo_steps_actual": 921600,
                "normalization": {"mean_density": 20., "std_density": 17.}}
    base.atomic_json(d / "complete.json", original)
    snapshot = {str(p): p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    out = tmp_path / "extended"
    out.mkdir()
    args = extension.parser().parse_args(["--steps", "100", "--top-up-steps", "50", "--top-k", "3"])
    cfg_calls = []
    train_calls = []
    eval_calls = []

    def config(args, model, run, seed, previous):
        cfg_calls.append((model, run, seed, previous))
        return {"initial": str(previous)}

    def train(args, cfg, run, out):
        if (run / "complete.json").exists():
            return
        train_calls.append(run.name)
        assert len(train_calls) <= 2, "budget gate failed"
        tag = run.name
        policy(run / "final_model.zip", args.steps, tag)
        for step in (24, 48, 72):
            policy(run / "checkpoints" / f"model_{step}_steps.zip", step, f"{tag}:{step}")
        (run / "eval").mkdir()
        np.savez(run / "eval/evaluations.npz", timesteps=[24, 48, 72], results=[[-3.], [-2.], [-1.]])
        base.atomic_json(run / "complete.json", {})
        with (out / "timing.jsonl").open("a") as f:
            for event in ("start", "complete"):
                f.write(json.dumps({"id": tag, "operation": f"ppo:seed_0/{tag}",
                                    "event": event, "wall_s": (2800 if len(train_calls) == 1 else 900) if event == "complete" else 0}) + "\n")

    def load(name, root):
        assert name == "val", "final profiles must not enter selection"
        return [0, 1]

    def evaluate(policies, profiles, env, output, **kw):
        eval_calls.append(policies)
        assert len(policies) == 4 and policies[0] == original["policy"]
        ledger = Ledger(kw["study"], tmp_path)
        stats = {}
        for j, p in enumerate(policies):
            score = -50 if j == 0 else (-10 if child_wins else -100) - j
            stats[p] = {"mean": score, "n_catastrophic": 0}
            for profile in profiles:
                ledger.log(4, "eval_val", "val", profile, 10000 + profile, p, score, False, 12.)
        return {"summary": {"policies": stats}}

    monkeypatch.setattr(base, "ppo_config", config)
    monkeypatch.setattr(base, "train_round", train)
    monkeypatch.setattr(base, "load_set", load)
    monkeypatch.setattr(base, "sumo_config", lambda *a: {})
    monkeypatch.setattr(base, "evaluate_on_profiles", evaluate)
    state = extension.train_seed(args, parent, out, 0)
    assert train_calls == ["ppo_extra", "ppo_extra_2"]
    assert cfg_calls[0][3] == Path(original["policy"])
    assert cfg_calls[1][3] == out / "seed_0/ppo_extra/final_model.zip"
    assert all(str(c[0]) == original["selected_policy_training_model"] for c in cfg_calls)
    assert state["additional_ppo_steps_actual"] == 150
    assert state["total_ppo_steps_actual"] == 921750
    assert state["training_sumo_episodes"] == 862
    assert state["selected_kind"] == ("extended" if child_wins else "parent")
    assert extension.train_seed(args, parent, out, 0) == state
    assert len(eval_calls) == 1 and len(train_calls) == 2
    assert snapshot == {str(p): p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    # Simulate an interruption before the final selection marker was written.
    (out / "seed_0/complete.json").unlink()
    monkeypatch.setattr(base, "evaluate_on_profiles", lambda *a, **kw: {"summary": {"policies": {
        p: {"mean": -i, "n_catastrophic": 0} for i, p in enumerate(eval_calls[0])}}})
    resumed = extension.train_seed(args, parent, out, 0)
    assert resumed["additional_ppo_steps_actual"] == 150 and len(train_calls) == 2


def test_selection_rejects_catastrophic_candidate_when_feasible_exists():
    best, _ = extension.choose([{"path": "old"}, {"path": "new"}],
        {"old": {"mean": -50., "n_catastrophic": 0}, "new": {"mean": -1., "n_catastrophic": 1}})
    assert best["path"] == "old"
