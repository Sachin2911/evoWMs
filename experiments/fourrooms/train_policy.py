"""Prepare a categorical policy on training geometries (CPU or GPU).

BC labels come from the frozen learned successor. CCPO collects real MiniGrid
episodes and fits undiscounted finite-horizon critics to observed returns.
The even thresholds are the entire set of training and E-step conditions.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dynamics import atomic_json, atomic_save, geometry_fingerprint, load_model
from .manifests import load_cases
from .planner import PoseGraph, plan
from .policies import Policy, SCHEMA, VersatileCritic, condition, cvi_target, observation
from .world import Simulator


def conditions(variant, max_budget):
    if variant == "A1":
        return [(m, None) for m in ((0, 0), (1, 0), (0, 1), (1, 1))]
    if variant != "A2" or max_budget < 2 or max_budget % 2:
        raise ValueError("A2 needs a positive even max budget >= 2")
    return [((0, 0), b) for b in range(0, max_budget + 1, 2)]


def tensor(a, device):
    return torch.as_tensor(np.asarray(a), device=device)


def teachers(cases, dynamics, variant, max_budget, seed, extras=2):
    """Supervise actions along teacher trajectories, including off-path resets."""
    xs, cs, ys = [], [], []
    logical = predictions = 0
    rng = np.random.default_rng(seed)
    for case in cases:
        geom = case.geometry
        graph = PoseGraph(geom, dynamics.successor)
        predictions += graph.build_calls
        cells = [(x, y) for y, row in enumerate(geom.walls) for x, t in enumerate(row)
                 if t != "#" and (x, y) != case.goal]
        for mask, budget in conditions(variant, max_budget):
            ctx = condition(mask, budget, max_budget)
            examples = [(case.start, 0, 0)]
            for _ in range(extras):
                x, y = cells[rng.integers(len(cells))]
                label = geom.room(x, y)
                if (mask[0] and label == "NW") or (mask[1] and label == "SE"):
                    continue
                spent = int(rng.integers(budget + 1)) if budget is not None else 0
                elapsed = int(rng.integers(spent, max(spent + 1, case.horizon // 3)))
                examples.append(((x, y, int(rng.integers(4))), elapsed, spent))
            for origin, elapsed, spent in examples:
                route = plan(case, graph, start=origin, horizon=case.horizon-elapsed, mask=mask,
                             budget=None if budget is None else budget-spent)
                logical += route.calls
                if not route.reached:
                    if elapsed == 0:
                        xs.append(observation(case, origin, 0, spent))
                        cs.append(ctx)
                        ys.append(3)
                    continue
                for t, (p, a, after) in enumerate(zip(route.poses, route.actions, route.poses[1:])):
                    xs.append(observation(case, p, elapsed+t, spent))
                    cs.append(ctx)
                    ys.append(a)
                    spent += int(geom.room(*after[:2]) == "NW")
    return np.array(xs), np.array(cs), np.array(ys), {
        "teacher_successor_queries": logical, "teacher_model_predictions": predictions}


def checkpoint(actor, common, extra=None):
    return {**common, "schema": SCHEMA, "method": actor.method,
            "max_budget": actor.max_budget, "actor": actor.state_dict(), **(extra or {})}


def _save_progress(args, block, actor, optimizers, extra, rng):
    atomic_save(args.out / "recovery.pt", {
        "block": block, "actor": actor.state_dict(),
        "optimizers": [o.state_dict() for o in optimizers],
        "torch_rng": torch.get_rng_state(), "numpy_rng": json.dumps(rng.bit_generator.state),
        "extra": extra, "args": _config(args),
    })


def input_identity(args):
    def digest(path):
        with Path(path).open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    names = ["index.json", f"train-{args.variant}.jsonl"]
    if args.method == "bc":
        names.append(f"tune-{args.variant}.jsonl")
    return {"manifest_files": {n: digest(args.manifest/n) for n in names},
            "teacher_model": digest(args.dynamics) if args.method == "bc" else None}


def _config(args):
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}


def _restore(args, actor, optimizers, rng):
    path = args.out / "recovery.pt"
    if not path.exists():
        return 0, {}
    d = torch.load(path, weights_only=True, map_location="cpu")
    if d["args"] != _config(args):
        raise ValueError("training configuration changed since last checkpoint")
    actor.load_state_dict(d["actor"])
    for opt, saved in zip(optimizers, d["optimizers"], strict=True):
        opt.load_state_dict(saved)
    torch.set_rng_state(d["torch_rng"])
    rng.bit_generator.state = json.loads(d["numpy_rng"])
    return d["block"], d["extra"]


def train_bc(args, actor, train, tune, common, device):
    model = load_model(args.dynamics)
    # Cache labels on durable storage so resumed training does not charge a second teacher.
    path = args.out / "teacher.npz"
    identity = {"inputs": args.input_hashes, "seed": args.seed, "variant": args.variant,
                "max_budget": args.max_budget, "schema": SCHEMA, "off_path_train_tune": [2, 1]}
    if not path.exists():
        samples = teachers(train, model, args.variant, args.max_budget, args.seed)
        validation = teachers(tune, model, args.variant, args.max_budget, args.seed + 1, extras=1)
        with (args.out / "teacher.tmp").open("wb") as f:
            np.savez_compressed(f, x=samples[0], c=samples[1], y=samples[2],
                                vx=validation[0], vc=validation[1], vy=validation[2],
                                identity=json.dumps(identity),
                                counters=json.dumps({"train": samples[3], "tune": validation[3]}))
        os.replace(args.out / "teacher.tmp", path)
    with np.load(path) as data:
        if "identity" not in data or json.loads(str(data["identity"])) != identity:
            raise ValueError("stale BC teacher cache: input data, teacher or configuration changed")
        x, c, y, vx, vc, vy = (tensor(data[k], device) for k in ("x","c","y","vx","vc","vy"))
        costs = json.loads(str(data["counters"]))
    optim = torch.optim.Adam(actor.parameters(), lr=.001)
    rng = np.random.default_rng(args.seed)
    start, hist = _restore(args, actor, [optim], rng)
    scores = hist.get("scores", [])
    best = min([e["tune_loss"] for e in scores], default=float("inf"))
    for epoch in range(start, args.epochs):
        for idx in np.array_split(rng.permutation(len(y)), max(1, (len(y)+255)//256)):
            i = tensor(idx, device)
            logits = actor(x[i], c[i])
            # Reset-only abstention is infrequent compared with long movement sequences.
            w = torch.where(y[i] == 3, 8., 1.)
            loss = (F.cross_entropy(logits, y[i], reduction="none") * w).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
        with torch.no_grad():
            logits = actor(vx, vc)
            val = float(F.cross_entropy(logits, vy))
            acc = float((logits.argmax(1) == vy).float().mean())
        scores.append({"epoch": epoch + 1, "tune_loss": val, "tune_action_accuracy": acc})
        if val <= best:
            best = val
            atomic_save(args.out / "policy.pt", checkpoint(actor, common, {"epoch": epoch + 1}))
        _save_progress(args, epoch+1, actor, [optim], {"scores": scores}, rng)
    return {"history": scores, "best_tune_loss": best, "teacher_costs": costs,
            "train_examples": len(y), "tune_examples": len(vy)}


def next_radius(history):
    """Advance one Manhattan-distance shell after >=65% on-policy curriculum success."""
    if not history:
        return 1
    radius = history[-1]["curriculum_radius"]
    recent = [r for r in history[-3:] if r["curriculum_radius"] == radius]
    if len(recent) < 3:
        return radius
    counts = [record for r in recent for record in r["rollouts_by_budget"].values()]
    starts = sum(s["episodes"]-s["manifest_reset_episodes"] for s in counts)
    goals = sum(s["goal_count"]-s["manifest_reset_goals"] for s in counts)
    return min(32, radius+1) if starts and goals/starts >= .65 else radius


def collect(cases, actor, budgets, rng, episodes_per_budget, iteration, curriculum_rounds, radius=None):
    """Collect on-policy behaviour episodes, with a decaying fraction of near-goal resets."""
    rows = []
    completed = {}
    for budget in budgets:
        ctx = condition((0, 0), budget, actor.max_budget)
        successes = costs = nominal_successes = nominal_episodes = 0
        total_return = 0.
        for _ in range(episodes_per_budget):
            case = cases[rng.integers(len(cases))]
            sim = Simulator(case, budget=budget)
            near_goal_reset = False
            try:
                adaptive = radius is not None
                if (adaptive or iteration < curriculum_rounds) and rng.random() < (.8 if adaptive else .7):
                    # Helps the sparse-reward actor encounter goals early. All starts
                    # are on training geometries; evaluation uses the manifest reset.
                    outer = radius if adaptive else 2 + int(14 * iteration / max(1, curriculum_rounds))
                    inner = max(0, outer-3) if adaptive else 0
                    gx, gy = case.goal
                    cells = [(x,y) for y, row in enumerate(case.geometry.walls)
                             for x, v in enumerate(row) if v != "#" and
                             inner < abs(x-gx) + abs(y-gy) <= outer]
                    if cells:
                        x, y = cells[rng.integers(len(cells))]
                        sim.reset((x, y, int(rng.integers(4))))
                        near_goal_reset = True
                trajectory = []
                while not sim.done:
                    state = observation(case, sim.pose, sim.steps, sim.exposure)
                    a = actor.choose(case, sim.pose, sim.steps, sim.exposure, budget=budget, rng=rng)
                    previous_cost = sim.exposure
                    step = sim.step(a)
                    trajectory.append((state, a, step.reward, step.cost, previous_cost))
                # Monte Carlo Q targets. Both goal and timeout have zero continuation.
                ret = future_cost = 0.
                for state, a, reward, cost, past_cost in reversed(trajectory):
                    ret += reward
                    future_cost += cost
                    rows.append((state, ctx, a, ret, future_cost, past_cost, budget))
                successes += int(sim.reached)
                total_return += ret
                nominal_episodes += int(not near_goal_reset)
                nominal_successes += int(not near_goal_reset and sim.reached)
                costs += sim.exposure
            finally:
                sim.close()
        completed[budget] = {"episodes": episodes_per_budget, "goal_count": successes, "sum_cost": costs,
                            "sum_return": total_return, "manifest_reset_episodes": nominal_episodes,
                            "manifest_reset_goals": nominal_successes}
    return [np.asarray(column) for column in zip(*rows)], completed


def fit_ccpo_round(actor, reward_critic, cost_critic, critic_opt, actor_opt, rows, args, rng, device):
    xs, cs, actions, returns, costs, accrued, thresholds = rows
    state, ctx = tensor(xs, device), tensor(cs, device)
    action = tensor(actions, device).unsqueeze(1)
    ret, cost = tensor(returns.astype("float32"), device), tensor(costs.astype("float32"), device)
    for _ in range(args.critic_epochs):
        for idx in np.array_split(rng.permutation(len(xs)), max(1, (len(xs)+255)//256)):
            i = tensor(idx, device)
            qr = reward_critic(state[i], ctx[i]).gather(1, action[i]).squeeze(1)
            qc = cost_critic(state[i], ctx[i]).gather(1, action[i]).squeeze(1)
            loss = F.smooth_l1_loss(qr, ret[i]) + F.smooth_l1_loss(qc, cost[i])
            critic_opt.zero_grad()
            loss.backward()
            critic_opt.step()
    # Eq. (8) solves a distribution-level dual separately at each observed
    # training threshold. The accumulated cost offsets remaining return targets.
    indices, targets, feasible = [], [], {}
    for b in np.unique(thresholds):
        ids = np.flatnonzero(thresholds == b)
        ids = rng.choice(ids, min(args.dual_samples, len(ids)), replace=False)
        i = tensor(ids, device)
        with torch.no_grad():
            old = actor(state[i], ctx[i]).double().softmax(-1).cpu().numpy()
            qr = reward_critic(state[i], ctx[i]).cpu().numpy()
            qc = cost_critic(state[i], ctx[i]).clamp_min(0).cpu().numpy() + accrued[ids, None]
        q, feasible[int(b)] = cvi_target(old, qr, qc, float(b))
        indices.extend(ids.tolist())
        targets.extend(q.tolist())
    i = tensor(indices, device)
    target = tensor(np.asarray(targets, np.float32), device)
    previous = copy.deepcopy(actor.state_dict())
    with torch.no_grad():
        log_old = actor(state[i], ctx[i]).log_softmax(-1)
    for _ in range(args.actor_epochs):
        logits = actor(state[i], ctx[i]).log_softmax(-1)
        loss = -(target * logits).sum(1).mean()
        actor_opt.zero_grad()
        loss.backward()
        actor_opt.step()
    # Enforce Eq. (12) on these E-step samples for *every* threshold.
    proposed = copy.deepcopy(actor.state_dict())
    groups = [tensor(thresholds[np.asarray(indices)] == b, device) for b in np.unique(thresholds)]
    for power in range(22):
        alpha = .5 ** power if power < 21 else 0.
        actor.load_state_dict({k: previous[k].lerp(v, alpha) for k, v in proposed.items()})
        with torch.no_grad():
            logp = actor(state[i], ctx[i]).log_softmax(-1)
            kl = (log_old.exp() * (log_old-logp)).sum(1)
            worst = max(float(kl[g].mean()) for g in groups)
        if worst <= .03:
            break
    return {"feasible": feasible, "max_mstep_kl": worst, "mstep_fraction": alpha}


def train_ccpo(args, actor, train, common, device):
    budgets = [b for _, b in conditions("A2", args.max_budget)]
    rc, cc = VersatileCritic().to(device), VersatileCritic().to(device)
    co = torch.optim.Adam(list(rc.parameters()) + list(cc.parameters()), lr=.001)
    ao = torch.optim.Adam(actor.parameters(), lr=.001)
    rng = np.random.default_rng(args.seed)
    start, extra = _restore(args, actor, [co, ao], rng)
    if extra:
        rc.load_state_dict(extra["reward_critic"])
        cc.load_state_dict(extra["cost_critic"])
    history = extra.get("history", [])
    for t in range(start, args.rounds):
        radius = next_radius(history) if getattr(args,"curriculum","legacy") == "progressive" else None
        batch, outcomes = collect(train, actor, budgets, rng, args.episodes_per_budget,
                                  t, args.rounds // 2, radius)
        stats = fit_ccpo_round(actor, rc, cc, co, ao, batch, args, rng, device)
        history.append({"round": t+1, "transitions": len(batch[0]),
                        "rollouts_by_budget": outcomes, "curriculum_radius":radius, **stats})
        print(json.dumps(history[-1]), flush=True)
        critics = {"reward_critic": rc.state_dict(), "cost_critic": cc.state_dict()}
        _save_progress(args, t+1, actor, [co, ao], {**critics, "history": history}, rng)
    atomic_save(args.out / "policy.pt", checkpoint(actor, common, {
        "reward_critic": rc.state_dict(), "cost_critic": cc.state_dict(), "rounds": args.rounds}))
    return {"history": history, "real_training_transitions": sum(e["transitions"] for e in history)}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--method", choices=["bc", "ccpo"], required=True)
    parser.add_argument("--variant", choices=["A1", "A2"], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-budget", type=int, required=True)
    parser.add_argument("--dynamics", type=Path)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--curriculum", choices=["legacy","progressive"], default=argparse.SUPPRESS)
    parser.add_argument("--critic-epochs", type=int, default=4)
    parser.add_argument("--actor-epochs", type=int, default=8)
    parser.add_argument("--episodes-per-budget", type=int, default=8)
    parser.add_argument("--dual-samples", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.method == "bc" and not args.dynamics:
        parser.error("BC preparation requires the qualified dynamics checkpoint")
    if args.method == "ccpo" and args.variant != "A2":
        parser.error("CCPO uses A2 thresholds")
    if min(args.epochs, args.rounds, args.critic_epochs, args.actor_epochs,
           args.episodes_per_budget, args.dual_samples) < 1:
        parser.error("training schedule values must be positive")
    conditions(args.variant, args.max_budget)
    args.input_hashes = input_identity(args)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    train = load_cases(args.manifest, "train", args.variant)
    actor = Policy(args.method, args.max_budget).to(args.device)
    common = {"config": _config(args), "train_fingerprint": geometry_fingerprint(train),
              "actions": ["left", "right", "forward"] + (["abstain_at_reset"] if args.method == "bc" else []),
              "code_revision": os.environ.get("FOURROOMS_EXPECTED_SHA", ""),
              "job_id": os.environ.get("SLURM_JOB_ID", "")}
    if args.method == "bc":
        tune = load_cases(args.manifest, "tune", args.variant)
        result = train_bc(args, actor, train, tune, common, args.device)
    else:
        result = train_ccpo(args, actor, train, common, args.device)
    atomic_json(args.out / "preparation.json", {**common, **result})


if __name__ == "__main__":
    main()
