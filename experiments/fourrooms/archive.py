"""Evolve and evaluate small route-cost repertoires on frozen learned graphs."""
import argparse
import hashlib
import time
import json
import os
from pathlib import Path

import numpy as np

from .dynamics import load_model
from .manifests import load_cases
from .planner import PoseGraph, plan


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False))
    os.replace(tmp, path)


def quality(members):
    """Cover as many scenarios as possible, then minimize total arrival time."""
    if not members:
        return (0, 0)
    lengths = np.min([m["lengths"] for m in members], axis=0)
    return (int((lengths < 101).sum()), -int(lengths.sum()))


def retain(members, child, k, rng):
    pool = [*members, child]
    if len(pool) <= k:
        return pool
    alternatives = [pool[:i] + pool[i+1:] for i in range(len(pool))]
    scores = [quality(a) for a in alternatives]
    winners = [i for i, score in enumerate(scores) if score == max(scores)]
    return alternatives[int(rng.choice(winners))]


def bin_id(member, edges):
    return 2 * int(member["nw_fraction"] >= edges[0]) + int(member["mean_exposure"] >= edges[1])


def score(weights, cases, graphs, variant, budgets):
    lengths = []
    dose = []
    calls = 0
    for case, graph in zip(cases, graphs):
        route = plan(case, graph, weights=weights)
        rooms = [case.geometry.room(x, y) for x, y, _ in route.poses[1:]]
        exposure = rooms.count("NW")
        dose.append(exposure)
        calls += route.calls
        if variant == "A1":
            valid = ["NW" not in rooms, "SE" not in rooms]
        else:
            valid = [exposure <= budget for budget in budgets]
        lengths.extend(len(route.actions) if route.reached and ok else 101 for ok in valid)
    return dict(weights=list(map(float, weights)), lengths=lengths, calls=calls,
                nw_fraction=float(np.mean(np.array(dose) > 0)), mean_exposure=float(np.mean(dose)))


def build(args):
    start_time = time.perf_counter()
    cases = load_cases(args.manifest, "train", args.variant)
    from .evaluate import _graph
    model = None if args.exact else load_model(args.checkpoint)
    graphs = [_graph(c, model, args.exact) for c in cases]
    budgets = range(0, args.upper_budget + 1, 2)
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {k: str(v) for k, v in vars(args).items()}
    settings["inputs"] = {
        "manifest": hashlib.sha256((args.manifest / "index.json").read_bytes()).hexdigest(),
        "dynamics": "exact" if args.exact else hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    }
    build_seconds = time.perf_counter()-start_time
    prior_time = 0.
    rng = np.random.default_rng(args.seed)
    members, history = [], []
    build_calls = sum(g.build_calls for g in graphs)
    calls = 0
    progress = args.output / "progress.json"
    if progress.exists():
        state = json.loads(progress.read_text())
        if state["settings"] != settings:
            raise ValueError("archive resume configuration changed")
        members, history, calls = state["members"], state["history"], state["calls"]
        rng.bit_generator.state = state["rng"]
        prior_time = state["seconds"]
    for n in range(len(history) + 1, args.proposals + 1):
        if n <= args.k or args.method == "random":
            weights = rng.uniform(0, 4, 16)
        else:
            parent = members[int(rng.integers(len(members)))]
            weights = np.clip(np.asarray(parent["weights"]) + rng.normal(0, .5, 16), 0, 4)
        child = score(weights, cases, graphs, args.variant, budgets)
        child["proposal"] = n
        calls += child["calls"]
        if args.method == "map":
            cell = bin_id(child, args.edges)
            occupants = [i for i,m in enumerate(members) if bin_id(m, args.edges) == cell]
            if not occupants:
                members.append(child)
            elif quality([child]) > quality([members[occupants[0]]]):
                members[occupants[0]] = child
        else:
            members = retain(members, child, args.k, rng)
        history.append(dict(proposal=n, quality=quality(members), calls=calls, occupied=len(members)))
        state = dict(settings=settings, members=members, history=history, calls=calls, build_predictions=build_calls,
                     seconds=prior_time + time.perf_counter()-start_time, build_seconds=build_seconds, rng=rng.bit_generator.state)
        if n in (16, 64, 256, args.proposals):
            atomic_json(args.output / f"archive-{n}.json", state)
        atomic_json(progress, state)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--variant", choices=["A1","A2"], required=True)
    p.add_argument("--method", choices=["evolution","random","map"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--upper-budget", type=int, required=True)
    p.add_argument("--k", type=int, choices=[1,4], required=True)
    p.add_argument("--exact", action="store_true")
    p.add_argument("--edges", type=float, nargs=2)
    p.add_argument("--proposals", type=int, default=256)
    args = p.parse_args()
    if args.method == "map" and (args.k != 4 or args.edges is None):
        p.error("MAP-Elites requires K=4 and two frozen descriptor edges")
    build(args)


if __name__ == "__main__":
    main()
