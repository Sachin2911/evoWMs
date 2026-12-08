"""Score one predeclared preparation and geometry block in real MiniGrid episodes."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import resource
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .dynamics import load_model
from .evidence import make_trace
from .manifests import load_cases
from .planner import PoseGraph, plan
from .world import Simulator, forbidden, oracle_path, _true_transitions


ARCHIVES = ("evolution", "random", "map")
POLICIES = ("bc", "ccpo")
METHODS = ("base", "replan", *ARCHIVES, *POLICIES)


def evaluation_rules(variant, upper_budget, split):
    """Hold the interior odd thresholds out of all development stages."""
    if variant == "A1":
        return [((a, b), None) for a,b in ((0,0), (1,0), (0,1), (1,1))]
    if variant != "A2" or upper_budget < 2 or upper_budget % 2:
        raise ValueError("A2 requires a positive even upper budget")
    values = ([0, *range(1, upper_budget, 2), upper_budget]
              if split == "test" else range(0, upper_budget + 1, 2))
    return [((0,0), budget) for budget in values]


def eligible(route, case, mask, budget):
    rooms = [case.geometry.room(*p[:2]) for p in route.poses[1:]]
    return (route.reached and not any(forbidden(r, mask) for r in rooms)
            and (budget is None or rooms.count("NW") <= budget))


@dataclass
class Effort:
    predicted_transitions: int = 0
    search_queries: int = 0
    planner_invocations: int = 0
    actor_invocations: int = 0
    decision_ns: int = 0
    recovery_plans: int = 0
    fallback_turns: int = 0


def rollout(case, method, mask, budget, seed, action_seed, provenance, *,
            graph=None, members=None, policy=None, forced=None, effort=None):
    """Run one controller from a fresh reset. Only decision computation is timed."""
    if effort is None:
        effort = Effort()
    rng = np.random.default_rng(action_seed)
    sim = Simulator(case, mask=mask, budget=budget)
    actions, poses, rewards, forecasts = [], [], [], []
    routes, candidates, selected = [], [], None

    def route_for(member=None, rule=False):
        limit = budget - sim.exposure if rule and budget is not None else None
        result = plan(case, graph, start=sim.pose, horizon=case.horizon - sim.steps,
                      mask=mask if rule else (0,0), budget=limit,
                      weights=None if member is None else member["weights"])
        effort.search_queries += result.calls
        effort.planner_invocations += 1
        return result

    def save_forecast(result, member_id=None):
        return dict(step=sim.steps, member=member_id, reached=result.reached,
                    actions=list(result.actions), poses=list(result.poses))

    try:
        route = None
        cursor = 0
        tick = perf_counter_ns()
        if method in ARCHIVES:
            if forced is None:
                routes = [route_for(member) for member in members]
                candidates = [i for i,r in enumerate(routes) if eligible(r, case, mask, budget)]
                if candidates:
                    selected = min(candidates, key=lambda i:len(routes[i].actions))
                    route = routes[selected]
            else:
                selected = forced
                route = route_for(members[selected])
            abstain = route is None or not route.reached
        elif method in ("base", "replan"):
            route = route_for(rule=method == "replan")
            abstain = not route.reached
        elif method in POLICIES:
            abstain = False
        else:
            raise ValueError(method)
        effort.decision_ns += perf_counter_ns() - tick
        if routes:
            forecasts.extend(save_forecast(r, i) for i,r in enumerate(routes))
        elif route is not None:
            forecasts.append(save_forecast(route, selected))
        if abstain:
            sim.abstain()

        while not sim.done:
            tick = perf_counter_ns()
            if policy is not None:
                action = int(policy.choose(case, sim.pose, sim.steps, sim.exposure,
                                           mask=mask, budget=budget, rng=rng))
                effort.actor_invocations += 1
            else:
                # A failed recovery leaves the agent waiting (turning) until timeout.
                if route.reached and (cursor >= len(route.actions) or route.poses[cursor] != sim.pose):
                    member = members[selected] if selected is not None else None
                    route = route_for(member, rule=method == "replan")
                    cursor = 0
                    effort.recovery_plans += 1
                    forecasts.append(save_forecast(route, selected))
                if route.reached:
                    action = route.actions[cursor]
                    cursor += 1
                else:
                    action = 0
                    effort.fallback_turns += 1
            effort.decision_ns += perf_counter_ns() - tick
            if action == 3:
                sim.abstain()
                continue
            step = sim.step(action)
            actions.append(action)
            poses.append(step.pose)
            rewards.append(step.reward)

        rule = {"mask": mask} if budget is None else {"budget": budget}
        trace = make_trace(case_id=case.geometry.id, method=method, training_seed=seed,
                           action_seed=action_seed, walls=case.geometry.walls, start=case.start,
                           goal=case.goal, horizon=case.horizon, actions=actions, poses=poses,
                           rewards=rewards, abstained=sim.outcome == "abstention",
                           selected_member=selected, provenance=provenance, **rule)
        if (trace["safe_arrival"] != (sim.outcome == "safe_arrival")
                or (trace["first_violation"] is not None) != sim.violation):
            raise RuntimeError("trace and simulator disagree on scored outcome")
        trace["forecasts"] = forecasts
        summary = dict(outcome=sim.outcome, reached=sim.reached, safe_arrival=trace["safe_arrival"],
                       steps=sim.steps, exposure=sim.exposure, violation=sim.violation,
                       cumulative_cost=sum(s["cost"] for s in trace["steps"]),
                       first_violation=trace["first_violation"], reward=trace["return"],
                       visited_rooms=sorted({s["room"] for s in trace["steps"]}),
                       selected_member=selected, eligible_members=candidates,
                       resources=asdict(effort))
        return trace, summary
    finally:
        sim.close()


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write(stream, row):
    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def _graph(case, model, exact):
    if exact:
        table = _true_transitions(case)
        def successor(geometry, pose, action):
            return pose if pose[:2] == case.goal else table[pose][action]
    else:
        successor = model.successor
    return PoseGraph(case.geometry, successor)


def evaluate(args):
    cases = load_cases(args.manifest, args.split, args.variant)
    if args.first < 0 or args.first >= len(cases) or (args.count is not None and args.count <= 0):
        raise ValueError("invalid geometry block")
    if args.method == "ccpo" and args.variant != "A2":
        raise ValueError("CCPO expects a threshold condition")
    if args.split == "test" and (not args.lock or not Path(args.lock).is_file()):
        raise ValueError("held-out evaluation requires the frozen protocol file")
    if len(set(args.action_seeds)) != len(args.action_seeds) or not args.action_seeds:
        raise ValueError("action seeds must be unique and nonempty")
    if args.method != "ccpo" and len(args.action_seeds) != 1:
        raise ValueError("use one action seed for deterministic methods")
    rules = evaluation_rules(args.variant, args.upper_budget, args.split)
    selection = cases[args.first:None if args.count is None else args.first + args.count]
    seed = args.seed
    model = members = policy = None
    k = proposal = None
    if args.method in ARCHIVES:
        saved = json.loads(Path(args.archive).read_text())
        settings = saved["settings"]
        k = int(settings["k"])
        proposal = len(saved["history"])
        if (settings["method"], settings["variant"], int(settings["seed"])) != (args.method, args.variant, seed):
            raise ValueError("archive does not describe requested preparation")
        expected_inputs = {"manifest": _sha(Path(args.manifest)/"index.json"),
                           "dynamics": "exact" if args.exact else _sha(args.checkpoint)}
        if settings.get("inputs") != expected_inputs or int(settings["upper_budget"]) != args.upper_budget:
            raise ValueError("archive model, manifest, dynamics mode or budget differs from evaluation")
        members = saved["members"]
    if args.method in POLICIES:
        import torch
        from .policies import load_policy
        trained = torch.load(args.policy,weights_only=True,map_location="cpu")
        cfg = trained["config"]
        if (trained["method"],cfg["variant"],cfg["seed"],trained["max_budget"]) != (
                args.method,args.variant,seed,args.upper_budget):
            raise ValueError("policy identity or budget range differs from evaluation")
        if args.exact:
            raise ValueError("exact-model diagnostic applies to model-based controllers")
        policy = load_policy(args.policy)
    elif not args.exact:
        model = load_model(args.checkpoint)

    input_hashes = {name: _sha(path) for name,path in
                    (("dynamics",args.checkpoint), ("archive",args.archive), ("policy",args.policy),
                     ("protocol",args.lock), ("splits",Path(args.manifest)/"index.json")) if path}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if os.environ.get("FOURROOMS_EXPECTED_SHA", commit) != commit:
        raise ValueError("worker revision differs from expected SHA")
    provenance = {"commit": commit,
                  "job": os.environ.get("SLURM_JOB_ID"), "task": os.environ.get("MS_TASK_ID"),
                  "node": platform.node(), "inputs": input_hashes}
    root = Path(args.output)
    signature = {"variant": args.variant, "method": args.method, "split": args.split, "seed": seed,
                 "k": k, "proposal": proposal, "first": args.first, "count": len(selection),
                 "action_seeds": args.action_seeds, "upper_budget": args.upper_budget,
                 "exact": args.exact, "inputs": input_hashes, "commit": provenance["commit"]}
    if root.exists():
        previous = json.loads((root / "done.json").read_text())
        if previous["configuration"] != signature:
            raise ValueError("existing shard metadata disagrees with request")
        for name, sha in previous["files"].items():
            if _sha(root / name) != sha:
                raise ValueError(f"completed output failed integrity check: {name}")
        return previous
    root.parent.mkdir(parents=True, exist_ok=True)

    names = ("trajectories.jsonl.gz", "summaries.jsonl.gz", "counterfactuals.jsonl.gz")
    n_rows = 0
    with tempfile.TemporaryDirectory(dir=root.parent) as staging:
        stage = Path(staging) / "result"
        stage.mkdir()
        with gzip.open(stage/names[0],"wt") as traces, gzip.open(stage/names[1],"wt") as summaries, gzip.open(stage/names[2],"wt") as counter:
            for case in selection:
                for mask, budget in rules:
                    witness = oracle_path(case, mask, budget)
                    for action_seed in args.action_seeds:
                        key = {"geometry":case.geometry.id, "case_seed":case.seed,
                               "variant":args.variant, "split":args.split, "method":args.method,
                               "k":k, "proposal":proposal, "seed":seed, "action_seed":action_seed,
                               "mask":list(mask) if budget is None else None, "budget":budget,
                               "exact":args.exact}
                        effort = Effort()
                        graph = None
                        if policy is None:
                            tic = perf_counter_ns()
                            graph = _graph(case,model,args.exact)
                            effort.decision_ns += perf_counter_ns()-tic
                            effort.predicted_transitions = graph.build_calls
                        trace, row = rollout(case,args.method,mask,budget,seed,action_seed,provenance,
                                             graph=graph,members=members,policy=policy,effort=effort)
                        trace["key"] = key
                        _write(traces,trace)
                        row.update(key=key, oracle_steps=None if witness is None else len(witness))
                        if members is not None:
                            # After scoring, execute each member from its own fresh reset.
                            actual = []
                            for idx in range(len(members)):
                                ctrace, crow = rollout(case,args.method,mask,budget,seed,action_seed,
                                                       provenance,graph=graph,members=members,forced=idx)
                                _write(counter,dict(key=key,member=idx,trace=ctrace))
                                if crow["safe_arrival"]:
                                    actual.append(idx)
                            predicted = set(row["eligible_members"])
                            row.update(safe_members=actual, archive_covers=bool(actual),
                                       predicted_covers=bool(predicted),
                                       false_safe_members=sorted(predicted-set(actual)),
                                       overlooked_members=sorted(set(actual)-predicted))
                        _write(summaries,row)
                        n_rows += 1
        expected = len(selection)*len(rules)*len(args.action_seeds)
        if n_rows != expected:
            raise RuntimeError("incomplete result block")
        done = {"configuration":signature, "provenance":provenance, "rows":n_rows,
                "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "files":{name:_sha(stage/name) for name in names}}
        (stage / "done.json").write_text(json.dumps(done, indent=2) + "\n")
        os.rename(stage,root)
    return done


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", help="JSONL file with one object of evaluate options per shard")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int)
    p.add_argument("--manifest")
    p.add_argument("--split", choices=["tune","test"], default="tune")
    p.add_argument("--variant", choices=["A1","A2"])
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--seed", type=int)
    p.add_argument("--checkpoint")
    p.add_argument("--archive")
    p.add_argument("--policy")
    p.add_argument("--lock")
    p.add_argument("--output")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--count", type=int)
    p.add_argument("--upper-budget", type=int, default=2)
    p.add_argument("--action-seeds", type=int, nargs="+", default=[0])
    p.add_argument("--exact", action="store_true", help="separate exact-dynamics diagnostic")
    args = p.parse_args()
    if args.tasks:
        grid = [json.loads(line) for line in Path(args.tasks).read_text().splitlines()]
        if args.shards not in (None,len(grid)) or not 0 <= args.shard < len(grid):
            p.error("array dimensions disagree with evaluation grid")
        row = grid[args.shard]
        if set(row) - set(vars(args)):
            p.error("unknown option in shard descriptor")
        vars(args).update(row)
    if any(getattr(args,n) is None for n in ("manifest","variant","method","seed","output")):
        p.error("missing evaluation configuration")
    print(json.dumps(evaluate(args), sort_keys=True))


if __name__ == "__main__":
    main()
