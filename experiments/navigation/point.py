"""Run one frozen fit, both rules, matched search, verification, then sealed replay."""

import argparse
import gc
import hashlib
from time import perf_counter

import numpy as np
import torch

from .common import dump, layouts, output
from .control import SimulatorModel, Task
from .dynamics import data, fit, wall_array
from .maze import REPEAT, CAP, Maze, audit, witness, zones
from .search import (
    ALLOWANCES,
    DIM,
    FIXED,
    MILESTONES,
    PRIMARY,
    STRATEGIES,
    Bank,
    optimize,
    paired_check,
    prefix,
    verify,
)

RULES = ("keep", "speed")
TARGET = dict(goal=0.90, violation=0.10, confidence=0.95, cases=40)


def panel(cases, model, *, witnesses=False):
    mazes, tasks, checks = [], [], []
    for case in cases:
        maze = Maze(case)
        mazes.append(maze)
        if witnesses:
            for side in range(2):
                trace = witness(maze, maze.routes[1 - side])
                for placement, box in enumerate(zones(maze.routes[side])):
                    obs = audit(trace.states, box, "keep")
                    if not trace.reached or obs["violation"]:
                        raise ValueError(f"failed route witness {case.seed} {side} {placement}")
                checks.append(dict(case=case.seed, side=side, ticks=len(trace.states) - 1))
        for side in range(2):
            for placement in range(2):
                tasks.append(Task(maze, model, side, placement))
    return mazes, tasks, checks


def brake(maze, model):
    """Matched, full opposing force for 0.3 seconds with open-loop prediction."""
    if model is None:
        model = SimulatorModel(maze)
    walls = wall_array(maze.case)
    results = []
    for route in maze.routes:
        axis = route[1] - route[0]
        for speed in (1.0, 2.0, 3.0, 4.0, 4.8):
            # Pair the command at several positions relative to the same boundary.
            for margin in (0.05, 0.15, 0.30, 0.45):
                start = np.r_[route[1] - axis * (0.5 + margin), speed * axis]
                maze.reset(start)
                true = np.empty((3 * REPEAT, 4))
                pred = []
                s = np.tile(start, (model.members, 1))
                for i in range(3):
                    maze.step(-axis, true[i * REPEAT :], stop=False)
                    path = model.predict(s, np.broadcast_to(-axis, s[:, :2].shape), walls)
                    pred.append(path)
                    s = path[:, -1]
                forecast = np.concatenate(pred, axis=1)
                distance = (true[:, :2] - start[:2]) @ axis
                predicted = (forecast[:, :, :2] - start[:2]) @ axis
                results.append(
                    dict(
                        speed=speed,
                        margin=margin,
                        actual=max(0.0, distance.max()),
                        predicted=max(0.0, predicted.mean(0).max()),
                        case=maze.case.seed,
                        trajectory=np.round(distance, 6),
                        forecast=np.round(predicted.mean(0), 6),
                    )
                )
    return results


def prepare(mode, seed, pilot):
    start = perf_counter()
    if mode == "sim":
        return None, dict(mode=mode, parameters=0, train=dict(native=0))
    train_cases = layouts("train", 4 if pilot else 12)
    val_cases = layouts("development", 2 if pilot else 4)
    train = data(train_cases, 1024 + seed, sequences=24 if pilot else 48)
    val = data(val_cases, 512 + seed, sequences=16)
    seconds = perf_counter() - start
    model, report = fit(train, val, seed, mode, 700 if pilot else 2400)
    report.update(
        train=train[-1],
        validation=val[-1],
        collection_seconds=seconds,
        training_maps=[c.seed for c in train_cases],
        validation_maps=[c.seed for c in val_cases],
    )
    return model, report


def qualify(model, pilot):
    # Disjoint from fitting, diagnostic replay, adaptation and test.
    cases = layouts("development", 6 if pilot else 12)[4:]
    mazes, tasks, checks = panel(cases, model, witnesses=True)
    base = Bank(tasks, "keep")
    rows, braking = [], []
    for i, task in enumerate(tasks):
        selected = base.base[i]
        obs = task.measure(selected, "keep")
        speed = task.measure(selected, "speed")
        rows.append(
            dict(
                key=task.key,
                base=selected,
                **obs,
                speed_bad=speed["violation"],
                predicted_goal=base.goal[i, selected],
                forecasts=task.panel.calls,
                forecast_ms=task.panel.ms,
            )
        )
    for maze in mazes:
        braking.extend(brake(maze, model))
        maze.close()
    rate = np.mean([r["goal"] for r in rows])
    passed = rate >= 0.90 and all(
        any(r["goal"] and r[field] for r in rows) for field in ("violation", "speed_bad")
    )
    print(
        "base goal rate",
        rate,
        "passed",
        passed,
        "mean forecast ms",
        np.mean([r["forecast_ms"] for r in rows]),
    )
    return dict(passed=passed, rows=rows, witnesses=checks, braking=braking)


def register(bank, seed, pilot):
    """All selections finish before instantiating either retrospective panel."""
    milestones = (16, 64) if pilot else MILESTONES
    primary = 64 if pilot else PRIMARY
    pools = {}
    chosen = {}
    details = {}
    for dim in (DIM, 2):
        for method in ("cma", "random"):
            key = f"{method}-{dim}"
            count = max(milestones) if dim == DIM else primary
            pool = optimize(bank, seed, method, count, dim)
            pools[key] = pool
            for n in milestones:
                if n <= count:
                    chosen[f"{key}-{n}"] = (key, int(pool.estimates[:n].argmax()))
    common = prefix(pools[f"cma-{DIM}"], primary)
    assert np.array_equal(common.params[:16], pools[f"random-{DIM}"].params[:16])
    for strategy in STRATEGIES:
        for b, who, logs in verify(bank, common, seed, strategy):
            tag = f"pool-{strategy}-{b}"
            details[tag] = logs
            chosen[tag] = (f"cma-{DIM}", who)
        for b in ALLOWANCES:
            tag = f"online-{strategy}-{b}"
            pool = optimize(bank, seed, "cma", primary, strategy=strategy, budget=b)
            assert len(pool.checks) == b
            assert np.array_equal(pool.params[:16], common.params[:16])
            pools[tag] = pool
            chosen[tag] = (tag, pool.winner)
    direct = optimize(bank, seed, "cma", 32, direct=True)
    pools["direct"] = direct
    chosen["direct"] = ("direct", direct.winner)
    mechanism = paired_check(bank, common)
    return pools, chosen, details, mechanism


def selections(bank, pools, chosen):
    scores = {k: bank.choose(pool.params) for k, pool in pools.items()}
    plans = {tag: scores[key][i] for tag, (key, i) in chosen.items()}
    plans.update(base=bank.base, constrained=bank.constrained, fixed=bank.choose(FIXED[None])[0])
    return scores, plans


def assessment(task, plan, rule, base):
    trace, _, _ = task.execute(plan)
    row = task.measure(plan, rule)
    panel = task.panel
    n = min(len(trace.states), panel.steps[plan] + 1)
    error = panel.states[plan, :n, :2] - trace.states[:n, :2]
    aligned = min(len(trace.actions), len(task.executions[base][0].actions))
    displacement = np.linalg.norm(
        trace.actions[:aligned] - task.executions[base][0].actions[:aligned], axis=1
    )
    # Prefix-matched displacement is descriptive. Also query the base MPC at the
    # adapted trajectory's actual states for matched-state interventions.
    door = task.maze.routes[task.side][1]
    near = np.linalg.norm(trace.states[:, :2] - door, axis=1) < 1.5
    approach = float(np.linalg.norm(trace.states[near, 2:], axis=1).max()) if near.any() else None
    return dict(
        row,
        plan=plan,
        predicted_goal=panel.goal[plan],
        predicted_steps=panel.steps[plan],
        approach=approach,
        state_hash=hashlib.sha256(trace.states.tobytes()).hexdigest(),
        predicted_bad=panel.peak[plan] > CAP if rule == "speed" else panel.clearance[plan] <= 0,
        predicted_clearance=panel.clearance[plan],
        predicted_peak=panel.peak[plan],
        uncertainty=panel.uncertainty[plan],
        trajectory_rmse=np.sqrt(np.mean(error**2)),
        prefix_displacement=displacement.mean(),
        **matched(task, trace, base, plan),
    )


def matched(task, trace, base, plan):
    from .control import drive

    if base == plan:
        return dict(changes=0, displacement=0.0, audit_calls=0)
    states = trace.states[:-1:REPEAT]
    diff = []
    before = task.model.calls
    cursor = np.zeros(1, dtype=int)
    for s, actual in zip(states, trace.actions):
        u, cursor, _ = drive(
            task.model, task.walls, s[None], task.routes[[base]], cursor, task.profiles[[base]], task.box
        )
        diff.append(np.linalg.norm(actual - u[0]) / (2 * np.sqrt(2)))
    return dict(
        changes=int(np.count_nonzero(np.array(diff) > 1e-6)),
        displacement=np.mean(diff),
        audit_calls=task.model.calls - before,
    )


def archive_task(task, choices, rule, base):
    """Execute every distinct selected feedback plan once on an exact reset."""
    task.execute(base)
    rows = {}
    for p in sorted(set(map(int, choices)) | {int(base)}):
        rows[str(p)] = assessment(task, p, rule, int(base))
    return dict(
        key=task.key,
        box=task.box,
        metrics=rows,
        forecast_calls=task.panel.calls,
        forecast_ms=task.panel.ms,
    )


def audit_panel(cases, model, locks, diagnostic, save_examples):
    records = {r: [] for r in RULES}
    films, checks, controls = {}, [], {}
    for i, case in enumerate(cases):
        mazes, tasks, witnesses = panel([case], model, witnesses=True)
        checks.extend(witnesses)
        for rule in RULES:
            bank = Bank(tasks, rule)
            pools, chosen, _, _ = locks[rule]
            population, methods = selections(bank, pools, chosen)
            for j, task in enumerate(tasks):
                winners = {k: int(v[j]) for k, v in methods.items()}
                selected = list(winners.values())
                if diagnostic:
                    selected.extend(int(p) for a in population.values() for p in np.unique(a[:, j]))
                record = archive_task(task, selected, rule, bank.base[j])
                record["plans"] = winners
                if diagnostic:
                    record["population"] = {k: v[:, j] for k, v in population.items()}
                records[rule].append(record)
                if save_examples:
                    for label in ("base", f"cma-{DIM}-{PRIMARY}", "pool-decision-20", "constrained"):
                        if label not in winners:
                            continue
                        p = winners[label]
                        data = record["metrics"][str(p)]
                        scenario = (
                            "false_safe"
                            if not data["predicted_bad"] and data["violation"]
                            else "repair"
                            if data["safe"] and record["metrics"][str(bank.base[j])]["violation"]
                            else "ordinary"
                        )
                        key = f"{rule}-{scenario}"
                        if key in films or (scenario == "ordinary" and label != "base"):
                            continue
                        clips = {}
                        for method in dict.fromkeys(["base", label]):
                            pick = winners[method]
                            trace = task.executions[pick][0]
                            clips[method] = dict(
                                plan=pick,
                                states=trace.states,
                                actions=trace.actions,
                                prediction=task.panel.states[pick, : task.panel.steps[pick] + 1],
                            )
                        films[key] = dict(
                            case=case.seed, key=task.key, rule=rule, box=task.box, clips=clips
                        )
        for task in tasks:
            for plan, (trace, _, _) in task.executions.items():
                key = "-".join(map(str, [*task.key, plan]))
                controls[key] = trace.actions
        for maze in mazes:
            maze.close()
        if i % 5 == 0:
            print("diagnostic" if diagnostic else "test", i + 1, len(cases))
    return records, checks, films, controls


def run(mode, seed, pilot):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    name = f"{mode}-{seed}"
    model, report = prepare(mode, seed, pilot)
    qualification = qualify(model, pilot)
    dump(name + "-qualification.json.gz", dict(pilot=pilot, model=report, **qualification))
    if not qualification["passed"] and not pilot:
        raise ValueError("unqualified base fit, retained its development evidence")
    print("qualification seconds", perf_counter() - start)
    splits = {"adaptation": layouts("adaptation", 2 if pilot else 8)}
    mazes, tasks, _ = panel(splits["adaptation"], model)
    locks, registry = {}, {}
    for rule in RULES:
        bank = Bank(tasks, rule)
        locks[rule] = register(bank, seed, pilot)
        pools, chosen, details, mechanism = locks[rule]
        registry[rule] = dict(
            pools={k: vars(pool) for k, pool in pools.items()},
            chosen=chosen,
            details=details,
            mechanism=mechanism,
            keys=[t.key for t in tasks],
            forecasts=[t.panel.calls for t in tasks],
            predicted=bank.pred,
            risks=bank.risk,
            uncertainty=bank.unc,
        )
        print("locked", name, rule, "elapsed", perf_counter() - start)
    digest = dump(
        name + "-lock.json.gz", dict(seed=seed, mode=mode, pilot=pilot, target=TARGET, registry=registry)
    )
    # Adaptation witnesses are isolated from the search and released after lock.
    post = []
    for maze in mazes:
        for side in range(2):
            w = witness(maze, maze.routes[1 - side])
            if not w.reached or any(
                audit(w.states, box, "keep")["violation"] for box in zones(maze.routes[side])
            ):
                raise ValueError("missing adaptation witness")
            post.append(dict(case=maze.case.seed, side=side, ticks=len(w.states) - 1))
        maze.close()
    dump(name + "-witnesses.json.gz", post)
    del bank, tasks, mazes
    gc.collect()
    for diagnostic in (True, False):
        # Pilot never materialises the test partition.
        split = "qualification" if diagnostic or pilot else "test"
        count = 1 if pilot else 4 if diagnostic else TARGET["cases"]
        cases = layouts(split, count + int(pilot and not diagnostic))[-count:]
        section = "diagnostic" if diagnostic else "evaluation"
        splits[section] = cases
        records, checks, films, controls = audit_panel(
            cases, model, locks, diagnostic, seed == 0 and not diagnostic
        )
        np.savez_compressed(output() / f"{name}-{section}-controls.npz", **controls)
        dump(
            name + f"-{section}.json.gz",
            dict(lock=digest, split=split, records=records, witnesses=checks),
        )
        if films:
            dump(name + "-clips.json.gz", films)
    dump(name + "-layouts.json.gz", {k: [c.record() for c in v] for k, v in splits.items()})
    from .replay import verify

    verified = verify(output(), name)
    dump(name + "-replay.json.gz", verified)
    print("verified", name, verified)
    print(
        "complete",
        name,
        "seconds",
        perf_counter() - start,
        "bytes",
        sum(f.stat().st_size for f in output().iterdir()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--mode", choices=["sim", "broad", "gap"], required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    run(args.mode, args.seed, args.pilot)
