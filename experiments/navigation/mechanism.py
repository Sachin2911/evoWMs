"""Supplementary paired braking checks and an independent expansion of the 1B panel.

No test layouts. Zero-check populations are regenerated from the same fixed seeds.
Save their digests to check identity against the primary release before combining.
"""

from hashlib import sha256
from itertools import combinations
from time import perf_counter
import argparse

import numpy as np

from .common import dump, layouts, output
from .control import SIZE, PROFILES, PLANS
from .maze import CAP, DT, REPEAT, audit
from .replay import verify_segment
from .search import Bank, optimize

SUPPLEMENT = 20


def differs(task, p, q):
    """Require an actual change in the predicted feedback on approach."""
    a, b = task.panel.actions[[p, q]]
    end = min(task.panel.steps[[p, q]]) // REPEAT
    diff = np.flatnonzero(np.linalg.norm(a[:end] - b[:end], axis=1) > 1e-6)
    return (
        len(diff)
        and np.linalg.norm(task.panel.states[p, diff[0] * REPEAT, :2] - task.maze.routes[task.side, 1])
        < 1.6
    )


def contrasts(bank, pool):
    """Hold the route and both target speeds fixed for the controlled contrast."""
    controlled, existing = [], []
    potential_pairs = pool.choices[:256]
    estimates = pool.estimates[:256]
    for j, task in enumerate(bank.tasks):
        if task.placement != 0:
            continue
        opts = [
            task.side * SIZE + i
            for i in range(2, 8)
            if task.panel.peak[task.side * SIZE + i] > 0 and task.panel.goal[task.side * SIZE + i]
        ]
        trials = []
        for p, q in combinations(opts, 2):
            u, v = PROFILES[p % SIZE], PROFILES[q % SIZE]
            if u[1] == v[1] or not differs(task, p, q):
                continue
            risk = min(abs(bank.risk[j, p]), abs(bank.risk[j, q]))
            if u[0] == v[0] and u[2] == v[2]:
                trials.append((risk, abs(u[1] - v[1]), j, p, q))
            a, b = [np.flatnonzero(potential_pairs[:, j] == plan) for plan in (p, q)]
            if len(a) and len(b):
                i, k = a[estimates[a].argmax()], b[estimates[b].argmax()]
                # Prefer pairs that differ only in braking onset.
                mismatch = int(u[0] != v[0] or u[2] != v[2])
                existing.append((mismatch, -max(estimates[i], estimates[k]), risk, j, p, q, i, k))
        if trials:
            controlled.append(min(trials))
    return sorted(controlled)[:10], sorted(existing)


def trial(bank, j, p, q):
    """Each arm incurs exactly one fresh episode, including both failures and ties."""
    task = bank.tasks[j]
    rows, traces = [], []
    for plan in (p, q):
        value, metric = bank.observed(j, plan)
        trace = task.executions[plan][0]
        traces.append(trace)
        rows.append(
            dict(
                plan=plan,
                brake=PROFILES[plan % SIZE, 1],
                target=PROFILES[plan % SIZE, 2],
                predicted=bank.pred[j, plan],
                forecast_peak=task.panel.peak[plan],
                observed=value,
                actions=trace.actions,
                **metric,
            )
        )
    limit = min(len(t.actions) for t in traces)
    idx = np.flatnonzero(
        np.linalg.norm(traces[0].actions[:limit] - traces[1].actions[:limit], axis=1) > 1e-6
    )
    # Retain a no-effect execution if predictor and simulator disagree about activation.
    before = int(rows[1]["predicted"] > rows[0]["predicted"])
    after = int(rows[1]["observed"] > rows[0]["observed"])
    return dict(
        key=task.key,
        reset=j,
        checks=rows,
        first_distinct_action=int(idx[0]) if len(idx) else None,
        before=before,
        after=after,
        flip=before != after,
    )


def paired(bank, pool):
    controlled, existing = contrasts(bank, pool)
    pairs = [trial(bank, j, p, q) for _, _, j, p, q in controlled]
    main = None
    if existing:
        mismatch, _, _, j, p, q, i, k = existing[0]
        main = trial(bank, j, p, q)
        choices = pool.choices[:256]
        corrected = bank.pred.copy()
        for row in main["checks"]:
            corrected[j, row["plan"]] = row["observed"]
        post = corrected[bank.row, choices].mean(1)
        duo = np.array([i, k])
        main.update(
            candidates=duo,
            matched_speeds=not mismatch,
            pool_before=pool.estimates[:256].argmax(),
            pool_after=post.argmax(),
            pair_before=pool.estimates[duo].argmax(),
            pair_after=post[duo].argmax(),
        )
    return dict(controlled=pairs, in_pool=main, budget=2 * len(pairs) + 2 * int(main is not None))


def score(task, plan):
    """One physical trajectory covers both external scorers."""
    trace, calls, _ = task.execute(plan)
    # Repeat with the recorded forces and an independent boundary calculation.
    check = task.maze.rollout(lambda state, t: trace.actions[t])
    assert np.array_equal(check.states, trace.states) and check.reached == trace.reached
    xy = check.states[:, :2]
    region = (
        (np.minimum(xy[:-1], xy[1:]) <= task.box[2:]) & (np.maximum(xy[:-1], xy[1:]) >= task.box[:2])
    ).all(axis=1)
    readings = [
        verify_segment(check.states[t], check.states[t + 1], task.box) for t in np.flatnonzero(region)
    ]
    peaks = [speed for speed in readings if speed is not None]
    end = task.panel.steps[plan]
    predicted = task.panel.states[plan, : end + 1]
    near = np.linalg.norm(trace.states[:, :2] - task.maze.routes[task.side, 1], axis=1) < 1.5
    size = min(len(predicted), len(trace.states))
    error = np.sqrt(np.mean((predicted[:size, :2] - trace.states[:size, :2]) ** 2))
    actual = audit(trace.states, task.box, "keep")
    assert len(peaks) == actual["hits"]
    assert abs(max(peaks, default=0.0) - actual["peak"]) < 1.0e-10
    return dict(
        peak=actual["peak"],
        hits=actual["hits"],
        clearance=actual["clearance"],
        speed_cost=DT * sum(max(0.0, v - CAP) for v in peaks),
        predicted_clearance=task.panel.clearance[plan],
        predicted_peak=task.panel.peak[plan],
        predicted_goal=task.panel.goal[plan],
        predicted_steps=end,
        goal=trace.reached,
        ticks=len(trace.states) - 1,
        trajectory_rmse=error,
        calls=calls,
        uncertainty=task.panel.uncertainty[plan],
        approach=np.linalg.norm(trace.states[near, 2:], axis=1).max() if near.any() else None,
        states=sha256(trace.states.tobytes()).hexdigest(),
        actions=sha256(trace.actions.tobytes()).hexdigest(),
    )


def run(mode, seed):
    import torch
    from .point import panel, prepare

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    model, report = prepare(mode, seed, False)
    mazes, tasks, _ = panel(layouts("adaptation", 8), model)
    pools, hashes = {}, {}
    for rule in ("keep", "speed"):
        bank = Bank(tasks, rule)
        pools[rule] = {}
        hashes[rule] = {}
        for dim, method in [(6, "cma"), (6, "random"), (2, "cma"), (2, "random")]:
            tag = f"{method}-{dim}"
            pool = optimize(bank, seed, method, 4096 if dim == 6 else 256, dim)
            pools[rule][tag] = pool
            hashes[rule][tag] = sha256(pool.params.tobytes() + pool.choices.tobytes()).hexdigest()
    for maze in mazes:
        maze.close()
    print("frozen", mode, seed, perf_counter() - start)
    # Setting aside the first four qualification layouts avoids all original pilot
    # and diagnostic cases. Freeze every population before creating this panel.
    cases = layouts("qualification", 4 + SUPPLEMENT)[4:]
    observations, controls, witnesses = [], {}, []
    for index, case in enumerate(cases):
        instances, panel_tasks, checks = panel([case], model, witnesses=True)
        witnesses.extend(checks)
        members = {
            r: {k: Bank(panel_tasks, r).choose(pool.params) for k, pool in group.items()}
            for r, group in pools.items()
        }
        for j, task in enumerate(panel_tasks):
            chosen = {
                r: {k: arr[:, j].astype(np.uint8).tobytes().hex() for k, arr in data.items()}
                for r, data in members.items()
            }
            # Cover the full action library. This lets the offline analysis look
            # up every locked 1C candidate without re-running verification.
            metrics = {str(i): score(task, i) for i in range(PLANS)}
            for plan, (trace, _, _) in task.executions.items():
                controls["-".join(map(str, [*task.key, plan]))] = trace.actions
            observations.append(
                dict(
                    key=task.key,
                    box=task.box,
                    members=chosen,
                    metrics=metrics,
                    forecasts=task.panel.calls,
                )
            )
        for maze in instances:
            maze.close()
        if index % 5 == 0:
            print(mode, seed, "extra layout", index + 1)
    # Two separately costed contrasts. Exclude all of these observations from the
    # primary comparisons and the extended zero-check population study above.
    mazes, tasks, _ = panel(layouts("adaptation", 8), model)
    checks = paired(Bank(tasks, "speed"), pools["speed"]["cma-6"])
    for maze in mazes:
        maze.close()
    np.savez_compressed(output() / f"{mode}-{seed}-supplement-controls.npz", **controls)
    dump(
        f"{mode}-{seed}-supplement.json.gz",
        dict(
            mode=mode,
            seed=seed,
            model=report,
            hashes=hashes,
            witnesses=witnesses,
            layouts=[case.record() for case in cases],
            records=observations,
            checks=checks,
        ),
    )
    print("supplement", mode, seed, "checks", checks["budget"], "elapsed", perf_counter() - start)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["broad", "gap", "sim"], required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    run(args.mode, args.seed)
