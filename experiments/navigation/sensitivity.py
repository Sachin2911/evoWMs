"""Post-primary sensitivity to the penalty encoding. All three arms use matched draws.

Recreate the qualified grid table, freeze all 5 x 2 x 3 x 2 searches before
materialising test cases, then replay all nine planners in MiniGrid.
"""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

from .common import dump, layouts
from .grid import Graph, collect, evaluate, qualify, search, train
from .penalty import RANGES, METHODS, OFFSET, CASES, SEEDS, BUDGETS, PROPOSALS, label


def fit(seed, training, verification, development, adaptation):
    torch.set_num_threads(1)
    model, size = train(training, seed)
    errors = sum(model[k] != v for k, v in verification.items())
    if errors:
        raise ValueError("grid transition failure")
    q = qualify(development, model)
    if q["reached"] < 0.95 * q["cases"]:
        raise ValueError("unqualified grid predictor")
    stats = dict(seed=seed, errors=errors, parameters=size, **q)
    graphs = [Graph(c, model) for c in adaptation]
    selected = {}
    logs = []
    for budget in BUDGETS:
        for variant in RANGES:
            population = None
            for method in ("random", "cma"):
                name = label(method, variant)
                row = search(graphs, budget, seed, method, PROPOSALS, setting=variant)
                row.update(method=name, setting=variant, optimizer=method)
                first = np.array([p["weights"] for p in row["proposals"][:16]])
                assert np.all(first[0] == 0)
                if population is not None:
                    np.testing.assert_array_equal(first, population)
                population = first
                logs.append(row)
                selected[name, budget] = row["weights"]
            print("searched", seed, budget, variant, flush=True)
    assert len(selected) == len(RANGES) * 2 * len(BUDGETS)
    return stats, model, selected, logs


def measure(cases, seed, model, selected, lock):
    torch.set_num_threads(1)
    rows = [row for c in cases for row in evaluate(c, model, selected, seed, methods=METHODS)]
    assert len(rows) == CASES * len(BUDGETS) * 6 * len(METHODS)
    dump(f"grid-results-{seed}.json.gz", dict(lock=lock, split="test", rows=rows))
    return len(rows)


def run():
    torch.set_num_threads(1)
    splits = {s: layouts(s, n) for s, n in (("train", 2), ("development", 100), ("adaptation", 16))}
    training, calls = collect(splits["train"])
    verification, check_calls = collect(splits["development"][:1])
    with ProcessPoolExecutor(max_workers=len(SEEDS), mp_context=get_context("spawn")) as pool:
        tasks = [
            pool.submit(fit, s, training, verification, splits["development"], splits["adaptation"])
            for s in SEEDS
        ]
        frozen = [p.result() for p in tasks]
        lock = dump(
            "grid-lock.json.gz",
            dict(
                pilot=False,
                study="penalty",
                ranges=RANGES,
                test_indices=[OFFSET, OFFSET + CASES],
                methods=METHODS,
                train_steps=calls,
                label_checks=check_calls,
                adaptation_episodes=0,
                fits=[r[0] for r in frozen],
                search=[log for result in frozen for log in result[3]],
            ),
        )
        print("locked", lock, flush=True)
        splits["test"] = layouts("test", OFFSET + CASES)[OFFSET:]
        dump("grid-layouts.json.gz", {k: [c.record() for c in v] for k, v in splits.items()})
        tasks = [
            pool.submit(measure, splits["test"], stats["seed"], model, selected, lock)
            for stats, model, selected, _ in frozen
        ]
        print("evaluated", sum(p.result() for p in tasks), "episodes", flush=True)


if __name__ == "__main__":
    run()
