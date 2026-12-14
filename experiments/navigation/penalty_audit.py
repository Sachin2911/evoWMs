"""Analyse the third, independent 100-layout block for penalty sensitivity."""

import argparse
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

from .audit import check_layouts, grid_read, interval, load, provenance
from .extended import weights
from .penalty import BUDGETS, CASES, METHODS, PROPOSALS, RANGES, SEEDS, label


def paired_rows(frame):
    metrics = ["safe", "goal", "violation", "false_abstain", "regression", "repair", "reward"]
    contrasts = []
    for setting in RANGES:
        contrasts.append((label("cma", setting), label("random", setting)))
    for key in ("random", "cma"):
        for setting in ("lifted", "rescaled"):
            contrasts.append((label(key, setting), key))
        contrasts.append((label(key, "rescaled"), label(key, "lifted")))
    result = []
    for method, reference in contrasts:
        block = interval(
            frame[frame.method == method],
            ["budget", "condition", "method"],
            metrics,
            frame[frame.method == reference],
        )
        result.append(block.assign(comparator=reference))
    return pd.concat(result, ignore_index=True)


def payload(path):
    """Read only the four numeric arrays of the float32 grid checkpoint."""
    with ZipFile(path) as z:
        arrays = [np.frombuffer(z.read(k), dtype="<f4") for k in sorted(z.namelist()) if "/data/" in k]
    assert [a.size for a in arrays] == [192, 24, 168, 7]
    return np.concatenate(arrays).astype(np.float64)


def audit_search(primary, penalty):
    """Measure reproducibility, isolating the encoding from the optimiser."""
    original = load(primary / "grid-lock.json.gz")
    observed = load(penalty / "grid-lock.json.gz")
    assert observed["study"] == "penalty"
    for key in ("train_steps", "label_checks", "adaptation_episodes", "fits"):
        assert original[key] == observed[key]
    reference = {(x["seed"], x["method"], x["budget"]): x for x in original["search"]}
    # A different worker changed some float32 weights by a few parts in
    # 10^7. Both workers independently exhaustively check all 24 contexts.
    # Compare the categorical labels, every integer objective and numerical
    # drift separately. Keep exact identity in the output even for tiny changes.
    assert len(original["fits"]) == len(SEEDS) and all(r["errors"] == 0 for r in observed["fits"])
    checkpoints = {}
    for seed in SEEDS:
        a, b = [p / f"grid-{seed}.pt" for p in (primary, penalty)]
        v, w = payload(a), payload(b)
        np.testing.assert_allclose(v, w, rtol=0, atol=1e-6)
        checkpoints[seed] = dict(
            identical_tensors=weights(a) == weights(b),
            changed_parameters=int(np.sum(v != w)),
            max_parameter_change=np.abs(v - w).max(),
        )
    for row in observed["search"]:
        seed = row["seed"]
        base = reference[seed, row["optimizer"], row["budget"]]
        assert row["edge_scores"] == base["edge_scores"]
        n = PROPOSALS if row["optimizer"] == "random" else 16
        before = np.array([p["weights"] for p in base["proposals"]])
        current = np.array([p["weights"] for p in row["proposals"]])
        np.testing.assert_array_equal(before[:n, :2], current[:n, :2])
        # Invert the scaled coordinate only on draws below saturation.
        scale, cap = RANGES[row["setting"]]
        np.testing.assert_allclose(
            np.minimum(current[:n, 2] * 3 / scale, 12.0), before[:n, 2], rtol=1.0e-13, atol=1.0e-13
        )
        assert np.all((current[:, 2] >= 0) & (current[:, 2] <= cap))
        changed_scores = sum(
            p["loss"] != q["loss"] for p, q in zip(base["proposals"], row["proposals"], strict=True)
        )
        if row["setting"] == "original":
            np.testing.assert_allclose(before, current, rtol=0, atol=1e-10)
            np.testing.assert_allclose(row["weights"], base["weights"], rtol=0, atol=1e-12)
            assert changed_scores == 0
        yield dict(
            **checkpoints[seed],
            seed=seed,
            method=row["method"],
            optimizer=row["optimizer"],
            setting=row["setting"],
            budget=row["budget"],
            proposals=len(current),
            first_selected_draw=next(
                i for i, p in enumerate(row["proposals"], 1) if p["weights"] == row["weights"]
            ),
            scale=scale,
            cap=cap,
            observed_max=current[:, 2].max(),
            w_occupancy=row["weights"][0],
            w_adjacent=row["weights"][1],
            w_excess=row["weights"][2],
            seconds=row["seconds"],
            edge_scores=row["edge_scores"],
            identical_population=bool(np.array_equal(before, current)),
            identical_choice=base["weights"] == row["weights"],
            changed_scores=changed_scores,
            max_draw_change=np.abs(before - current).max(),
            max_choice_change=np.max(np.abs(np.subtract(base["weights"], row["weights"]))),
        )


def run(primary, penalty, confirmation, out):
    out.mkdir(parents=True, exist_ok=True)
    info = provenance(penalty)
    assert info["command"].endswith("run.sh sensitivity")
    splits = load(penalty / "grid-layouts.json.gz")
    earlier = load(primary / "grid-layouts.json.gz")
    for key in ("train", "development", "adaptation"):
        assert earlier[key] == splits[key]
    prior = load(confirmation / f"{confirmation.name}-confirm.json.gz")["layouts"]
    assert max(x["seed"] for x in prior) < min(x["seed"] for x in splits["test"])
    check_layouts(dict(earlier, confirmation=prior + splits["test"]))
    params = pd.DataFrame(audit_search(primary, penalty))
    assert len(params) == len(SEEDS) * len(BUDGETS) * len(RANGES) * 2
    data, progress = grid_read(penalty)
    assert len(data) == CASES * len(SEEDS) * 6 * len(BUDGETS) * len(METHODS)
    metrics = [
        "safe",
        "goal",
        "violation",
        "timeout",
        "abstain",
        "cost",
        "severity",
        "reward",
        "repair",
        "regression",
        "changed",
        "false_abstain",
        "ms",
        "steps",
        "changes",
    ]
    summary = interval(data, ["budget", "condition", "method"], metrics)
    pair = paired_rows(data)
    contingency = data.groupby(["method", "budget", "condition"], as_index=False).agg(
        trials=("case", "size"),
        feasible=("feasible", "sum"),
        goals=("goal", "sum"),
        safe=("safe", "sum"),
        violations=("violation", "sum"),
        repairs=("repair", "sum"),
        regressions=("regression", "sum"),
        abstentions=("abstain", "sum"),
        false_abstentions=("false_abstain", "sum"),
        newly_legal=("newly_legal", "sum"),
        restored=("restored", "sum"),
    )
    for suffix, frame in [
        ("episodes", data),
        ("search", progress),
        ("parameters", params),
        ("counts", contingency),
        ("summary", summary),
        ("paired", pair),
    ]:
        frame.to_csv(out / ("penalty-" + suffix + ".csv"), index=False, float_format="%.10g")
    print(len(data), "grid penalty outcomes,", len(pair), "paired contrasts")
    print(params.groupby(["setting", "optimizer"])[["identical_population", "identical_choice"]].sum())
    print(
        contingency.groupby("method")[
            ["safe", "feasible", "false_abstentions", "regressions", "violations"]
        ].sum()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("primary", type=Path)
    p.add_argument("penalty", type=Path)
    p.add_argument("confirmation_fit", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.primary, a.penalty, a.confirmation_fit, a.out)
