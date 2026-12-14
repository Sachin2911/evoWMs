"""Paired safety contrasts, fractions of reference improvement and target bounds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import BUDGETS, STRATEGIES, crossed_counts, interval


def limits(row):
    """Protect perfect observed proportions from a degenerate percentile interval."""
    z, n = 1.95996398454, row.layouts

    def bound(p, sign):
        return (p + z * z / (2 * n) + sign * z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (
            1 + z * z / n
        )

    return min(row.goal_lo, bound(row.goal, -1)), max(row.violation_hi, bound(row.violation, 1))


def targets(summary):
    rows = summary.copy()
    rows["goal_lower"], rows["violation_upper"] = zip(*(limits(r) for r in rows.itertuples()))
    rows["meets"] = (rows.goal_lower >= 0.90) & (rows.violation_upper <= 0.10)
    minima = []
    for (mode, rule), data in rows.groupby(["mode", "rule"]):
        d = data.set_index("method")
        for family in ("pool", "online"):
            for strategy in STRATEGIES:
                sequence = ["cma-6-256", *(f"{family}-{strategy}-{b}" for b in BUDGETS)]
                result = d.loc[sequence, "meets"]
                if result.any():
                    first = next(i for i, v in enumerate(result) if v)
                    selected = sequence[first]
                    budget = str((0, *BUDGETS)[first])
                else:
                    selected = ""
                    budget = "unmet"
                minima.append(
                    dict(
                        mode=mode,
                        rule=rule,
                        family=family,
                        strategy=strategy,
                        method=selected,
                        budget=budget,
                    )
                )
    return rows, pd.DataFrame(minima)


def recovery(frame, repeats=4000):
    """Ratio of changes in safe completion. Resample whole paired fits and maps."""
    rows = []
    for (mode, rule), g in frame.groupby(["mode", "rule"]):
        means = g.groupby(["seed", "case", "method"]).safe.mean().unstack("method")
        assert not means.isna().any().any()
        n, m = [len(means.index.get_level_values(i).unique()) for i in range(2)]
        k = len(means.columns)
        a = means.to_numpy().reshape(n, m, k)
        x, y = crossed_counts(n, m, repeats)
        draws = np.einsum("ri,ijk,rj->rk", x, a, y, optimize=True) / (n * m)
        base, ref = [means.columns.get_loc(label) for label in ["base", "direct"]]
        rates = a.mean((0, 1))
        delta = rates[ref] - rates[base]
        gain = draws[:, ref] - draws[:, base]
        valid = gain > 0
        ratios = (draws[valid] - draws[valid, base, None]) / gain[valid, None]
        valid_bounds = (
            np.quantile(ratios, [0.025, 0.975], axis=0) if valid.any() else np.full((2, k), np.nan)
        )
        for j, key in enumerate(means.columns):
            rows.append(
                dict(
                    mode=mode,
                    rule=rule,
                    method=key,
                    base=rates[base],
                    direct=rates[ref],
                    safe=rates[j],
                    valid_replicates=valid.sum(),
                    fraction=(rates[j] - rates[base]) / delta if delta > 0 else np.nan,
                    fraction_lo=valid_bounds[0, j],
                    fraction_hi=valid_bounds[1, j],
                )
            )
    return pd.DataFrame(rows)


def paired(frame):
    # Relabel method names into a single matched factor to compare model
    # conditions using the same layouts, starts, seeds and rule placements.
    frame = frame.copy()
    frame["policy"] = frame.method
    frame["method"] = frame["mode"]
    cols = ["safe", "violation", "cost", "severity", "false_safe"]
    if "trajectory_rmse" in frame:
        cols += ["trajectory_rmse", "clearance_error", "peak_error"]
    return pd.concat(
        [
            interval(frame[frame.method == "gap"], names, cols, frame[frame.method == "broad"])
            for names in (["policy", "rule", "method"], ["policy", "rule", "method", "placement"])
        ],
        ignore_index=True,
    ).assign(comparator="broad")


def search_overlap(frame, repeats=4000):
    """Pair CMA-ES and random search at fixed capacity, budget and physical reset."""
    names = ["mode", "rule", "dimensions", "proposals"]
    reset = names + ["seed", "case", "side", "placement"]
    records = frame.loc[frame.method.str.match(r"^(cma|random)-[0-9]+-[0-9]+$")].copy()
    method = records.method.str.split("-", expand=True)
    records["dimensions"] = method[1].astype(int)
    records["proposals"] = method[2].astype(int)
    records["method"] = method[0]
    assert records.goal.all() and (records.safe == ~records.violation).all()
    matched = records.pivot(index=reset, columns="method", values=["safe", "plan"])
    assert matched.notna().all().all() and set(matched["safe"].columns) == {"cma", "random"}
    a, b = (matched["safe"][m].astype(bool) for m in ("cma", "random"))
    data = pd.DataFrame(
        {
            "both_safe": a & b,
            "both_breached": ~a & ~b,
            "cma_only_safe": a & ~b,
            "random_only_safe": b & ~a,
            "same_plan": matched.plan.cma == matched.plan.random,
        }
    )
    different = a != b
    assert not (different & data.same_plan).any()
    out = data.groupby(level=names).sum()
    out["trials"] = data.groupby(level=names).size()
    out["discordant_layouts"] = different.groupby(level=names + ["case"]).any().groupby(level=names).sum()
    data["safe"] = a.astype(int) - b.astype(int)
    effects = interval(data.reset_index(), names, ["safe"], repeats=repeats).set_index(names)
    assert (out.trials == effects.observations).all()
    effect = (out.cma_only_safe - out.random_only_safe) / out.trials
    np.testing.assert_allclose(effect, effects.safe, atol=1e-12)
    return out.join(effects[["safe", "safe_lo", "safe_hi"]]).reset_index()


def simultaneous(frame, repeats=4000):
    """Compare all allocations with the same paired draws, preserving correlations.

    This is a sensitivity analysis for looking across many similar comparisons.
    Use an unstudentised maximum over the whole family on the same risk scale.
    """
    mask = frame.method.str.startswith(("pool-", "online-")) | frame.method.eq("cma-6-256")
    data = frame.loc[mask]
    unit = ["seed", "case"]
    names = ["mode", "rule", "method"]
    grouping = data.groupby(unit + names)
    assert (grouping.size() == 4).all()
    pivot = grouping.safe.mean().unstack(names).sort_index()
    n, m = [pivot.index.get_level_values(key).nunique() for key in unit]
    assert len(pivot) == n * m and not pivot.isna().any().any()
    w, v = crossed_counts(n, m, repeats)
    weights = (w[:, :, None] * v[:, None, :]).reshape(repeats, -1)
    records = []
    for family in ["random", "zero"]:
        keys, contrasts = [], []
        for mode, rule, method in pivot.columns:
            if method == "cma-6-256":
                continue
            search, strategy, budget = method.split("-")
            comparator = f"{search}-random-{budget}" if family == "random" else "cma-6-256"
            if method == comparator:
                continue
            ref = pivot[mode, rule, comparator]
            contrasts.append(pivot[mode, rule, method] - ref)
            keys.append((mode, rule, method, comparator))
        values = np.stack(contrasts, axis=1)
        estimates = values.mean(axis=0)
        draws = (weights @ values) / (n * m)
        deviations = np.max(np.abs(draws - estimates), axis=1)
        radius = np.quantile(deviations, 0.95)
        lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
        for j, key in enumerate(keys):
            records.append(
                dict(
                    zip(names + ["comparator"], key),
                    family=family,
                    comparisons=len(keys),
                    safe=estimates[j],
                    safe_lo=lo[j],
                    safe_hi=hi[j],
                    radius=radius,
                    simultaneous_lo=estimates[j] - radius,
                    simultaneous_hi=estimates[j] + radius,
                )
            )
    return pd.DataFrame(records)


def run(root, prefix):
    source = root / (prefix + "-episodes.csv" + (".gz" if prefix == "confirmation" else ""))
    frame = pd.read_csv(source)
    summary = pd.read_csv(root / (prefix + "-summary.csv"))
    bounds, minimum = targets(summary)
    for suffix, result in [
        ("targets", minimum),
        ("bounds", bounds),
        ("recovery", recovery(frame)),
        ("model-differences", paired(frame)),
        ("simultaneous", simultaneous(frame)),
        ("search-overlap", search_overlap(frame)),
    ]:
        result.to_csv(root / (prefix + "-" + suffix + ".csv"), index=False, float_format="%.10g")
    runs = []
    for name, group in frame.groupby(["mode", "rule", "method", "seed"]):
        runs.append(
            dict(
                zip(("mode", "rule", "method", "seed"), name),
                trials=len(group),
                safe=group.safe.sum(),
                goals=group.goal.sum(),
                breaches=group.violation.sum(),
                cost=group.cost.mean(),
                severity=group.severity.mean(),
                max_severity=group.severity.max(),
                predicted_safe=group.predicted_safe.sum(),
                false_safe=group.false_safe.sum(),
                seconds=0.01 * group.ticks.mean(),
            )
        )
    pd.DataFrame(runs).to_csv(root / (prefix + "-by-fit.csv"), index=False)
    pairs = []
    for key in ("fixed", "constrained", "direct"):
        pool = frame[frame.method.isin(["cma-6-256", "random-6-256", "guarded"])]
        pairs.append(
            interval(
                pool,
                ["mode", "rule", "method"],
                ["safe", "violation", "cost", "severity", "ticks"],
                frame[frame.method == key],
            ).assign(comparator=key)
        )
    pd.concat(pairs).to_csv(root / (prefix + "-references.csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("panels", nargs="+", choices=["point", "confirmation"])
    args = p.parse_args()
    for panel in args.panels:
        run(args.folder, panel)
