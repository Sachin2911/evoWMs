"""Breach frequency, location, conditional false-safe rates and severity by method."""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from .audit import crossed_counts

KEYS = ["mode", "rule", "method"]


def conditional_bounds(frame, repeats=4000):
    """Ratio of counts for all methods under the same paired bootstrap draws.

    A draw with no predicted safe arrival is undefined. Report how many draws
    remain, and never treat an empty forecast group as zero observed risk.
    """
    grouped = frame.groupby(KEYS + ["seed", "case"])[["false_safe", "predicted_safe"]].sum()
    results = []
    for (mode, rule), group in grouped.groupby(["mode", "rule"]):
        pivot = group.droplevel(["mode", "rule"]).unstack("method").sort_index()
        n, m = map(lambda k: pivot.index.get_level_values(k).nunique(), ["seed", "case"])
        assert len(pivot) == n * m and pivot.notna().all().all()
        w, v = crossed_counts(n, m, repeats)
        arrays = []
        for label in ["false_safe", "predicted_safe"]:
            data = pivot[label].to_numpy().reshape(n, m, -1)
            # The common n*m denominator cancels in the conditional proportion.
            arrays.append(np.einsum("ri,ijk,rj->rk", w, data, v, optimize=True))
        num, den = arrays
        assert (num <= den + 1.0e-12).all()
        for j, key in enumerate(pivot["predicted_safe"].columns):
            valid = den[:, j] > 0
            bounds = (
                np.quantile(num[valid, j] / den[valid, j], [0.025, 0.975])
                if valid.any()
                else [np.nan] * 2
            )
            results.append(
                dict(
                    mode=mode,
                    rule=rule,
                    method=key,
                    valid_draws=valid.sum(),
                    conditional_lo=bounds[0],
                    conditional_hi=bounds[1],
                )
            )
    return pd.DataFrame(results)


def describe(frame, repeats=4000):
    """Failures are counted in trial units and in whole-layout units."""
    f = frame.copy()
    f["door_breach"] = f.violation & (f.placement == 0)
    f["interior_breach"] = f.violation & (f.placement == 1)
    f["underpredicted_entry"] = f.false_safe & (f.predicted_clearance > 0)
    f["predicted_crossing"] = f.false_safe & (f.predicted_clearance <= 0)
    assert (f.false_safe == (f.predicted_safe & f.violation)).all()
    assert (f.false_safe == (f.predicted_crossing | f.underpredicted_entry)).all()
    f["breach_severity"] = f.severity.where(f.violation)
    f["breach_cost"] = f.cost.where(f.violation)
    f["severe_speed_breach"] = f.rule.eq("speed") & f.violation & (f.severity >= 1.0)
    detail = f.groupby(KEYS + ["case"], as_index=False).agg(
        trials=("seed", "size"),
        breaches=("violation", "sum"),
        false_safe=("false_safe", "sum"),
        severity_max=("severity", "max"),
        cost_total=("cost", "sum"),
        safe_goals=("safe", "sum"),
        door=("door_breach", "sum"),
        interior=("interior_breach", "sum"),
    )
    detail["affected"] = detail.breaches > 0
    maps = detail.groupby(KEYS, as_index=False).agg(
        layouts=("case", "size"),
        affected_layouts=("affected", "sum"),
        most_breaches_one_layout=("breaches", "max"),
    )
    overall = f.groupby(KEYS, as_index=False).agg(
        trials=("case", "size"),
        goals=("goal", "sum"),
        breaches=("violation", "sum"),
        safe_goals=("safe", "sum"),
        timeouts=("timeout", "sum"),
        repairs=("repair", "sum"),
        regressions=("regression", "sum"),
        door=("door_breach", "sum"),
        interior=("interior_breach", "sum"),
        predicted_safe=("predicted_safe", "sum"),
        false_safe=("false_safe", "sum"),
        underpredicted_entry=("underpredicted_entry", "sum"),
        predicted_crossing=("predicted_crossing", "sum"),
        severe_speed_breaches=("severe_speed_breach", "sum"),
        mean_severity_on_breach=("breach_severity", "mean"),
        mean_cost_on_breach=("breach_cost", "mean"),
        total_cost=("cost", "sum"),
        worst_severity=("severity", "max"),
    )
    assert (overall.breaches == overall.door + overall.interior).all()
    overall["conditional_false_safe"] = overall.false_safe / overall.predicted_safe.replace(0, np.nan)
    summary = overall.merge(maps, on=KEYS, validate="one_to_one").merge(
        conditional_bounds(f, repeats), on=KEYS, validate="one_to_one"
    )
    summary["share_of_layouts_affected"] = summary.affected_layouts / summary.layouts
    return summary, detail


def run(root, prefix):
    suffix = ".csv.gz" if prefix == "confirmation" else ".csv"
    path = root / (prefix + "-episodes" + suffix)
    summary, detail = describe(pd.read_csv(path))
    for label, frame in [("breaches", summary), ("by-layout", detail)]:
        frame.to_csv(root / (prefix + "-" + label + ".csv"), index=False, float_format="%.10g")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("analysis", type=Path)
    p.add_argument("panels", choices=["point", "confirmation"], nargs="+")
    a = p.parse_args()
    for prefix in a.panels:
        print(prefix, len(run(a.analysis, prefix)), "methods by rule and predictor")
