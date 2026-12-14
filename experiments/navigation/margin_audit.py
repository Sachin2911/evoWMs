"""Retrospective deletion of each buffer using the same recorded speed forecasts.

The two intermediate settings were added after inspecting the second panel.
Check both endpoints against recorded constrained and two-margin selections.
No parameters are fitted and no new interactions are made.
"""

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from .audit import interval, load
from .confirm import DISTANCE_MARGIN, SPEED_MARGIN
from .maze import CAP, DT

KEY = ["mode", "seed", "case", "side", "placement"]
BUFFERS = {
    "constrained": (0.0, 0.0),
    "distance": (DISTANCE_MARGIN, 0.0),
    "speed": (0.0, SPEED_MARGIN),
    "guarded": (DISTANCE_MARGIN, SPEED_MARGIN),
}


def select(forecasts, distance, buffer, fallback):
    """Choose the fastest eligible forecast. Equal times favour the smaller plan ID."""
    valid = []
    for plan, (arrival, steps, clearance, peak) in forecasts.items():
        allowed = clearance >= distance if clearance > 0 else peak <= CAP - buffer
        if arrival and allowed:
            valid.append((steps, plan))
    return (min(valid)[1], False) if valid else (fallback, True)


def comparisons(roots, observed):
    constrained = observed[observed.method == "constrained"].set_index(KEY).plan.to_dict()
    for path in sorted(root for folder in roots for root in folder.glob("*-[0-9]")):
        mode, index = path.name.split("-")
        seeds = range(5) if mode == "sim" else [int(index)]
        raw = load(path / (path.name + "-confirm.json.gz"))
        for row in raw["records"]:
            plans = row["metrics"]
            forecasts = {
                int(p): (
                    m["predicted_goal"],
                    m["predicted_steps"],
                    m["predicted_clearance"],
                    m["predicted_peak"],
                )
                for p, m in plans.items()
            }
            for seed in seeds:
                unit = (mode, seed, *row["key"])
                for name, (clearance, buffer) in BUFFERS.items():
                    plan, fallback = select(forecasts, clearance, buffer, constrained[unit])
                    measured = plans[str(plan)]
                    breach = measured["peak"] > CAP
                    miss = measured["predicted_clearance"] > 0
                    yield dict(
                        zip(KEY, unit),
                        method=name,
                        plan=plan,
                        fallback=fallback,
                        safe=measured["goal"] and not breach,
                        goal=measured["goal"],
                        violation=breach,
                        missed_entry=miss and breach,
                        forecast_crossing=not miss and breach,
                        severe=measured["peak"] >= CAP + 1.0,
                        crossing=measured["hits"] > 0,
                        ticks=measured["ticks"],
                        seconds=measured["ticks"] * DT,
                        cost=measured["speed_cost"],
                    )


def run(folders, analysis):
    observed = pd.read_csv(
        analysis / "confirmation-episodes.csv.gz",
        usecols=KEY + ["rule", "method", "plan", "safe", "ticks", "violation"],
    )
    observed = observed[observed.rule.eq("speed") & observed.method.isin(["constrained", "guarded"])]
    df = pd.DataFrame(comparisons(folders, observed))
    index = KEY + ["method"]
    assert not df.duplicated(index).any() and len(df) == 2 * len(observed)
    fields = ["plan", "safe", "ticks", "violation"]
    endpoints = df[df.method.isin(observed.method.unique())]
    pd.testing.assert_frame_equal(
        endpoints.set_index(index)[fields].sort_index(), observed.set_index(index)[fields].sort_index()
    )
    counts = df.groupby(["mode", "method"], as_index=False).agg(
        trials=("plan", "size"),
        breaches=("violation", "sum"),
        missed_entry=("missed_entry", "sum"),
        forecast_crossing=("forecast_crossing", "sum"),
        severe=("severe", "sum"),
        fallback=("fallback", "sum"),
        crossings=("crossing", "sum"),
        goals=("goal", "sum"),
        seconds=("seconds", "mean"),
        cost=("cost", "mean"),
    )
    assert (counts.breaches == counts.missed_entry + counts.forecast_crossing).all()
    metrics = ["safe", "seconds", "cost", "severe"]
    paired = pd.concat(
        [
            interval(df[df.method != ref], ["mode", "method"], metrics, df[df.method == ref]).assign(
                comparator=ref
            )
            for ref in ["constrained", "guarded"]
        ],
        ignore_index=True,
    )
    counts.to_csv(analysis / "margin-ablation.csv", index=False, float_format="%.10g")
    paired.to_csv(analysis / "margin-paired.csv", index=False, float_format="%.10g")
    df.to_csv(
        analysis / "margin-episodes.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    print("Two endpoints reproduced exactly. Retrospective buffer comparison")
    print(counts.to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("analysis", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    run(args.folders, args.analysis)
