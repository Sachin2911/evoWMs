"""On resets that were already safe, compare commands, routes and travel time."""

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from .control import SIZE


PANELS = ("grid", "penalty", "point", "confirmation")


def paired(frame, panel):
    """Pair within each panel before subsetting. Keep zero-denominator conditions."""
    grid = panel in ("grid", "penalty")
    task = ["budget", "condition"] if grid else ["mode", "rule"]
    unit = ["case", "seed"] + ([] if grid else ["side", "placement"])
    fields = task + unit
    arm = task + ["method"]
    duration = "steps" if grid else "ticks"
    ref_cols = ["safe", duration] + ([] if grid else ["plan"])
    if panel == "point":
        ref_cols.append("state_hash")
    ref = frame[frame.method == "base"].set_index(fields)[ref_cols]
    assert not frame.duplicated(arm + unit).any()
    f = frame.join(ref, on=fields, rsuffix="_ref", validate="many_to_one")
    assert f.safe_ref.notna().all() and (f.regression == (f.safe_ref & ~f.safe)).all()
    if grid:
        changed = f.changed
    elif panel == "point":
        # check_controls verifies this equivalence against the original action tapes.
        changed = f.state_hash != f.state_hash_ref
    else:
        changed = f.changed_commands
    elapsed = f[duration] - f[duration + "_ref"]
    assert not (changed & (f.method == "base")).any()
    assert (changed | ((elapsed == 0) & (f.safe == f.safe_ref))).all()
    f["moved"] = f.safe_ref & changed
    f["different_map"] = f.case.where(f.moved)
    retained = f.safe_ref & f.safe
    f["extra"] = elapsed.where(retained, 0)
    f["slower"] = f.extra > 0
    f["faster"] = f.extra < 0
    measures = {}
    if not grid:
        f["new_plan"] = f.safe_ref & (f.plan != f.plan_ref)
        f["rerouted"] = f.safe_ref & (f.plan // SIZE != f.plan_ref // SIZE)
        assert not (f.moved & ~f.new_plan).any()
        measures = dict(changed_plan=("new_plan", "sum"), rerouted=("rerouted", "sum"))
    rows = f.groupby(arm, as_index=False).agg(
        trials=("case", "size"),
        originally_safe=("safe_ref", "sum"),
        regressions=("regression", "sum"),
        changed_commands=("moved", "sum"),
        affected_layouts=("different_map", "nunique"),
        longer=("slower", "sum"),
        shorter=("faster", "sum"),
        extra_steps=("extra", "sum"),
        **measures,
    )
    rows["identical"] = rows.originally_safe - rows.changed_commands
    rows["unit"] = "action" if grid else "10 ms tick"
    rows["setting"] = rows[task[0]].astype(str)
    rows["scenario"] = rows[task[1]]
    rows.insert(0, "panel", panel)
    return rows.drop(columns=task)


def summary(root):
    frames = []
    for label in PANELS:
        file = root / (label + "-episodes.csv" + (".gz" if label == "confirmation" else ""))
        columns = {
            "budget",
            "condition",
            "mode",
            "rule",
            "case",
            "side",
            "placement",
            "seed",
            "method",
            "regression",
            "safe",
            "changed",
            "changed_commands",
            "plan",
            "state_hash",
            "steps",
            "ticks",
        }
        frame = pd.read_csv(file, usecols=lambda column: column in columns)
        frames.append(paired(frame, label))
    data = pd.concat(frames, ignore_index=True)
    data[["changed_plan", "rerouted"]] = data[["changed_plan", "rerouted"]].astype("Int64")
    assert len(data) == 774
    return data


def run(root):
    summary(root).to_csv(root / "preservation.csv", index=False)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("root", type=Path)
    run(cli.parse_args().root)
