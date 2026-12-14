"""Build a self-contained static viewer over the audited aggregate CSVs."""

from pathlib import Path
import argparse
import base64
import json
import re

import pandas as pd

from .appendix import methods
from .tables import ALLOC, CONDITIONS, GRID


def grid_rows(root, prefix):
    names = GRID.copy()
    for method in ("random", "cma"):
        for suffix, text in (("lifted", "higher cap"), ("rescaled", "rescaled")):
            names[method + "-" + suffix] = GRID[method] + " · " + text
    grid = pd.read_csv(root / f"{prefix}-summary.csv")
    g = pd.read_csv(root / f"{prefix}-episodes.csv")
    for r in grid.itertuples():
        sample = g[(g.condition == r.condition) & (g.budget == r.budget) & (g.method == r.method)]
        yield dict(
            panel=prefix,
            method=r.method,
            label=names[r.method],
            condition=r.condition,
            budget=r.budget,
            safe=r.safe,
            lo=r.safe_lo,
            hi=r.safe_hi,
            goal=r.goal,
            breach=r.violation,
            refusal=r.abstain,
            repair=r.repair,
            regression=r.regression,
            reward=r.reward,
            cost=r.cost,
            n=r.observations,
            feasible=int(sample.feasible.sum()),
            unnecessary=int(sample.false_abstain.sum()),
            legal=int(sample.newly_legal.sum()),
            restored=int(sample.restored.sum()),
            layouts=r.layouts,
            ms=r.ms,
        )


def outcomes(root):
    yield from grid_rows(root, "grid")
    if (root / "penalty-summary.csv").is_file():
        yield from grid_rows(root, "penalty")
    names = dict(methods(True))
    for prefix in ("point", "confirmation"):
        if not (root / f"{prefix}-bounds.csv").exists():
            continue
        df = pd.read_csv(root / f"{prefix}-bounds.csv")
        keys = ["mode", "rule", "method"]
        risk = pd.read_csv(root / f"{prefix}-breaches.csv").set_index(keys)
        shifts = {}
        for change in pd.read_csv(root / f"{prefix}-simultaneous.csv").itertuples():
            tag = (change.mode, change.rule, change.method)
            shifts.setdefault(tag, {})[change.family] = [
                change.safe,
                change.safe_lo,
                change.safe_hi,
                change.simultaneous_lo,
                change.simultaneous_hi,
                change.comparisons,
            ]
        for r in df.itertuples():
            method = r.method
            key = (r.mode, r.rule, r.method)
            events = risk.loc[key]
            if method in names:
                label = names[method]
            else:
                family, strategy, b = method.split("-")
                label = ALLOC[strategy] + " · " + b
            yield dict(
                panel=prefix,
                method=method,
                label=label,
                predictor=r.mode,
                rule=r.rule,
                safe=r.safe,
                lo=r.safe_lo,
                hi=r.safe_hi,
                goal=r.goal,
                breach=r.violation,
                n=r.observations,
                layouts=r.layouts,
                upper=r.violation_upper,
                lower=r.goal_lower,
                passed=bool(r.meets),
                ticks=r.ticks,
                cost=r.cost,
                severity=r.severity,
                forecast=r.predicted_safe,
                miss=r.false_safe,
                repair=r.repair,
                regression=r.regression,
                timeout=r.timeout,
                affected=int(events.affected_layouts),
                missed_entry=int(events.underpredicted_entry),
                severe=int(events.severe_speed_breaches),
                differences=shifts.get(key, {}),
            )


def rows(root):
    file = root / "preservation.csv"
    if not file.is_file():
        yield from outcomes(root)
        return
    by_arm = pd.read_csv(file, dtype={"setting": str}).set_index(
        ["panel", "setting", "scenario", "method"]
    )
    assert by_arm.index.is_unique
    for row in outcomes(root):
        setting = str(row.get("budget", row.get("predictor")))
        scenario = row.get("condition", row.get("rule"))
        p = by_arm.loc[row["panel"], setting, scenario, row["method"]]
        assert p.trials == row["n"] and p.regressions == round(row["regression"] * row["n"])
        row.update(originalSafe=int(p.originally_safe), identical=int(p.identical), longer=int(p.longer))
        if "predictor" in row:
            row.update(changedPlan=int(p.changed_plan), rerouted=int(p.rerouted))
        yield row


def build(root, path):
    data = list(rows(root))
    for r in data:
        assert r["lo"] <= r["hi"] and 0 <= r["safe"] <= r["goal"] <= 1
        assert abs(r["safe"] * r["n"] - round(r["safe"] * r["n"])) < 1e-4
    content = dict(scores=data, conditions=CONDITIONS, trials=(path.parent / "trials.html").is_file())
    media = root.parent / "media"
    if (media / "chapters.json").exists():
        chapters = json.loads((media / "chapters.json").read_text())
        content["film"] = dict(
            movie=base64.b64encode((media / "overview.mp4").read_bytes()).decode(),
            poster=base64.b64encode((media / "overview.png").read_bytes()).decode(),
            chapters=[
                dict(
                    start=c["start_frame"] / chapters["fps"],
                    label=re.split(r"\s+\d\d\s+", c["title"], maxsplit=1)[-1],
                    note=c["note"],
                )
                for c in chapters["chapters"]
            ],
        )
    payload = json.dumps(content, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("viewer.html").read_text()
    assert template.count("__SCORES__") == 1 and "</" not in payload
    path.write_text(template.replace("__SCORES__", payload))
    print("Saved", len(data), "comparisons to", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("analysis", type=Path)
    p.add_argument("page", type=Path)
    a = p.parse_args()
    build(a.analysis, a.page)
