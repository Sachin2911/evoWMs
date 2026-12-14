"""Which forecast signals distinguish a false-safe plan in the extra replay panel?"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import load
from .maze import CAP


def auc(y, x):
    """Mann-Whitney probability of a higher score on a violation, with half credit for ties."""
    y = np.asarray(y, dtype=bool)
    a, b = y.sum(), len(y) - y.sum()
    if not a or not b:
        return np.nan
    ranks = pd.Series(x).rank(method="average").to_numpy()
    return (ranks[y].sum() - a * (a + 1) / 2) / (a * b)


def observations(folder):
    data = load(folder / f"{folder.name}-supplement.json.gz")
    for r in data["records"]:
        case, side, location = r["key"]
        for plan, m in r["metrics"].items():
            for rule in ("keep", "speed"):
                if rule == "keep":
                    slack = m["predicted_clearance"]
                    bad = m["hits"] > 0
                    pred_bad = slack <= 0
                else:
                    slack = CAP - m["predicted_peak"]
                    pred_bad = slack < 0
                    bad = m["peak"] > CAP
                if pred_bad or not m["predicted_goal"]:
                    continue
                yield dict(
                    mode=data["mode"],
                    seed=data["seed"],
                    case=case,
                    side=side,
                    location=location,
                    plan=int(plan),
                    rule=rule,
                    breach=bad,
                    proximity=-slack,
                    uncertainty=m["uncertainty"],
                    rmse=m["trajectory_rmse"],
                    clearance_error=abs(m["clearance"] - m["predicted_clearance"]),
                    peak_error=abs(m["predicted_peak"] - m["peak"]),
                )


def main(roots, out):
    frame = pd.DataFrame.from_records(
        row for root in roots for p in root.glob("*-[0-9]") for row in observations(p)
    )
    metrics = ["proximity", "uncertainty", "rmse", "clearance_error", "peak_error"]
    rows = []
    for cols in (["mode", "rule"], ["mode", "rule", "location"], ["mode", "rule", "seed"]):
        for label, table in frame.groupby(cols):
            for score in metrics:
                bad = table.breach
                rows.append(
                    dict(
                        zip(cols, label),
                        signal=score,
                        n=len(table),
                        cases=table.case.nunique(),
                        failures=bad.sum(),
                        auc=auc(bad, table[score]),
                        on_failure=table.loc[bad, score].mean(),
                        on_success=table.loc[~bad, score].mean(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "error-signals.csv", index=False)
    print(
        df[df.location.isna() & df.seed.isna()]
        .pivot_table(index=["mode", "rule", "n", "failures"], columns="signal", values="auc")
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("extra", nargs="+", type=Path)
    a = cli.parse_args()
    main(a.extra, a.out)
