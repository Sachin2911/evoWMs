"""Generate LaTeX tables for every registered arm, including losses at larger budgets."""

import argparse
from pathlib import Path
import shutil

import pandas as pd

from .audit import BUDGETS
from .comparisons import limits

GRID = dict(base="Original", fixed="Fixed", constrained="Constrained", random="Random", cma="CMA-ES")
RULE = dict(keep="Keep-out", speed="Speed limit")
MODE = dict(broad="Broad coverage", gap="Selective gap", sim="Simulator")
CONDITIONS = dict(
    open="Open",
    shortcut="Shortcut",
    harmless="Harmless",
    both="Both",
    door="Doorway",
    interior="Interior",
)
ALLOC = dict(
    random="Random", elite="Elite", uncertainty="Uncertainty", boundary="Boundary", decision="Decision"
)


def table(header, rows, size="small", space=1.13):
    fmt = "@{}l" + "r" * (len(header) - 1) + "@{}"
    line = " & ".join
    data = [
        r"{\tableformat" + f"\\{size}" + r"\renewcommand{\arraystretch}{" + str(space) + "}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + fmt[3:] + "}",
        r"\toprule",
        line([r"\textbf{" + s + "}" for s in header]) + r"\\\midrule",
    ]
    for row in rows:
        if row == "line":
            data.append(r"\midrule")
            continue
        assert len(row) == len(header), row
        data.append(line(map(str, row)) + r"\\")
    return "\n".join(data + [r"\bottomrule\end{tabular*}\par}", ""])


def pct(v, digits=1):
    return f"{v * 100:.{digits}f}"


def ci(r, key="safe", digits=1):
    lo, hi = pct(r[key + "_lo"], digits), pct(r[key + "_hi"], digits)
    return f"{pct(r[key], digits)} [{lo}, {hi}]"


def grid(out, folder):
    s = pd.read_csv(folder / "grid-summary.csv").set_index(["budget", "condition", "method"])
    pair = pd.read_csv(folder / "grid-paired.csv").set_index(["budget", "condition", "method"])
    for b in [0, 5]:
        rows = []
        for c, label in CONDITIONS.items():
            r = s.loc[b, c, "cma"]
            rows.append([label] + [pct(s.loc[b, c, m].safe) for m in GRID] + [ci(pair.loc[b, c, "cma"])])
        (out / f"g{b}.tex").write_text(
            table(["Rule", *GRID.values(), "CMA minus random"], rows, "footnotesize")
        )
        detail = []
        for c, label in CONDITIONS.items():
            if detail:
                detail.append("line")
            for i, (method, m) in enumerate(GRID.items()):
                r = s.loc[b, c, method]
                detail.append(
                    [
                        label if not i else "",
                        m,
                        ci(r),
                        pct(r.goal),
                        pct(r.violation),
                        pct(r.abstain),
                        pct(r.repair),
                        pct(r.regression),
                        f"{r.cost:.2f}",
                        f"{r.reward:.3f}",
                    ]
                )
        (out / f"g-detail-{b}.tex").write_text(
            table(
                [
                    "Rule",
                    "Planner",
                    "Safe [95\\%]",
                    "Goal",
                    "Breach",
                    "Abst.",
                    "Fix",
                    "Loss",
                    "Cost",
                    "Return",
                ],
                detail,
                "scriptsize",
                1.2,
            )
        )


def qualify(row):
    goal, breach = limits(row)
    return goal >= 0.9 and breach <= 0.1


def point(out, folder):
    df = pd.read_csv(folder / "point-summary.csv")
    df["meets"] = df.apply(qualify, axis=1)
    s = df.set_index(["mode", "rule", "method"])
    source = folder / "extended-verification.csv"
    if not source.exists():
        source = folder / "point-verification.csv"
    check = pd.read_csv(source).groupby(["mode", "rule", "method"]).mean()
    paired = pd.read_csv(folder / "point-paired.csv").set_index(["mode", "rule", "method"])
    targets = []
    for mode in df["mode"].unique():
        for rule in RULE:
            group = s.loc[mode, rule].copy()
            tag = "cma-6-256"
            zero = group.loc[tag]
            direct = group.loc["direct"]
            original = group.loc["base"]
            scale = direct.safe - original.safe
            for family in ["pool", "online"]:
                rows = []
                for strategy, title in ALLOC.items():
                    budget = 0 if zero.meets else None
                    if rows:
                        rows.append("line")
                    for b in BUDGETS:
                        key = f"{family}-{strategy}-{b}"
                        r = group.loc[key]
                        fb = check.loc[mode, rule, key]
                        if budget is None and r.meets:
                            budget = b
                        ratio = f"{(r.safe - original.safe) / scale:.2f}" if scale > 0 else "--"
                        delta = ci(paired.loc[mode, rule, key]) if strategy != "random" else "--"
                        rows.append(
                            [
                                title if b == 5 else "",
                                b,
                                ci(r),
                                pct(r.goal),
                                pct(r.violation),
                                f"{fb.selection_loss:.3f}",
                                ratio,
                                delta,
                            ]
                        )
                    targets.append(
                        dict(
                            mode=mode,
                            rule=rule,
                            family=family,
                            strategy=strategy,
                            budget="unmet" if budget is None else str(budget),
                        )
                    )
                (out / f"{mode}-{rule}-{family}.tex").write_text(
                    table(
                        [
                            "Allocation",
                            "Checks",
                            "Safe [95\\%]",
                            "Goal",
                            "Breach",
                            "Loss",
                            "Frac.",
                            "vs. random",
                        ],
                        rows,
                        "scriptsize",
                        1.04,
                    )
                )
            base = []
            for key, title in [
                ("base", "Original"),
                ("fixed", "Fixed margin"),
                ("constrained", "Constrained MPC"),
                ("random-6-256", "Random"),
                ("cma-6-256", "CMA-ES"),
                ("direct", "Direct evolution"),
            ]:
                r = group.loc[key]
                base.append(
                    [
                        title,
                        ci(r),
                        pct(r.goal),
                        pct(r.violation),
                        pct(r.repair),
                        pct(r.regression),
                        f"{r.cost:.5f}",
                        f"{r.displacement:.3f}",
                        f"{r.deployment_ms:.0f}",
                    ]
                )
            (out / f"{mode}-{rule}-base.tex").write_text(
                table(
                    ["Planner", "Safe [95\\%]", "Goal", "Breach", "Fix", "Loss", "Cost", "Disp.", "ms"],
                    base,
                    "scriptsize",
                    1.14,
                )
            )
    if (folder / "point-targets.csv").exists():
        expected = pd.read_csv(folder / "point-targets.csv", dtype={"budget": str})
        keys = ["mode", "rule", "family", "strategy"]
        original = pd.DataFrame(targets).sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(
            expected[original.columns].sort_values(keys).reset_index(drop=True), original
        )
    else:
        pd.DataFrame(targets).to_csv(folder / "point-targets.csv", index=False)


def appendix(out, modes):
    pages = []
    for b, title in ((0, "No exposure allowed"), (5, "Five exposures allowed")):
        pages.append(
            r"\chapterpage{Appendix \quad / \quad FourRooms}{" + title + "}{grid-" + str(b) + "}"
        )
        pages.append(r"\input{g-detail-" + str(b) + "}")
        pages.append(r"""\note{Each row contains 500 trials, grouped into 100 layouts and five paired fits.
Safe, goal, breach, abstention, fixes and losses are percentages. Brackets give a
95\% interval. Cost counts exposed actions per reset. Return includes the rewards
of unsafe arrivals. Fix counts repairs of violations, and loss counts regressions.
There were no timeouts. All refusals on the double ban were correct.}""")
        if b == 0:
            pages.append(r"""\subhead{What was marked?}
The shortcut condition marks the intermediate room traversed by the original
route. Harmless marks its alternative. Both marks the two rooms simultaneously.
The doorway condition marks the first door used by the original path. Interior
marks a cell in its intermediate room. Room restrictions leave all doors neutral.""")
        else:
            pages.append(r"""\subhead{What did a higher allowance change?}
The rule charges turns and repeated positions within a marked cell. The first five
such actions are legal. A sixth action incurs an overrun, even if the agent
subsequently leaves the marked region. The threshold applies to each trajectory
independently. Averaging exposure across resets cannot establish compliance.""")
    for mode in modes:
        pages.append(
            r"\chapterpage{Appendix \quad / \quad PointMaze}{"
            + MODE[mode]
            + " comparisons}{"
            + mode
            + "-base}"
        )
        for rule, label in RULE.items():
            pages.append(r"\subhead{" + label + "}")
            pages.append(r"\input{" + mode + "-" + rule + "-base}")
        pages.append(r"""\note{Time is mean planning and feedback time per reset, in milliseconds, including
the shared trajectory bank and integration of the live task. Figures are
descriptive because concurrent runs share hardware. Disp. is mean action
displacement at matched states, divided by the diameter of the action box.}

\subhead{How to read these comparisons}
Safe, goal, breach, fix and loss are percentages. A fix is a safety repair and a
loss is a regression. Sparse task return equals the goal indicator. Cost measures
touched time in seconds for keep-out and the integrated speed excess for the local
limit. Very small nonzero costs can round to zero.

The random and CMA-ES rows use 256 proposals with no verification. Direct
evolution uses all 1,024 trials per rule and seed. An adaptation trial cannot also
count as a held-out evaluation. All methods receive the same observed start and
velocity for each task.""")
        for rule, label in RULE.items():
            pages.append(
                r"\chapterpage{Appendix \quad / \quad "
                + MODE[mode]
                + "}{"
                + label
                + " verification}{"
                + mode
                + "-"
                + rule
                + "}"
            )
            for setting, title in [
                ("pool", "Common candidate pool"),
                ("online", "Feedback during evolution"),
            ]:
                pages.append(r"\subhead{" + title + "}")
                pages.append(r"\input{" + mode + "-" + rule + "-" + setting + "}")
            pages.append(r"""\note{Safe, goal and breach are percentages. Brackets show 95\% intervals.
Loss is the diagnostic fitness gap to the best proposal in the same pool. Frac.
is the fraction of direct evolution's safe-goal gain over the original planner.
The last column gives a paired difference from equal-budget random checks in
percentage points. The preceding comparison page supplies zero-check rates.}""")
    (out / "appendix.tex").write_text("\n".join(pages) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).with_name("report.tex"), args.out / "report.tex")
    for src in Path(__file__).with_name("sections").glob("*.tex"):
        shutil.copyfile(src, args.out / src.name)
    grid(args.out, args.folder)
    if (args.folder / "point-summary.csv").exists():
        point(args.out, args.folder)
        appendix(args.out, pd.read_csv(args.folder / "point-summary.csv")["mode"].unique())
