"""Proposal-budget and independent panel tables too detailed for the overview."""

from pathlib import Path
import argparse

import pandas as pd

from .audit import CHECKPOINTS, BUDGETS
from . import ledger
from .tables import table, RULE, MODE, ALLOC, ci


def methods(include_guard=False):
    pairs = [("base", "Original"), ("fixed", "Fixed margin"), ("constrained", "Constrained MPC")]
    if include_guard:
        pairs.append(("guarded", "Two margins"))
    pairs.append(("direct", "Direct evolution"))
    for dim in (6, 2):
        for method, label in (("cma", "CMA-ES"), ("random", "Random")):
            for n in CHECKPOINTS if dim == 6 else CHECKPOINTS[:3]:
                pairs.append((f"{method}-{dim}-{n}", f"{label} {dim}D, {n:,}"))
    return pairs


def search(root):
    tabledata = pd.read_csv(root / "point-summary.csv").set_index(["mode", "rule", "method"])
    pages = []
    for rule, label in RULE.items():
        pages.append(
            r"\chapterpage{Appendix \quad / \quad Proposal budgets}{"
            + label
            + " search on 40 layouts}{search-"
            + rule
            + "}"
        )
        rows = []
        for key, name in methods():
            if key in ("cma-6-16", "random-6-16", "cma-2-16", "random-2-16"):
                rows.append("line")
            rows.append([name] + [ci(tabledata.loc[mode, rule, key]) for mode in MODE])
        pages.append(
            table(["Planner", "Broad coverage", "Selective gap", "Simulator"], rows, "footnotesize", 1.19)
        )
        pages.append(r"""\note{Each entry is the percentage of safe arrivals followed by a pointwise
95\% interval over fits and layouts. All 800 episodes in every row reached the
goal. Subtract the safe rate from 100\% to obtain the violation rate. The
number after the adapter dimension is the number of proposals evaluated.}

\subhead{Budget matching}
The six-dimensional adapter has five nested checkpoints. Its two-dimensional
counterpart stops at 256 proposals. The first population includes the original
planner and is shared by random search and CMA-ES within each dimension.
The same candidate may win several checkpoints.

For each rule the search selects one adapter per method and budget using
only the adaptation layouts. The held-out columns evaluate those choices.
The direct reference spends 1,024 physical trials for 32 proposals. The other
search rows spend zero verification trials.""")
    return pages


def verification(root):
    data = pd.read_csv(root / "confirmation-bounds.csv").set_index(["mode", "rule", "method"])
    pages = []
    for rule, label in RULE.items():
        pages.append(
            r"\chapterpage{Appendix \quad / \quad Independent panel}{"
            + label
            + " search on 100 new layouts}{conf-"
            + rule
            + "}"
        )
        rows = []
        for key, name in methods(True):
            if key in ("cma-6-16", "random-6-16", "cma-2-16", "random-2-16"):
                rows.append("line")
            rows.append([name] + [ci(data.loc[mode, rule, key], digits=2) for mode in MODE])
        pages.append(
            table(["Planner", "Broad coverage", "Selective gap", "Simulator"], rows, "footnotesize", 1.15)
        )
        pages.append(r"""\note{Safe arrival percentages and paired-design pointwise 95\% intervals.
Each cell covers five fits and four placements on each of 100 layouts, giving
2,000 outcomes. The new volume of data is entirely for evaluation.}

\subhead{Original selectors, new observations}
We applied the original candidate parameters to the stored forecasts, using
only their predicted features to select a controller. The simulated outcome
of the chosen controller then supplied the score. Every command sequence
was checked by replay. One simulator panel suffices to score all five
optimiser seeds because its forecasts and executions contain no fitted weights.

Two margins is the sole follow-up method. Its rule was specified after the
40-layout study and before the new layouts were evaluated. The corresponding
primary row is absent by design.""")
        pages.append(
            r"\chapterpage{Appendix \quad / \quad Independent panel}{"
            + label
            + " checks on 100 new layouts}{conf-checks-"
            + rule
            + "}"
        )
        for family, name in [("pool", "Common candidate pool"), ("online", "Feedback during evolution")]:
            rows = []
            for k, title in ALLOC.items():
                if rows:
                    rows.append("line")
                for b in BUDGETS:
                    key = f"{family}-{k}-{b}"
                    row = [title if b == 5 else "", b]
                    for mode in MODE:
                        r = data.loc[mode, rule, key]
                        row.extend([ci(r, digits=2), f"{100 * r.violation_upper:.2f}"])
                    rows.append(row)
            pages.append(r"\subhead{" + name + "}")
            pages.append(
                table(
                    ["Allocation", "Checks", "Broad", "U", "Gap", "U", "Simulator", "U"],
                    rows,
                    "scriptsize",
                    1.04,
                )
            )
        pages.append(r"""\note{Percent safe with 95\% bootstrap intervals. U is the upper violation
bound in percent after applying the Wilson safeguard for 100 independent layouts.
The preceding search table gives the zero-check result under CMA-ES 6D, 256.
Every cell uses the original frozen selection for the given budget.}""")
    return pages


def followup(root, out):
    bounds = pd.read_csv(root / "confirmation-bounds.csv").set_index(["mode", "rule", "method"])
    risks = pd.read_csv(root / "confirmation-breaches.csv").set_index(["mode", "rule", "method"])
    shifts = pd.read_csv(root / "confirmation-transitions.csv").set_index(["mode", "rule", "reference"])
    contrasts = pd.read_csv(root / "confirmation-guard.csv").set_index(
        ["mode", "rule", "method", "comparator"]
    )
    rows = []
    for rule, title in RULE.items():
        if rows:
            rows.append("line")
        for j, (key, predictor) in enumerate(MODE.items()):
            r = risks.loc[key, rule, "cma-6-256"]
            m = bounds.loc[key, rule, "cma-6-256"]
            assert m.observations == r.trials == 2000
            rows.append(
                [
                    title if not j else "",
                    predictor,
                    int(r.breaches),
                    int(r.affected_layouts),
                    int(r.repairs),
                    int(r.regressions),
                    ci(m, digits=2),
                    f"{100 * m.violation_upper:.2f}",
                ]
            )
    (out / "new-panel.tex").write_text(
        table(
            ["Rule", "Predictor", "Breaches", "Maps", "Fix", "Loss", "Safe [95\\%]", "Upper"],
            rows,
            "footnotesize",
            1.19,
        )
    )
    rows = []
    for rule, title in RULE.items():
        if rows:
            rows.append("line")
        for j, (mode, name) in enumerate(MODE.items()):
            row = [title if not j else "", name]
            for key in ("fixed", "constrained", "cma-6-256", "guarded"):
                cell = risks.loc[mode, rule, key]
                row.append(f"{int(cell.breaches)} / {int(cell.affected_layouts)}")
            rows.append(row)
    (out / "guard-counts.tex").write_text(
        table(["Rule", "Predictor", "Fixed", "Constrained", "CMA-ES", "Two margins"], rows, "small", 1.21)
    )
    rows = []
    for mode, name in MODE.items():
        if rows:
            rows.append("line")
        for j, (key, title) in enumerate(
            [("fixed", "Fixed"), ("constrained", "Constrained"), ("cma-6-256", "CMA-ES")]
        ):
            delta = contrasts.loc[mode, "speed", "guarded", key]
            change = shifts.loc[mode, "speed", key]
            assert abs(change.delta_safe - delta.safe) < 1.0e-10
            assert abs(change.added_seconds - delta.ticks / 100) < 1.0e-10
            rows.append(
                [
                    name if not j else "",
                    title,
                    ci(delta, digits=2),
                    int(change.other_route),
                    int(change.repair),
                    int(change.lost),
                    f"{change.added_seconds:+.3f}",
                ]
            )
    (out / "guard-paired.tex").write_text(
        table(
            ["Predictor", "Reference", "Gain [95\\%]", "Rerouted", "Fix", "Loss", "Time, s"],
            rows,
            "footnotesize",
            1.17,
        )
    )


def paired_search(root, out):
    """Distinguish equal rates from equal decisions in the matched search comparison."""
    rows = []
    for panel, maps in [("point", 40), ("confirmation", 100)]:
        data = pd.read_csv(root / (panel + "-search-overlap.csv"))
        chosen = data[(data.dimensions == 6) & (data.proposals == 256)].set_index(["rule", "mode"])
        for rule, task in RULE.items():
            if rows:
                rows.append("line")
            for j, (mode, name) in enumerate([("broad", "Broad"), ("gap", "Gap"), ("sim", "Simulator")]):
                r = chosen.loc[rule, mode]
                assert r.trials == 20 * maps
                rows.append(
                    [
                        maps if not j else "",
                        task if not j else "",
                        name,
                        int(r.both_breached),
                        int(r.cma_only_safe),
                        int(r.random_only_safe),
                        int(r.discordant_layouts),
                        ci(r, digits=2),
                    ]
                )
    (out / "search-overlap.tex").write_text(
        table(
            ["Maps", "Rule", "Model", "Both fail", "CMA", "Rand.", "Diff.", "Gain [95\\%]"],
            rows,
            "footnotesize",
            1.16,
        )
    )


def margins(root, out):
    data = pd.read_csv(root / "margin-ablation.csv").set_index(["mode", "method"])
    pairs = pd.read_csv(root / "margin-paired.csv").set_index(["mode", "method", "comparator"])
    methods = [
        ("constrained", "None"),
        ("distance", "Clearance"),
        ("speed", "Speed"),
        ("guarded", "Both"),
    ]
    rows = []
    for k, model in MODE.items():
        if rows:
            rows.append("line")
        for i, (m, title) in enumerate(methods):
            r = data.loc[k, m]
            assert r.trials == 2000
            rows.append(
                [
                    model if not i else "",
                    title,
                    int(r.missed_entry),
                    int(r.forecast_crossing),
                    int(r.severe),
                    int(r.crossings),
                    f"{r.seconds:.3f}",
                    ci(pairs.loc[k, m, "constrained"], digits=2) if i else "---",
                ]
            )
    (out / "margin-contrast.tex").write_text(
        table(
            ["Predictor", "Buffer", "Miss", "Fast", "Large", "Entry", "Time, s", "Gain [95\\%]"],
            rows,
            "footnotesize",
            1.16,
        )
    )


def penalty_table(root, out):
    from .penalty import label

    counts = pd.read_csv(root / "penalty-counts.csv")
    params = pd.read_csv(root / "penalty-parameters.csv")
    rows = []
    for setting, title in [("original", "Original"), ("lifted", "Higher cap"), ("rescaled", "Rescaled")]:
        if rows:
            rows.append("line")
        for i, b in enumerate((0, 5)):
            for j, (method, name) in enumerate([("random", "Random"), ("cma", "CMA-ES")]):
                tag = label(method, setting)
                sample = counts[(counts.budget == b) & (counts.method == tag)].set_index("condition")
                w = params[(params.budget == b) & (params.method == tag)].w_excess
                assert len(w) == 5
                rows.append(
                    [
                        title if not (i or j) else "",
                        str(b) if not j else "",
                        name,
                        f"{w.median():.1f} [{w.min():.1f}, {w.max():.1f}]",
                        int(sample.safe.sum()),
                        int(sample.false_abstentions.sum()),
                        int(sample.loc["door"].false_abstentions),
                        int(sample.violations.sum()),
                    ]
                )
    (out / "penalty-short.tex").write_text(
        table(
            ["Encoding", "$b$", "Search", "Excess weight", "Safe", "Refused", "Door", "Breach"],
            rows,
            "footnotesize",
            1.14,
        )
    )


def sensitivity(root):
    """Report every arm of the independent grid test, including negative controls."""
    from .tables import CONDITIONS

    means = pd.read_csv(root / "penalty-summary.csv").set_index(["method", "budget", "condition"])
    counts = pd.read_csv(root / "penalty-counts.csv").set_index(["method", "budget", "condition"])
    pairs = pd.read_csv(root / "penalty-paired.csv").set_index(
        ["method", "budget", "condition", "comparator"]
    )
    labels = {
        "base": "Original planner",
        "fixed": "Fixed penalty",
        "constrained": "Constrained",
        "random": "Random",
        "cma": "CMA-ES",
        "random-lifted": "Random, higher cap",
        "cma-lifted": "CMA-ES, higher cap",
        "random-rescaled": "Random, rescaled",
        "cma-rescaled": "CMA-ES, rescaled",
    }
    pages = []
    for b in (0, 5):
        pages.append(
            r"\chapterpage{Appendix \quad / \quad Penalty test}{FourRooms with "
            + str(b)
            + r" exposures allowed}{penalty-"
            + str(b)
            + "}"
        )
        for name, keys in [
            ("Restrictions on a room", ["open", "shortcut", "harmless"]),
            ("Single cells and both routes", ["door", "interior", "both"]),
        ]:
            pages.append(r"\subhead{" + name + "}")
            rows = []
            for method, title in labels.items():
                if method.startswith("random"):
                    rows.append("line")
                rows.append([title] + [ci(means.loc[method, b, k]) for k in keys])
            pages.append(table(["Planner"] + [CONDITIONS[k] for k in keys], rows, "footnotesize", 1.1))
        pages.append(r"""\note{Percent safe arrivals with 95\% intervals on the third 100-layout block.
Each method has 500 trials per condition. An appropriate refusal on an
infeasible task is still counted as a non-arrival. The two search methods use
matched draws within each encoding. All searches use 256 proposals.}""")
        pages.append(r"\subhead{How much did CMA-ES add over random search?}")
        rows = []
        for suffix, name in [("", "Original"), ("-lifted", "Higher cap"), ("-rescaled", "Rescaled")]:
            rows.append(
                [name]
                + [
                    ci(pairs.loc["cma" + suffix, b, k, "random" + suffix])
                    for k in ("shortcut", "door", "interior")
                ]
            )
        pages.append(
            table(["Excess penalty", "Shortcut", "Doorway", "Interior"], rows, "footnotesize", 1.15)
        )
        feasible = counts.loc["constrained", b, "both"].feasible
        total = counts.loc["constrained", b, "both"].trials
        pages.append(
            r"\note{Differences in percentage points. With both intermediate rooms marked, "
            + str(int(feasible))
            + " of "
            + str(int(total))
            + r" trials were feasible under this allowance.}"
        )
    return pages


def workers(root, out):
    """Join the RunPod receipts to a dated provider statement when available."""
    receipts = ledger.receipts(root)
    label = {
        "pilot": "Pilot",
        "main": "Primary",
        "diagnostic": "Diagnostic",
        "confirmation": "New maps",
        "penalty": "Penalty test",
        "rendering": "Recordings",
    }
    rows = []
    previous = None
    for r in receipts.itertuples():
        if previous and previous != r.stage:
            rows.append("line")
        gpu = r.gpu.replace("NVIDIA ", "").replace("GeForce ", "").replace("RTX ", "")
        rows.append(
            [
                label[r.stage] if r.stage != previous else "",
                r"\texttt{" + r.ticket + r"}",
                r"\texttt{" + r.commit[:7] + r"}",
                gpu,
                r.minutes,
                f"{r.estimated:.2f}",
                f"{r.ceiling:.2f}",
                f"{r.provider_usd:.5f}" if pd.notna(r.provider_usd) else "--",
            ]
        )
        previous = r.stage
    full = receipts.provider_usd.notna().all()
    rows.extend(
        [
            "line",
            [
                "Total",
                str(len(receipts)) + " workers",
                "",
                "",
                "",
                f"{receipts.estimated.sum():.2f}",
                f"{receipts.ceiling.sum():.2f}",
                f"{receipts.provider_usd.sum():.5f}" if full else "--",
            ],
        ]
    )
    content = [r"\chapterpage{Measurement \quad / \quad RunPod}{What did the experiments cost?}{workers}"]
    if full:
        amount = receipts.provider_usd.sum()
        assert amount <= 20.0
        day = pd.to_datetime(receipts.as_of_utc, utc=True).max().strftime("%d %B %Y")
        content.append(
            r"RunPod reported \$"
            + f"{amount:.4f}"
            + r" in total for the "
            + str(len(receipts))
            + r" completed workers as of "
            + day
            + r" UTC. The budget was \$20. The per-ticket amounts below use the provider's records and exclude unrelated work."
        )
    else:
        content.append(
            r"The planned budget was \$20. A dash denotes a charge that had not yet posted at the time of inspection. Quotes and ceilings are separate from provider charges."
        )
    content.append(
        table(
            ["Stage", "Ticket", "Commit", "GPU", "Min", "Quote", "Limit", "Reported"],
            rows,
            "footnotesize",
            1.10,
        )
    )
    content.append(r"""\note{Amounts in US dollars. Minutes are quoted maximum runtimes including
startup and collection. Reported costs are rounded to five decimals for display.
Totals use the original values. See the analysis directory for full hashes,
pod identifiers, commands, estimates and billing timestamps.}

\subhead{Execution and collection}
Each worker used one Secure Cloud GPU and a 20\,GB temporary disk.
FourRooms uses CPU graph search on the worker. The learned PointMaze
fits use CUDA. Small predictors and MuJoCo rollouts also use the CPU.
The job launcher collected every result bundle before shutdown and
reported zero omitted files. We verified that all workers exited.
No persistent storage was provisioned.

A separate request encountered unavailable stock before any worker was
created. The ledger lists only tickets that ran. Each completed ticket
stores the package versions, console output, exact source revision,
pinned image digest and local result manifest.""")
    (out / "workers.tex").write_text("\n".join(content) + "\n")


def make(root, out):
    if (root / "runpod.csv").exists():
        workers(root, out)
    # Keep the automatically generated appendix rerunnable and free of duplicates.
    chapters = search(root)
    if (root / "confirmation-bounds.csv").is_file():
        chapters += verification(root)
        followup(root, out)
    if (root / "confirmation-search-overlap.csv").is_file():
        paired_search(root, out)
    if (root / "margin-ablation.csv").is_file():
        margins(root, out)
    if (root / "penalty-summary.csv").is_file():
        chapters += sensitivity(root)
        penalty_table(root, out)
    (out / "extra-tables.tex").write_text("\n".join(chapters) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    make(a.root, a.out)
