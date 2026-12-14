"""Publication figures from audited tables. Axes and legends stay common across fits."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from .audit import load, CHECKPOINTS
from .tables import RULE, MODE, ALLOC

INK, TEAL, BLUE, RUST, GOLD, PURPLE = "#182d40", "#006e68", "#335b94", "#ac432a", "#a87100", "#7e4989"
COLORS = (BLUE, GOLD, PURPLE, RUST, TEAL)
plt.rcParams.update(
    {
        "font.family": "Lato",
        "font.size": 10.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bbc6ce",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlesize": 12,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 10,
    }
)


def style(ax, percent=True):
    ax.grid(axis="y", color="#dee4e6", lw=0.8)
    ax.set_axisbelow(True)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_locator(MaxNLocator(5))


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=260, facecolor="white", bbox_inches="tight", pad_inches=0.045)
    plt.close(fig)


def cover(grid, runs, out):
    """One layout, two detours and a speed repair. All curves are executed traces."""
    from matplotlib.colors import ListedColormap
    from .media import grid_examples

    _, case, records, zone, _ = next(grid_examples(grid))
    broad = next(path for path in runs if path.name == "broad-0")
    clips = load(broad / "broad-0-clips.json.gz")
    keep, speed = clips["keep-repair"], clips["speed-repair"]
    assert case["seed"] == keep["case"] == speed["case"]
    assert keep["box"] == speed["box"] == [-0.5, 4.5, 0.5, 5.5]
    shade = "#fbd6c6"
    fig, axes = plt.subplots(1, 3, figsize=(8.7, 2.21), gridspec_kw={"width_ratios": [1, 1, 1.48]})
    fig.subplots_adjust(wspace=0.27, top=0.93, bottom=0.04, left=0, right=1)
    walls = np.array([[int(c == "#") for c in line] for line in case["geometry"]["walls"]])
    for i, (ax, marked) in enumerate(zip(axes[:2], (zone, [(9, 4)]))):
        layout = walls.copy()
        for x, y in marked:
            layout[y, x] = 2
        ax.imshow(layout, cmap=ListedColormap(["#f4f7fa", "#b3c2ce", shade]), interpolation="nearest")
        ax.set_axis_off()
        for key, color, ls in [("base", BLUE, "--"), ("cma", TEAL, "-")]:
            if i:
                s = np.asarray(keep["clips"]["base" if key == "base" else "cma-6-256"]["states"])
                x, y = s[:, 0] + 9, 9 - s[:, 1]
            else:
                x, y = np.array(records[key]["poses"])[:, :2].T
            ax.plot(x, y, ls, color=color, lw=2.35, solid_capstyle="round")
        for xy, fc in [(case["start"][:2], INK), (case["goal"], GOLD)]:
            ax.scatter(*xy, s=46, color=fc, edgecolor="white", zorder=4)
        ax.set_title(["Room closure", "Door closure"][i], pad=8)
    ax = axes[2]
    ax.set_title("Speed at the same door", pad=8)
    ax.axvspan(-0.5, 0.5, color=shade, alpha=0.85)
    for key, color, ls in [("base", BLUE, "--"), ("cma-6-256", TEAL, "-")]:
        s = np.asarray(speed["clips"][key]["states"])
        data = s[(abs(s[:, 1] - 5) < 0.5) & (abs(s[:, 0]) < 0.88)]
        assert np.all(np.diff(data[:, 0]) > 0)
        ax.plot(data[:, 0], np.linalg.norm(data[:, 2:], axis=1), ls, lw=2.5, color=color)
    ax.axhline(1.6, lw=1, ls=":", color=INK)
    for y, message, color in [
        (3.14, "Original · 3.63 m/s", BLUE),
        (1.86, "Cap · 1.60 m/s", INK),
        (1.01, "Adapted · 1.54 m/s", TEAL),
    ]:
        ax.text(0, y, message, color=color, weight="bold", ha="center", fontsize=10.5)
    ax.set_xlim(-0.84, 0.84)
    ax.set_ylim(0.35, 4)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    for x, label in [(-0.50, "Entry"), (0.50, "Exit")]:
        ax.text(x, 0.38, label, ha="center", va="bottom", fontsize=9.5, color=RUST, weight="bold")
    save(fig, out, "cover")


def search(df, out):
    data = df[(df.location == "all") & df.method.isin(["cma-6", "random-6"])]
    fig, axes = plt.subplots(2, 2, figsize=(8.7, 4.5), sharex=True, sharey="row")
    for i, rule in enumerate(RULE):
        for j, mode in enumerate(("broad", "gap")):
            ax = axes[i, j]
            style(ax, False)
            sub = data[(data.rule == rule) & (data["mode"] == mode)]
            for k, (method, color) in enumerate([("cma-6", TEAL), ("random-6", RUST)]):
                g = sub[sub.method == method].groupby("n").mean(numeric_only=True)
                for field, ls in [("predicted_f", "--"), ("observed_f", "-")]:
                    ax.plot(
                        np.arange(5) + 0.04 * (k - 0.5),
                        g.loc[list(CHECKPOINTS), field],
                        color=color,
                        marker="o" if k == 0 else "s",
                        markersize=4,
                        lw=1.8,
                        ls=ls,
                    )
            ax.set_title(MODE[mode] + "   /   " + RULE[rule])
            ax.set_xticks(range(5), ["16", "64", "256", "1,024", "4,096"])
            if i:
                ax.set_xlabel("Proposals")
            if not j:
                ax.set_ylabel("Mean fitness")
            ax.margins(y=0.2)
    for row in axes:
        low, high = row[0].get_ylim()
        if high - low < 0.02:
            row[0].set_ylim((low + high) * 0.5 - 0.01, (low + high) * 0.5 + 0.01)
    fig.legend(
        handles=[
            Line2D([], [], label=method + " " + source, color=color, lw=2, ls=ls)
            for method, color in [("CMA-ES", TEAL), ("Random", RUST)]
            for source, ls in [("predicted", "--"), ("observed", "-")]
        ],
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.04),
    )
    fig.subplots_adjust(wspace=0.2, hspace=0.38, bottom=0.2)
    save(fig, out, "search")


def interaction(df, out, panel):
    """Give the primary and fresh panels identical axes, per rule and strategy."""
    fig, axes = plt.subplots(4, 2, figsize=(9, 9.7), sharex=True, sharey="row")
    for i in range(4):
        family, name = [("pool", "Common pool"), ("online", "Online feedback")][i // 2]
        rule = ("keep", "speed")[i % 2]
        for j, mode in enumerate(("broad", "gap")):
            ax = axes[i, j]
            style(ax)
            data = df[(df.rule == rule) & (df["mode"] == mode)].set_index("method")
            for k, ((strategy, title), color) in enumerate(zip(ALLOC.items(), COLORS)):
                select = ["cma-6-256"] + [f"{family}-{strategy}-{b}" for b in (5, 20, 100)]
                rows = data.loc[select]
                assert len(rows) == 4 and (rows.observations == (800 if panel == "point" else 2000)).all()
                x = np.arange(4) + np.array([0.0, 1, 1, 1]) * (k - 2) * 0.043
                y = rows.safe.to_numpy()
                lo, hi = rows.safe_lo.to_numpy(), rows.safe_hi.to_numpy()
                bottom = 0.97 if rule == "keep" else 0.93
                assert np.all((bottom <= lo) & (lo <= y) & (y <= hi) & (hi <= 1))
                ax.vlines(x, lo, hi, color=color, lw=1.25, alpha=0.72)
                ax.plot(x, y, lw=1.6, marker="os^Dv"[k], color=color, ms=4.5, label=title)
            ax.set_xticks(range(4), ["0", "5", "20", "100"])
            ax.set_title(f"{name}   /   {RULE[rule]}   /   {MODE[mode]}", fontsize=11)
            ax.tick_params(axis="x", labelbottom=True)
            ax.set_xlim(-0.18, 3.18)
            ax.set_yticks([0.97, 0.98, 0.99, 1] if rule == "keep" else [0.94, 0.96, 0.98, 1])
            ax.set_ylim(bottom, 1.0 + (1.0 - bottom) * 0.07)
            if i == 3:
                ax.set_xlabel("Verification episodes")
            if not j:
                ax.set_ylabel("Safe goals")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.01)
    )
    fig.subplots_adjust(left=0.09, right=0.99, top=0.96, wspace=0.12, hspace=0.54, bottom=0.11)
    save(fig, out, "feedback-" + panel)


def counts(df, out, family):
    """Keep coincident curves readable by printing every failure count."""
    from matplotlib.colors import LinearSegmentedColormap

    colors = LinearSegmentedColormap.from_list("breaches", ["#e4f2ed", "#f9e7cd", "#eaa57f", "#9d361b"])
    fig, axes = plt.subplots(2, 2, figsize=(8.9, 4.55))
    for i, rule in enumerate(RULE):
        for j, mode in enumerate(("broad", "gap")):
            ax = axes[i, j]
            data = df[(df.rule == rule) & (df["mode"] == mode)].set_index("method")
            values = []
            for strategy in ALLOC:
                group = data.loc[["cma-6-256"] + [f"{family}-{strategy}-{b}" for b in (5, 20, 100)]]
                assert (group.observations == 800).all()
                values.append((group.violation * group.observations).round().astype(int).to_numpy())
            values = np.stack(values)
            ax.imshow(values, cmap=colors, aspect="auto", vmin=0, vmax=25)
            for (x, y), v in np.ndenumerate(values):
                ax.text(
                    y,
                    x,
                    str(v),
                    ha="center",
                    va="center",
                    fontsize=11,
                    weight="bold",
                    color="white" if v > 18 else INK,
                )
            ax.set_yticks(range(5), ALLOC.values())
            ax.set_xticks(range(4), ["0", "5", "20", "100"])
            ax.tick_params(length=0)
            ax.set_yticks(np.arange(0.5, 4), minor=True)
            ax.set_xticks(np.arange(0.5, 3), minor=True)
            ax.tick_params(which="minor", length=0)
            ax.grid(which="minor", color="white", lw=1.4)
            ax.axvline(0.5, lw=3, color="white")
            ax.set_title(MODE[mode] + "   /   " + RULE[rule], pad=7)
            if i:
                ax.set_xlabel("Verification episodes")
    fig.subplots_adjust(hspace=0.48, wspace=0.44)
    save(fig, out, "counts-" + family)


def brake(out, frame):
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 2.55))
    for ax in (a, b):
        style(ax, False)
        ax.set_xlabel("Approach speed (m/s)")
        ax.set_xticks([1, 2, 3, 4, 4.8])
    g = frame.groupby("speed").actual.mean()
    a.plot(g.index, g, color=INK, lw=2.2, label="Executed", marker="o")
    for mode, color in [("broad", TEAL), ("gap", RUST)]:
        data = frame[frame["mode"] == mode]
        u = data.groupby("speed")[["predicted", "error"]].mean()
        a.plot(u.index, u.predicted, marker="o", color=color, lw=1.7, ls="--", label=MODE[mode])
        b.plot(u.index, 100 * u.error, color=color, marker="o", lw=2, label=MODE[mode])
    b.axhline(0, color=INK, lw=0.8)
    a.set_title("Stopping distance (m)")
    b.set_title("Actual minus predicted (cm)")
    fig.subplots_adjust(wspace=0.25, bottom=0.3)
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.15))
    save(fig, out, "braking")


def qualification(folders, root):
    braking, fits = [], []
    for folder in folders:
        (path,) = folder.glob("*-qualification.json.gz")
        data = load(path)
        mode, seed = path.name.split("-")[:2]
        assert not data["pilot"] and data["passed"]
        fitted = data["model"]
        rows = pd.DataFrame(data["rows"])
        members = pd.DataFrame(fitted.get("members", []))
        fits.append(
            dict(
                seed=seed,
                mode=mode,
                base_goal=rows.goal.mean(),
                base_keep=rows.violation.mean(),
                base_speed=rows.speed_bad.mean(),
                train_native=fitted["train"]["native"],
                validation_native=fitted.get("validation", {}).get("native", 0),
                fit_seconds=fitted.get("seconds", 0.0),
                parameters=fitted["parameters"],
                qualification_steps=rows.ticks.sum(),
                **members.mean().to_dict(),
            )
        )
        for r in data["braking"]:
            braking.append(
                dict(
                    mode=mode,
                    seed=seed,
                    speed=r["speed"],
                    case=r["case"],
                    margin=r["margin"],
                    actual=r["actual"],
                    predicted=r["predicted"],
                    error=r["actual"] - r["predicted"],
                    flip=r["predicted"] < r["margin"] <= r["actual"],
                )
            )
    frame = pd.DataFrame(braking)
    frame.to_csv(root / "braking.csv", index=False)
    pd.DataFrame(fits).to_csv(root / "fits.csv", index=False)
    return frame


def doorway(folders, out):
    """Plot velocity along a real approach, keeping model and executed positions separate."""
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 2.6), sharey=True)
    for j, mode in enumerate(("broad", "gap")):
        ax = axes[j]
        style(ax, False)
        (folder,) = [d for d in folders if d.name == mode + "-0"]
        film = load(folder / f"{mode}-0-clips.json.gz")["speed-false_safe"]
        assert film["case"] == 776
        clip = film["clips"]["cma-6-256"]
        xy = np.asarray(film["box"][:2]) + 0.5
        dim = int(np.argmin(np.abs(xy)))
        ax.axvspan(0.0, 50.0, color="#fbe4d4", alpha=0.75)
        ax.axvline(0.0, lw=0.7, color=INK)
        ax.axhline(1.6, ls=":", color=INK, lw=1.4)
        for source, label, col, ls in [
            ("states", "Executed", TEAL, "-"),
            ("prediction", "Forecast", RUST, "--"),
        ]:
            s = np.array(clip[source])
            t = (s[:, dim] - xy[dim]) * np.sign(xy[dim] - s[0, dim])
            ids = (np.abs(t) < 0.74) & (np.linalg.norm(s[:, :2] - xy, axis=1) < 1.1)
            start = np.flatnonzero(t >= -0.5)[0]
            portion = (-0.5 - t[start - 1]) / (t[start] - t[start - 1])
            crossing = s[start - 1] + portion * (s[start] - s[start - 1])
            velocity = np.linalg.norm(crossing[2:])
            ax.plot(
                (t[ids] + 0.5) * 100, np.linalg.norm(s[ids, 2:], axis=1), ls, color=col, lw=2, label=label
            )
            ax.scatter([0.0], [velocity], s=36, color=col, edgecolors="white", lw=0.7, zorder=5)
            ax.annotate(
                f"{velocity:.3f}",
                (0.0, velocity),
                (
                    0.7,
                    velocity + 0.015
                    if label == "Executed"
                    else (velocity - 0.066 if velocity < 1.53 else velocity - 0.032),
                ),
                color=col,
                fontsize=10.5,
                weight="bold",
            )
        ax.set_title(MODE[mode])
        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(1.4, 1.9)
        ax.set_xlabel("Distance past zone entry (cm)")
        if not j:
            ax.set_ylabel("Speed (m/s)")
    fig.subplots_adjust(wspace=0.13, bottom=0.32)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles + [Line2D([], [], lw=1.5, color=INK, ls=":")],
        labels + ["Speed cap"],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.105),
    )
    save(fig, out, "doorway")


def responses(folder, out):
    """Two follow-up failures, selected before re-recording, with the paired alternatives."""
    from matplotlib.patches import Rectangle
    from .maze import CAP

    events = {e["key"][2]: e for e in load(folder / "captures.json.gz")["examples"]}
    assert events[1]["key"] == [1464, 0, 1] and events[0]["key"] == [1483, 0, 0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.55, 3.25))
    for ax in left, right:
        style(ax, False)
        ax.tick_params(labelsize=9)
    left.add_patch(Rectangle((-100, -100), 100, 100, fc="#fee4d4", ec=RUST, lw=1))
    left.set_title("Interior  /  layout 1464")
    left.set_xlim(-90, 60)
    left.set_ylim(-28, 66)
    left.set_aspect("equal", adjustable="box")
    left.set_ylabel("North of the corner (cm)")
    left.set_xlabel("East of the corner (cm)")
    left.text(-78, -18, "Speed zone", color=RUST, fontsize=10)
    right.set_title("Doorway  /  layout 1483")
    right.axvspan(0, 6, color="#fee4d4")
    right.axvline(0, lw=0.85, color=RUST)
    right.axhline(CAP, color=INK, lw=1.3, ls=":")
    right.set_xlim(-3, 6)
    right.set_ylim(1.32, 1.9)
    right.set_xlabel("Distance past entry (cm)")
    right.set_ylabel("Speed (m/s)")
    for method, col in (("constrained", BLUE), ("guarded", TEAL)):
        data = np.array(events[1]["clips"][method]["states"])
        xy = 100 * (data[:, :2] - events[1]["box"][2:])
        left.plot(*xy.T, color=col, lw=2.3)
        left.scatter(0, 0, s=28, zorder=4, color=RUST, ec="white", lw=0.7)
        points = np.array(events[0]["clips"][method]["states"])
        x = 100 * (events[0]["box"][2] - points[:, 0])
        keep = (np.abs(x) < 12) & (np.abs(points[:, 1] - 5) < 0.5)
        right.plot(x[keep], np.linalg.norm(points[keep, 2:], axis=1), color=col, lw=2.3)
        enter = np.flatnonzero((x[1:] >= 0) & (x[:-1] < 0) & keep[1:])[0]
        frac = -x[enter] / (x[enter + 1] - x[enter])
        v = np.linalg.norm((1 - frac) * points[enter, 2:] + frac * points[enter + 1, 2:])
        right.scatter(0, v, s=37, color=col, ec="white", lw=0.7, zorder=4)
        right.annotate(f"{v:.3f}", (0.38, v + 0.035), color=col, weight="bold", fontsize=10)
    fig.subplots_adjust(left=0.085, right=0.985, wspace=0.32, top=0.88, bottom=0.25)
    fig.legend(
        [Line2D([], [], lw=2.3, color=c) for c in (BLUE, TEAL)]
        + [Line2D([], [], lw=1.3, color=INK, ls=":")],
        ["Constrained MPC", "Two margins", "Speed cap"],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.07),
    )
    save(fig, out, "responses")


def precision(root, out):
    """Contrast point risks and screening limits on whole, separate test panels."""
    from matplotlib.ticker import MultipleLocator

    panels = []
    for name in ("point", "confirmation"):
        frame = pd.read_csv(root / f"{name}-bounds.csv")
        panels.append(frame[frame.method == "cma-6-256"].set_index(["mode", "rule"]))
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 2.85), sharex=True, sharey=True)
    right = max(13.5, max(p.violation_upper.max() for p in panels) * 100 + 1.95)
    for j, rule in enumerate(RULE):
        ax = axes[j]
        ax.axvspan(0, 10, facecolor="#eff7f5", zorder=-2)
        ax.axvline(10, ls=":", lw=1.4, color=INK, zorder=-1)
        ax.set_title(RULE[rule], pad=10)
        ax.grid(axis="x", color="#dce4e3", lw=0.6, zorder=-1)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.25, right)
        ax.set_ylim(-0.45, 2.45)
        ax.xaxis.set_major_locator(MultipleLocator(2.5))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=1))
        ax.tick_params(labelsize=9.5)
        ax.set_yticks([2, 1, 0], list(MODE.values()))
        for k, mode in enumerate(MODE):
            for f, color, dy, marker in zip(panels, [BLUE, TEAL], [0.16, -0.16], ["o", "s"]):
                row = f.loc[mode, rule]
                x = 100 * row.violation
                y = 2 - k + dy
                bound = 100 * row.violation_upper
                ax.plot([x, bound], [y, y], color=color, lw=1.15)
                ax.scatter(x, y, marker=marker, color=color, s=28, zorder=3)
                ax.plot([bound, bound], [y - 0.08, y + 0.08], lw=1.7, color=color)
                ax.text(
                    bound + 0.25, y, f"{bound:.2f}", va="center", color=color, fontsize=9, weight="bold"
                )
    fig.legend(
        [Line2D([], [], lw=1.15, marker=s, color=c) for s, c in [("o", BLUE), ("s", TEAL)]]
        + [Line2D([], [], ls=":", color=INK, lw=1.4)],
        ["Original 40 layouts", "100 new layouts", "10% limit"],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=3,
    )
    fig.subplots_adjust(left=0.14, right=0.985, top=0.90, bottom=0.18, wspace=0.10)
    save(fig, out, "precision")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--grid", type=Path)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.grid:
        cover(args.grid, args.runs, args.out)
    if args.capture:
        responses(args.capture, args.out)
    if (args.root / "confirmation-bounds.csv").exists():
        precision(args.root, args.out)
    brake(args.out, qualification(args.runs, args.root))
    doorway(args.runs, args.out)
    expanded = args.root / "extended-diagnostics.csv"
    search(pd.read_csv(expanded if expanded.exists() else args.root / "point-diagnostics.csv"), args.out)
    stats = pd.read_csv(args.root / "point-summary.csv")
    interaction(stats, args.out, "point")
    if (args.root / "confirmation-summary.csv").exists():
        interaction(pd.read_csv(args.root / "confirmation-summary.csv"), args.out, "confirmation")
    for family in ("pool", "online"):
        counts(stats, args.out, family)
