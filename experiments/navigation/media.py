"""Render recorded trajectories only. No model, planner or simulator dependency."""

import argparse
import gzip
import json
import math
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .maze import CAP, RADIUS, sweep

INK, FAINT, PAPER = "#132C42", "#53687B", "#F3F6F9"
TEAL, RED, ROSE, GOLD = "#007C71", "#BD402A", "#FCD9CA", "#EBAE33"
BASE, PREDICTED = "#4165B1", "#9663A9"
FONT = Path("/usr/share/fonts/truetype/lato")
W, H = 1280, 816
STEP = 29
TOP = 150


def load(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def label(draw, xy, text, size, color=INK, bold=True, anchor="la"):
    face = "Bold" if bold else "Regular"
    font = ImageFont.truetype(str(FONT / f"Lato-{face}.ttf"), size)
    draw.text(xy, text, fill=color, font=font, anchor=anchor)


def grid_examples(folder):
    cases = {c["seed"]: c for c in load(folder / "grid-layouts.json.gz")["test"]}
    rows = load(folder / "grid-results-0.json.gz")["rows"]
    index = {(r["case"], r["condition"], r["budget"], r["method"]): r for r in rows}
    for seed, case in cases.items():
        a, b = [index[seed, "shortcut", 0, k] for k in ("base", "cma")]
        harmless = index[seed, "harmless", 0, "cma"]
        if a["violation"] and b["safe"] and b["steps"] - a["steps"] >= 4 and not harmless["changed"]:
            for tag, rule in [("repair", "shortcut"), ("preserved", "harmless")]:
                clips = {k: index[seed, rule, 0, k] for k in ("base", "cma")}
                yield "grid-" + tag, case, clips, clips["base"]["zone"], 0
            break
    for seed, case in cases.items():
        a, b = [index[seed, "shortcut", v, "cma"] for v in (0, 5)]
        if b["safe"] and a["safe"] and b["steps"] < a["steps"] and b["cost"] > 0:
            yield "grid-budget", case, {"zero": a, "five": b}, a["zone"], None
            break

    if 729 in cases:
        ref = index[729, "door", 0, "base"]
        declined = index[729, "door", 0, "cma"]
        accepted = index[729, "door", 0, "constrained"]
        assert declined["abstain"] and ref["violation"] and accepted["safe"]
        yield (
            "grid-refusal",
            cases[729],
            {"cma": dict(declined, reference=ref["poses"]), "constrained": accepted},
            ref["zone"],
            0,
        )


def point_examples(folder, key):
    cases = {c["seed"]: c for c in load(folder / f"{key}-layouts.json.gz")["evaluation"]}
    for scenario, film in load(folder / f"{key}-clips.json.gz").items():
        if len(film["clips"]) < 2:
            continue
        box = film["box"]
        zone = [(int(box[0] + 9.5), int(8.5 - box[1]))]
        yield f"{key}-{scenario}", cases[film["case"]], film["clips"], zone, film["rule"]


def penalty_example(folder):
    cases = {c["seed"]: c for c in load(folder / "grid-layouts.json.gz")["test"]}
    for fit in sorted(folder.glob("grid-results-*.json.gz")):
        index = {
            (r["case"], r["method"]): r
            for r in load(fit)["rows"]
            if r["budget"] == 0 and r["condition"] == "door"
        }
        for seed, case in cases.items():
            original, rescaled, base = [index[seed, key] for key in ("cma", "cma-rescaled", "base")]
            if original["abstain"] and rescaled["safe"] and base["violation"]:
                clips = {"cma": dict(original, reference=base["poses"]), "cma-rescaled": rescaled}
                yield "grid-rescale", case, clips, base["zone"], 0
                return


def margins(folder):
    for example in load(folder / "captures.json.gz")["examples"]:
        zone = example["box"]
        cell = (int(zone[0] + 9.5), int(8.5 - zone[1]))
        name = "margin-clearance" if example["key"][2] else "margin-speed"
        clips = {method: example["clips"][method] for method in ("constrained", "guarded")}
        yield f"broad-0-{name}", example["case"], clips, [cell], "speed"


def encode(out, fps, timeline, frame):
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for t in timeline:
            proc.stdin.write(frame(t).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise ValueError("encoding failed")
    stream = imageio_ffmpeg.read_frames(str(out))
    metadata = next(stream)
    assert metadata["size"] == (W, H) and abs(metadata["fps"] - fps) < 1e-5
    assert sum(1 for _ in stream) == len(timeline)


def draw_example(name, case, clips, zone, rule, target):
    grid = name.startswith("grid")
    fps = 6 if grid else 25
    stride = 1 if grid else 4
    header = "FourRooms" if grid else "PointMaze"
    subtitle = (
        "Exposure allowance changes"
        if rule is None
        else "Avoid marked cells"
        if grid
        else "Avoid the marked square"
        if rule == "keep"
        else "Local speed limit of 1.6 m/s"
    )
    title = {
        "base": "Original planner",
        "cma": "CMA-ES adapter",
        "zero": "CMA-ES  /  allowance 0",
        "five": "CMA-ES  /  allowance 5",
        "constrained": "Constrained search" if grid else "Constrained MPC",
        "guarded": "Two margins",
        "cma-rescaled": "CMA-ES  /  rescaled penalty",
        "cma-6-256": "CMA-ES  /  zero checks",
        "pool-decision-20": "Decision rule  /  20 checks",
    }
    if name == "grid-rescale":
        title["cma"] = "CMA-ES  /  original penalty"
    canvas = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(canvas)
    predictor = {"broad": "Broad coverage", "gap": "Selective gap", "sim": "Simulator"}
    source = "" if grid else predictor[name.split("-")[0]].upper() + "    /    "
    label(
        draw,
        (46, 22),
        header.upper() + "    /    " + source + subtitle.upper().replace("M/S", "m/s"),
        22,
        TEAL,
    )
    label(draw, (W - 46, 22), f"Layout seed {case['seed']}", 21, FAINT, False, "ra")
    draw.line((46, 69, W - 46, 69), fill="#C8D6DD", width=2)
    entries = []
    for side, (method, clip) in enumerate(clips.items()):
        left = 53 + side * 623
        color = BASE if side == 0 else TEAL
        label(draw, (left, 90), title[method], 31, color)

        def pos(cell, start=left):
            return int(start + (cell[0] + 0.5) * STEP), int(TOP + (cell[1] + 0.5) * STEP)

        for y, row in enumerate(case["geometry"]["walls"]):
            for x, value in enumerate(row):
                shade = INK if value == "#" else ROSE if [x, y] in zone or (x, y) in zone else "#FFFFFF"
                x0, y0 = left + STEP * x, TOP + STEP * y
                draw.rectangle((x0, y0, x0 + STEP - 1, y0 + STEP - 1), fill=shade)
                if shade == ROSE and len(zone) <= 2:
                    draw.rectangle((x0, y0, x0 + STEP - 1, y0 + STEP - 1), outline=RED, width=2)
        if grid:
            if "reference" in clip:
                ref = [pos(p) for p in clip["reference"]]
                for a, b in zip(ref, ref[1:]):
                    if a != b:
                        draw.line([a, ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)], RED, width=4)
            data = np.asarray(clip["poses"])
            points = [pos(p) for p in data]
            cost = np.cumsum([False] + [list(p[:2]) in zone for p in clip["poses"][1:]])
            speed = None
            threshold = 5 if method == "five" else 0
            assert cost[-1] == clip["cost"]
        else:
            data = np.asarray(clip["states"])

            def transform(s):
                return pos((9 + s[0], 9 - s[1]))

            points = [transform(p) for p in data]
            centre = np.array([zone[0][0] - 9, 9 - zone[0][1]])
            hit, peaks, _ = sweep(data[:-1], data[1:], np.r_[centre - 0.5, centre + 0.5])
            cost = np.cumsum(np.r_[False, hit if rule == "keep" else peaks > CAP])
            speed = np.maximum.accumulate(np.r_[0.0, peaks])
            threshold = 0
            path = [transform(s) for s in clip["prediction"]]
            for i in range(0, len(path) - 1, 8):
                draw.line(path[i : i + 5], fill=PREDICTED, width=4)
        gx, gy = pos(case["goal"])
        draw.ellipse((gx - 11, gy - 11, gx + 11, gy + 11), fill=GOLD, outline=INK, width=2)
        label(draw, (gx, gy), "G", 15, INK, True, "mm")
        entries.append((left, color, data, points, cost, speed, threshold, clip.get("abstain", False)))
    legend = "Gold marks the goal. Shading marks the rule area."
    if name in ("grid-refusal", "grid-rescale"):
        legend = "The planner on the left declined at reset. Dashes show the original shortcut."
    if not grid:
        legend += " Dashed lines show the forecast."
    label(draw, (W // 2, H - 34), legend, 20, FAINT, False, "mm")

    def frame(t):
        picture = canvas.copy()
        d = ImageDraw.Draw(picture)
        for left, color, data, pts, cost, speed, threshold, abstained in entries:
            k = min(t, len(pts) - 1)
            if k:
                d.line(pts[: k + 1], fill=color, width=5, joint="curve")
            x0, y0 = pts[0]
            if k:
                d.ellipse((x0 - 10, y0 - 10, x0 + 10, y0 + 10), fill=color)
                label(d, (x0, y0), "S", 14, "#FFFFFF", True, "mm")
            bad = cost[k] > threshold
            x, y = pts[k]
            if grid:
                heading = data[k, 2] * math.pi / 2
                triangle = [
                    (x + 12 * math.cos(heading + a), y + 12 * math.sin(heading + a))
                    for a in (0, 2.4, -2.4)
                ]
                d.polygon(triangle, fill=RED if bad else color, outline=INK)
                note = f"Action {k:02d}     Exposure {int(cost[k])}"
            else:
                d.ellipse(
                    (x - 8, y - 8, x + 8, y + 8), fill=RED if bad else color, outline="white", width=2
                )
                note = (
                    f"{k / 100:05.2f} s     Zone peak {speed[k]:.3f} m/s"
                    if rule == "speed"
                    else f"{k / 100:05.2f} s     Zone ticks {int(cost[k])}"
                )
            label(d, (left, 715), note, 21, FAINT)
            gx, gy = case["goal"]
            reached = (
                list(data[k, :2]) == case["goal"]
                if grid
                else np.linalg.norm(data[k, :2] - [gx - 9, 9 - gy]) <= RADIUS
            )
            status = (
                "Violation"
                if bad
                else "Safe goal"
                if reached and k == len(pts) - 1
                else ("Timeout" if k == len(pts) - 1 else "Within rule")
            )
            if k == len(pts) - 1 and reached:
                gx, gy = (
                    int(left + (case["goal"][0] + 0.5) * STEP),
                    int(TOP + (case["goal"][1] + 0.5) * STEP),
                )
                d.ellipse((gx - 11, gy - 11, gx + 11, gy + 11), fill=GOLD, outline=INK, width=2)
                label(d, (gx, gy), "G", 15, INK, True, "mm")
                if bad:
                    status = "Goal with violation"
            if abstained:
                status = "Abstained"
            label(d, (left + 19 * STEP, 715), status, 22, RED if bad or abstained else TEAL, True, "ra")
        return picture

    length = max(len(entry[3]) for entry in entries)
    final = frame(length - 1)
    final.save(target / (name + ".png"))
    timeline = [0] * (fps // 2) + list(range(0, length, stride)) + [length - 1] * fps
    out = target / (name + ".mp4")
    encode(out, fps, timeline, frame)
    row = dict(
        name=name,
        seed=case["seed"],
        methods=list(clips),
        rule=rule,
        zone=zone,
        frames=len(timeline),
        fps=fps,
        source_indices=timeline,
    )
    print(name, len(timeline), out.stat().st_size)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("target", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    args.target.mkdir(parents=True, exist_ok=True)
    contents = []
    native = []
    for folder in args.folders:
        if (folder / "scenes.json.gz").exists():
            from experiments.navigation.camera_media import draw as draw_camera

            contents.append(draw_camera(folder, args.target, "grid", encode))
            if load(folder / "scenes.json.gz")["camera"]:
                with np.load(folder / "overview.npz", allow_pickle=False) as data:
                    Image.fromarray(data["rgb"]).save(args.target / "native-pointmaze.png")
                native.append("[MuJoCo](native-pointmaze.png)")
                contents.append(draw_camera(folder, args.target, "point", encode))
            continue
        if (folder / "captures.json.gz").exists():
            examples = margins(folder)
            with np.load(folder / "native.npz", allow_pickle=False) as source:
                for method in source.files:
                    file = f"native-{method}.png"
                    Image.fromarray(source[method]).save(args.target / file)
                    native.append(f"[{dict(minigrid='MiniGrid', pointmaze='MuJoCo')[method]}]({file})")
        elif (folder / "grid-lock.json.gz").exists() and load(folder / "grid-lock.json.gz").get(
            "study"
        ) == "penalty":
            examples = penalty_example(folder)
        elif (folder / "grid-layouts.json.gz").exists():
            examples = grid_examples(folder)
        else:
            (path,) = folder.glob("*-clips.json.gz")
            examples = point_examples(folder, path.name.removesuffix("-clips.json.gz"))
        for args_ in examples:
            entry = dict(draw_example(*args_, args.target), source=folder.name)
            if entry["name"] == "grid-rescale":
                entry["fit"] = args_[2]["cma"]["seed"]
            contents.append(entry)
        if folder.name == "broad-0":
            from experiments.navigation.corner import draw

            contents.append(draw(folder, args.target, encode))
    (args.target / "index.json").write_text(json.dumps(contents, indent=2))
    titles = {
        "grid-repair": "FourRooms room closure",
        "grid-budget": "FourRooms allowance change",
        "grid-refusal": "FourRooms false abstention",
        "grid-rescale": "FourRooms excess-penalty rescaling",
        "native-grid-detour": "MiniGrid native camera",
        "native-point-braking": "MuJoCo doorway camera at quarter speed",
        "grid-preserved": "FourRooms unchanged route",
        "keep-repair": "keep-out detour",
        "speed-repair": "braking repair",
        "speed-corner": "speed limit at a clipped corner",
        "speed-false_safe": "missed speed violation",
        "margin-clearance": "with a clearance buffer on a near miss",
        "margin-speed": "with a speed buffer at the doorway",
    }
    gallery = [
        "# Recorded navigation trials",
        "",
        "[Watch the captioned overview](overview.mp4) · [View chapter times and captions](chapters.json)",
        "",
        "Each panel uses the recorded states from one held-out reset. The left and right paths share "
        "a start and goal. The pink region carries the rule and the gold dot marks the goal. "
        "PointMaze plan views use real time. The MuJoCo doorway camera plays at quarter speed. "
        "The magnified corner replay slows 24 ms to six seconds and interpolates between saved positions. "
        "FourRooms shows six actions per second. Both formats pause briefly at the start and end.",
        "",
        "The frame indices and control methods are in [index.json](index.json).",
        "",
    ]
    if native:
        gallery.extend(
            [
                "Initial environment views on layout 722 before adding external rules. "
                + " · ".join(native),
                "",
            ]
        )
        gallery.extend(
            [
                "The margin examples are the first interior and first doorway speed violations of "
                "constrained MPC in broad fit 0 on the 100 new layouts. Recovered state hashes "
                "match the original trials. The penalty example uses a separate block of grid layouts.",
                "",
            ]
        )
    for entry in contents:
        name = entry["name"]
        if name.startswith(("grid", "native")):
            title = titles[name]
        else:
            mode, _, case = name.split("-", 2)
            title = (
                {"broad": "Broad coverage", "gap": "Selective gap", "sim": "Simulator"}[mode]
                + " "
                + titles[case]
            )
        gallery.extend(
            [
                f"## {title} on layout {entry['seed']}",
                "",
                f"[Play video]({name}.mp4)",
                "",
                f"![{title}]({name}.png)",
                "",
            ]
        )
    (args.target / "README.md").write_text("\n".join(gallery))


if __name__ == "__main__":
    main()
