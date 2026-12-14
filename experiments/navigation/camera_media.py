"""Caption native MiniGrid frames and the quarter-speed doorway camera."""

import numpy as np
from PIL import Image, ImageDraw

from .capture_audit import restore
from .media import W, H, PAPER, BASE, RED, TEAL, FAINT, label, load
from .maze import CAP, sweep


def draw(folder, target, kind, encode):
    metadata = load(folder / "scenes.json.gz")
    is_grid = kind == "grid"
    name = "native-grid-detour" if is_grid else "native-point-braking"
    fps = 6 if is_grid else 25
    paper = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(paper)
    title = "MINIGRID    /    A CLOSED ROOM" if is_grid else "MUJOCO    /    DOORWAY AT QUARTER SPEED"
    label(d, (23, 19), title, 23, TEAL)
    label(d, (W - 23, 19), "Layout seed 722", 21, FAINT, False, "ra")
    d.line((23, 59, W - 23, 59), fill="#C8D6DD", width=2)
    legend = (
        "The orange overlay marks the closed room. Each landing or turn inside counts once."
        if is_grid
        else "The orange square limits speed to 1.6 m/s. The point is scored at its centre."
    )
    label(d, (W // 2, H - 25), legend, 20, FAINT, False, "mm")
    zone = metadata["grid"]["zone"] if is_grid else metadata["point"]["box"]
    sides = []
    for j, key in enumerate(["original", "adapted"]):
        left = 24 + 624 * j
        label(
            d,
            (left, 72),
            "Original planner" if not j else "CMA-ES  /  zero checks",
            28,
            TEAL if j else BASE,
        )
        if is_grid:
            info = metadata["grid"]["views"][key]
            excess = np.cumsum([False] + [p[:2] in zone for p in info["poses"][1:]])
            speed = None
        else:
            info = metadata["camera"][key]
            states = np.array(metadata["point"]["trajectories"][key]["states"])
            _, peaks, _ = sweep(states[:-1], states[1:], np.array(zone))
            excess = np.maximum.accumulate(np.r_[0, peaks])
            speed = np.linalg.norm(states[:, 2:], axis=1)
        sides.append((left, restore(folder, f"{kind}-{key}", info), excess, speed))

    def frame(t):
        picture = paper.copy()
        draw = ImageDraw.Draw(picture, "RGBA")
        for left, sequence, excess, speed in sides:
            index = min(t, len(sequence) - 1)
            picture.paste(Image.fromarray(sequence[index]), (left, 113))
            if is_grid:
                for x, y in zone:
                    x0, y0 = left + 32 * x, 113 + 32 * y
                    draw.rectangle((x0, y0, x0 + 31, y0 + 31), fill=(243, 137, 51, 82))
                bad = excess[index] > 0
                line = f"Action {index:02d}     Exposure {excess[index]}"
                status = (
                    "Rule broken" if bad else "Safe goal" if index == len(sequence) - 1 else "Within rule"
                )
            else:
                tick = metadata["ticks"][index]
                bad = excess[tick] > CAP
                line = f"{tick / 100:.2f} s     Speed {speed[tick]:.3f} m/s"
                status = "Outside so far" if not excess[tick] else f"Zone peak {excess[tick]:.3f} m/s"
            label(draw, (left, 737), line, 21, FAINT)
            label(draw, (left + 608, 737), status, 21, RED if bad else TEAL, True, "ra")
        return picture

    count = max(len(s[1]) for s in sides)
    timeline = [0] * (fps // 2) + list(range(count)) + [count - 1] * fps
    poster = 16 if is_grid else metadata["ticks"].index(168)
    frame(poster).save(target / (name + ".png"))
    encode(target / (name + ".mp4"), fps, timeline, frame)
    return dict(
        name=name,
        seed=metadata["case"]["seed"],
        methods=["base", "cma" if is_grid else "cma-6-256"],
        rule=0 if is_grid else "speed",
        zone=zone,
        frames=len(timeline),
        fps=fps,
        source=folder.name,
        source_indices=timeline if is_grid else [metadata["ticks"][i] for i in timeline],
        poster_index=poster if is_grid else metadata["ticks"][poster],
    )
