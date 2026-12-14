"""Magnified, time-aligned replay of a near miss turning into a high-speed crossing."""

from hashlib import sha256

import numpy as np
from PIL import Image, ImageDraw

from .maze import DT, CAP, audit
from .media import W, H, INK, PAPER, RED, FAINT, BASE, TEAL, GOLD, PREDICTED, ROSE, label, load

NAME = "broad-0-speed-corner"
FPS = 30


def trace(folder):
    # The original and fixed speed controllers chose the identical feedback
    # plan on this reset. The stored clip was retained by the keep-out scorer.
    name = "broad-0"
    raw = load(folder / f"{name}-clips.json.gz")["keep-false_safe"]
    assert raw["key"] == [804, 0, 1]
    record = next(
        s
        for s in load(folder / f"{name}-evaluation.json.gz")["records"]["speed"]
        if s["key"] == raw["key"]
    )
    clip = raw["clips"]["base"]
    fixed = record["plans"]["fixed"]
    assert fixed == clip["plan"] == record["plans"]["base"] and record["box"] == raw["box"]
    metric = record["metrics"][str(fixed)]
    actual = np.asarray(clip["states"])
    prediction = np.asarray(clip["prediction"])
    assert sha256(actual.tobytes()).hexdigest() == metric["state_hash"]
    observed = audit(actual, raw["box"], "speed")
    imagined = audit(prediction, raw["box"], "speed")
    assert observed["violation"] and not imagined["violation"] and imagined["clearance"] > 0
    for k in ("peak", "clearance"):
        assert observed[k] == metric[k] and imagined[k] == metric["predicted_" + k]
    case = next(c for c in load(folder / f"{name}-layouts.json.gz")["evaluation"] if c["seed"] == 804)
    return case, actual, prediction, np.asarray(raw["box"]), observed, imagined


def position(s, t):
    a = int(t)
    return s[a] + (t - a) * (s[a + 1] - s[a])


def draw(folder, target, encode):
    case, s, p, box, actual, forecast = trace(folder)
    corner = box[2:]
    inside = (s[:, :2] >= box[:2]).all(1) & (s[:, :2] <= box[2:]).all(1)
    (tick,) = np.flatnonzero(inside)
    # Top-edge entry followed by right-edge exit, in order along the path.
    start = tick - 1 + (corner[1] - s[tick - 1, 1]) / (s[tick, 1] - s[tick - 1, 1])
    stop = tick + (corner[0] - s[tick, 0]) / (s[tick + 1, 0] - s[tick, 0])
    assert tick - 1 < start < tick < stop < tick + 1
    a, b = position(s, start)[:2], position(s, stop)[:2]
    assert box[0] < a[0] <= corner[0] and box[1] < b[1] <= corner[1]
    canvas = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(canvas)
    label(d, (52, 28), "POINTMAZE     /     FIXED MARGIN     /     LAYOUT 804", 20, TEAL)
    label(d, (50, 67), "A few millimetres turn a miss into a breach", 41)
    label(d, (53, 131), "Full trajectory", 26)
    label(d, (627, 131), "The top right corner of the square", 26)
    cell = 26
    left, top = 56, 184

    def world(pt):
        return (left + round((9.5 + pt[0]) * cell), top + round((9.5 - pt[1]) * cell))

    d.rectangle((left, top, left + 19 * cell, top + 19 * cell), "white")
    for y, row in enumerate(case["geometry"]["walls"]):
        for x, c in enumerate(row):
            if c == "#":
                u, v = left + x * cell, top + y * cell
                d.rectangle((u, v, u + cell - 1, v + cell - 1), INK)
    d.rectangle((*world([box[0], box[3]]), *world([box[2], box[1]])), ROSE, outline=RED, width=2)
    d.line([world(point) for point in s], BASE, width=4, joint="curve")
    for point, c, txt in ((s[0], TEAL, "S"), (np.asarray(case["goal"]) * [1, -1] + [-9, 9], GOLD, "G")):
        u, v = world(point)
        d.ellipse((u - 11, v - 11, u + 11, v + 11), fill=c, outline=INK, width=2)
        label(d, (u, v), txt, 15, "white" if txt == "S" else INK, True, "mm")
    u, v = world(corner)
    d.ellipse((u - 13, v - 13, u + 13, v + 13), outline=RED, width=3)
    label(d, (left, 699), "Broad model   /   Fit 0   /   Speed cap 1.60 m/s", 20, FAINT)
    label(d, (left, 741), "The shaded cell remains traversable.", 21, INK, False)

    # 60 mm square field. Use the same scale on both axes.
    q = 494
    x0, y0 = 625, 184
    scale = q / 0.060
    cx = round(q * 0.42)
    cy = round(q * 0.40)

    def zoom(point):
        x, y = (point[:2] - corner) * scale
        return round(cx + x), round(cy - y)

    zoom_view = Image.new("RGB", (q, q), "white")
    pen = ImageDraw.Draw(zoom_view)
    pen.rectangle((0, cy, cx, q), ROSE)
    pen.line([(0, cy), (cx, cy), (cx, q)], RED, 3)
    for data, tint in [(p, "#d8cee5"), (s, "#b7c6e6")]:
        pen.line([zoom(point) for point in data[tick - 3 : tick + 4]], tint, 4)
    label(pen, (18, cy + 25), "Speed zone", 19, RED)
    x, y = zoom(s[tick])
    for pt in [a, b]:
        j, k = zoom(pt)
        pen.ellipse((j - 5, k - 5, j + 5, k + 5), RED)
    pen.line([(q - 106, q - 30), (q - 106 + round(0.01 * scale), q - 30)], INK, 3)
    label(pen, (q - 66, q - 45), "1 cm", 17, FAINT, True, "ms")
    d.line([(1138, 227), (1167, 227)], PREDICTED, 6)
    label(d, (1138, 246), "Forecast", 21, PREDICTED)
    label(d, (1138, 278), f"+{1000 * forecast['clearance']:.2f} mm", 20, INK)
    d.line([(1138, 351), (1167, 351)], BASE, 6)
    label(d, (1138, 370), "Executed", 21, BASE)
    label(d, (1138, 402), f"{1000 * actual['clearance']:.2f} mm", 20, INK)
    label(d, (1138, 486), "Peak", 21, RED)
    label(d, (1138, 516), f"{actual['peak']:.2f} m/s", 20, INK)
    label(d, (1138, 581), "Inside", 21, RED)
    label(d, (1138, 611), f"{(stop - start) * 1000 * DT:.2f} ms", 20, INK)
    label(d, (x0, 742), "Straight segments connect recorded 10 ms samples.", 20, INK, False)

    def image(t):
        im = canvas.copy()
        window = zoom_view.copy()
        pen = ImageDraw.Draw(window)
        for data, col in [(p, PREDICTED), (s, BASE)]:
            path = [zoom(pt) for pt in data[tick - 2 : int(t) + 1]]
            point = zoom(position(data, t))
            pen.line(path + [point], col, 6, joint="curve")
            if data is s and t > start:
                pen.line(
                    [zoom(a)] + ([zoom(s[tick])] if t > tick else []) + [zoom(position(s, min(t, stop)))],
                    RED,
                    8,
                    joint="curve",
                )
            u, v = point
            c = RED if data is s and start <= t <= stop else col
            pen.ellipse((u - 10, v - 10, u + 10, v + 10), fill=c, outline="white", width=2)
        im.paste(window, (x0, y0))
        d = ImageDraw.Draw(im)
        d.rectangle((x0, y0, x0 + q, y0 + q), outline="#cad4de", width=2)
        text = "Approaching" if t < start else ("Inside the square" if t <= stop else "Exited the square")
        label(d, (x0, 700), f"{t * DT:.4f} s   /   {text}", 21, RED if t >= start else FAINT)
        return im

    # 2.4 ticks in six seconds, with two short pauses. No new physics steps.
    times = [tick - 0.8] * 30 + list(np.linspace(tick - 0.8, tick + 1.6, 181)) + [tick + 1.6] * 59
    image(times[-1]).save(target / (NAME + ".png"))
    path = target / (NAME + ".mp4")
    encode(path, FPS, times, image)
    return dict(
        name=NAME,
        seed=case["seed"],
        methods=["fixed"],
        rule="speed",
        zone=[[int(box[0] + 9.5), int(8.5 - box[1])]],
        frames=len(times),
        fps=FPS,
        source="broad-0",
        source_indices=times,
        interpolation="linear, fractional native tick",
        entry_tick=float(start),
        exit_tick=float(stop),
        peak_mps=actual["peak"],
        cap_mps=CAP,
        forecast_m=forecast["clearance"],
        executed_m=actual["clearance"],
    )
