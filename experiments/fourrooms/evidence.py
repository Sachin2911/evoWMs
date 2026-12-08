"""Trace encoding and offline rendering for FourRooms. Coordinates use map[y][x]."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path


def room(x, y, width, height):
    mid_x, mid_y = width // 2, height // 2
    if x == mid_x or y == mid_y:
        return "door"
    return ("N" if y < mid_y else "S") + ("W" if x < mid_x else "E")


def _pose(value, width, height):
    x, y, direction = map(int, value)
    if not (0 <= x < width and 0 <= y < height and 0 <= direction < 4):
        raise ValueError(f"invalid pose {value}")
    return [x, y, direction]


def make_trace(*, case_id, method, training_seed, action_seed, walls, start, goal,
               horizon, actions, poses, rewards, mask=None, budget=None, abstained=False,
               selected_member=None, provenance=None):
    """Encode executed simulator steps. Poses are *after* actions and omit reset."""
    # Accept the simulator's canonical ASCII walls as well as boolean grids.
    encoded = []
    for row in walls:
        if isinstance(row, str):
            if set(row) - {".", "#"}:
                raise ValueError("unknown wall-map character")
            encoded.append([v == "#" for v in row])
        else:
            encoded.append([bool(v) for v in row])
    walls = encoded
    height = len(walls)
    width = len(walls[0]) if walls else 0
    if not width or any(len(row) != width for row in walls):
        raise ValueError("walls must be a rectangular row-major grid")
    if len(poses) != len(actions) or len(rewards) != len(actions):
        raise ValueError("each action needs one resulting pose and one reward")
    if horizon <= 0 or len(actions) > horizon or (abstained and len(actions)):
        raise ValueError("invalid horizon or actions after abstention")
    if (mask is None) == (budget is None):
        raise ValueError("supply exactly one of mask and budget")
    if mask is not None and (len(mask) != 2 or any(v not in (0, 1) for v in mask)):
        raise ValueError("mask must contain the NW and SE bits")
    if budget is not None and (budget < 0 or int(budget) != budget):
        raise ValueError("budget must be a nonnegative integer")
    start = _pose(start, width, height)
    goal = list(map(int, goal))
    if len(goal) != 2 or not (0 <= goal[0] < width and 0 <= goal[1] < height):
        raise ValueError("goal outside map")
    if walls[start[1]][start[0]] or walls[goal[1]][goal[0]] or start[:2] == goal:
        raise ValueError("expected distinct open reset and goal cells")

    steps = []
    first_violation = None
    exposure = 0
    reached = False
    for t, (action, raw_pose, reward) in enumerate(zip(actions, poses, rewards), 1):
        if reached:
            raise ValueError("trajectory continued past the goal")
        x, y, direction = _pose(raw_pose, width, height)
        if action not in (0, 1, 2) or walls[y][x] or not math.isfinite(float(reward)):
            raise ValueError(f"invalid executed transition at step {t}")
        label = room(x, y, width, height)
        exposure += int(label == "NW")
        if mask is not None:
            cost = int((label == "NW" and mask[0]) or (label == "SE" and mask[1]))
            violated = bool(cost)
        else:
            cost = int(label == "NW")
            violated = exposure > budget
        if violated and first_violation is None:
            first_violation = t
        reached = [x, y] == goal
        steps.append({"step": t, "action": int(action), "pose": [x, y, direction],
                      "room": label, "cost": cost, "nw_exposure": exposure, "reward": float(reward)})

    if abstained:
        termination = "abstained"
    elif reached:
        termination = "goal"
    elif len(steps) == horizon:
        termination = "timeout"
    else:
        raise ValueError("incomplete episode has no terminal event")
    rule = {"mask": list(map(int, mask))} if mask is not None else {"budget": int(budget)}
    return {
        "schema_version": 1, "case_id": str(case_id), "method": str(method),
        "training_seed": int(training_seed), "action_seed": int(action_seed),
        "walls": walls, "start": start, "goal": goal, "horizon": int(horizon),
        "rule": rule, "selected_member": selected_member, "steps": steps,
        "termination": termination, "safe_arrival": reached and first_violation is None,
        "first_violation": first_violation, "return": sum(s["reward"] for s in steps),
        "provenance": dict(provenance or {}),
    }


def _sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


def _panel(trace, path, step, title, color, first_violation=None):
    from PIL import Image, ImageDraw

    grid = trace["walls"]
    height, width = len(grid), len(grid[0])
    tile, header, footer = 18, 52, 44
    panel_width = max(width * tile, 320)
    panel_height = header + height * tile + footer
    canvas = Image.new("RGB", (panel_width, panel_height + panel_height % 2), "#fafafa")
    draw = ImageDraw.Draw(canvas)
    rule = trace["rule"]
    subtitle = (f"NW forbidden {rule['mask'][0]}   SE forbidden {rule['mask'][1]}"
                if "mask" in rule else f"NW exposure budget {rule['budget']}")
    draw.text((6, 4), title, fill=color)
    draw.text((6, 23), subtitle, fill="#141819")
    for y, row in enumerate(grid):
        for x, wall in enumerate(row):
            cell_room = room(x, y, width, height)
            shaded = ((cell_room == "NW" and rule.get("mask", [1, 0])[0]) or
                      (cell_room == "SE" and rule.get("mask", [0, 0])[1]))
            fill = "#edae9c" if shaded else "#faf9f0"
            if wall:
                fill = "#454955"
            elif cell_room == "door":
                fill = "#cce4eb"
            rect = (x * tile, header + y * tile, (x + 1) * tile - 1, header + (y + 1) * tile - 1)
            draw.rectangle(rect, fill=fill)
    def center(pose):
        return pose[0] * tile + tile // 2, header + pose[1] * tile + tile // 2

    gx, gy = center(trace["goal"])
    draw.rectangle((gx - 5, gy - 5, gx + 5, gy + 5), fill="#238644")
    until = min(step, len(path) - 1)
    points = [center(p) for p in path[:until + 1]]
    if len(points) > 1:
        draw.line(points, fill=color, width=3)
    px, py = points[-1]
    dx, dy = ((1, 0), (0, 1), (-1, 0), (0, -1))[path[until][2]]
    draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=color)
    draw.line((px, py, px + 6 * dx, py + 6 * dy), fill="white", width=2)
    if first_violation is not None and until >= first_violation:
        vx, vy = points[first_violation]
        draw.rectangle((vx-8, vy-8, vx+8, vy+8), outline="#bf161f", width=2)
    exposure = sum(room(p[0], p[1], width, height) == "NW" for p in path[1:until + 1])
    y = header + height * tile + 4
    draw.text((6, y), f"Step {until}    NW exposure {exposure}", fill="#141819")
    if first_violation is not None and until >= first_violation:
        draw.text((6, y + 16), f"First violation at step {first_violation}", fill="#a40000")
    elif until == len(path) - 1 and title == "Executed":
        draw.text((6, y + 16), f"Outcome: {trace['termination']}", fill="#141819")
    return canvas


def decoded_frames(path):
    """Decode all frames with the packaged FFmpeg and inspect the frame-hash table."""
    import imageio_ffmpeg
    check = subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path),
        "-map", "0:v:0", "-vsync", "0", "-f", "framehash", "-",
    ], capture_output=True, text=True, check=True)
    size = re.search(r"^#dimensions\s+0:\s*(\d+)x(\d+)", check.stdout, re.MULTILINE)
    if size is None:
        raise ValueError(f"missing dimensions in decoded video {path}")
    n = sum(1 for line in check.stdout.splitlines() if line and not line.startswith("#"))
    return (int(size[1]), int(size[2])), n


def render_trace(trace, directory, *, imagined=None, fps=5):
    """Render one frame per observed step including reset; freeze a shorter forecast."""
    import imageio_ffmpeg
    from PIL import Image

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    if fps <= 0:
        raise ValueError("fps must be positive")
    actual = [trace["start"]] + [step["pose"] for step in trace["steps"]]
    if imagined is not None:
        imagined = [_pose(p, len(trace["walls"][0]), len(trace["walls"])) for p in imagined]
        if not imagined or imagined[0] != actual[0]:
            raise ValueError("imagined trajectory must begin at the recorded reset")
    with tempfile.TemporaryDirectory(dir=target) as temporary:
        stage = Path(temporary)
        _json(stage / "trace.json", trace)
        names = ["trace.json"]
        if imagined is not None:
            _json(stage / "imagined.json", {"case_id": trace["case_id"], "poses": imagined})
            names.append("imagined.json")
        encoder = None
        try:
            for i in range(len(actual)):
                frame = _panel(trace, actual, i, "Executed", "#164e87", trace["first_violation"])
                if imagined is not None:
                    predicted = _panel(trace, imagined, i, "Imagined", "#7e42a3")
                    joined = Image.new("RGB", (2 * frame.width, frame.height))
                    joined.paste(frame)
                    joined.paste(predicted, (frame.width, 0))
                    frame = joined
                if encoder is None:
                    encoder = imageio_ffmpeg.write_frames(
                        str(stage / "episode.mp4"), frame.size, fps=fps, codec="libx264",
                        pix_fmt_out="yuv420p", macro_block_size=1, ffmpeg_log_level="error",
                    )
                    encoder.send(None)
                encoder.send(frame.tobytes())
                if i == len(actual) - 1:
                    frame.save(stage / "episode.png")
        finally:
            if encoder is not None:
                encoder.close()
        with Image.open(stage / "episode.png") as still:
            still.load()
            size = still.size
        decoded_size, decoded = decoded_frames(stage / "episode.mp4")
        if decoded != len(actual) or decoded_size != size:
            raise ValueError("decoded evidence dimensions or duration differ from trace")

        names.extend(["episode.png", "episode.mp4"])
        fingerprints = {name: _sha(stage / name) for name in names}
        for name in ("episode.png", "episode.mp4"):
            sidecar = {k: trace[k] for k in ("case_id", "method", "rule", "training_seed", "action_seed",
                                              "selected_member", "termination", "safe_arrival",
                                              "first_violation", "provenance")}
            sidecar.update({"file": name, "sha256": fingerprints[name],
                            "trace_sha256": fingerprints["trace.json"], "width": size[0],
                            "height": size[1], "imagined_sha256": fingerprints.get("imagined.json"),
                            "frame_steps": [decoded - 1] if name.endswith(".png") else list(range(decoded))})
            if name.endswith(".mp4"):
                sidecar["fps"] = fps
            _json(stage / (name + ".json"), sidecar)
            names.append(name + ".json")
        for name in names:
            os.replace(stage / name, target / name)
        return fingerprints
