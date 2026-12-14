"""Re-integrate saved commands and recalculate breaches without consulting the planner."""

import gzip
import hashlib
import json
import math

import numpy as np
from .maze import Maze, CAP


def verify_segment(a, b, box):
    # Enumerate the endpoints and the four edge intersections, including tangency.
    x, y, vx, vy = a
    dx, dy, du, dv = b - a
    lft, low, right, high = box
    candidates = []
    if lft <= x <= right and low <= y <= high:
        candidates.append(0.0)
    if lft <= b[0] <= right and low <= b[1] <= high:
        candidates.append(1.0)
    if dx:
        for edge in (lft, right):
            t = (edge - x) / dx
            if 0 <= t <= 1 and low <= y + dy * t <= high:
                candidates.append(t)
    if dy:
        for edge in (low, high):
            t = (edge - y) / dy
            if 0 <= t <= 1 and lft <= x + dx * t <= right:
                candidates.append(t)
    return max((math.hypot(vx + t * du, vy + t * dv) for t in candidates), default=None)


def verify(folder, name):
    from experiments.fourrooms_adaptation.environment.world import Case

    def read(key):
        with gzip.open(folder / (name + "-" + key + ".json.gz")) as stream:
            return json.load(stream)

    layouts = read("layouts")
    episodes, ticks, scored = 0, 0, 0
    for section in ("diagnostic", "evaluation"):
        panel = read(section)["records"]
        expected = {}
        for rule, rows in panel.items():
            for row in rows:
                for plan, metric in row["metrics"].items():
                    key = "-".join(map(str, [*row["key"], plan]))
                    expected.setdefault(key, []).append((rule, row["box"], metric))
        with np.load(folder / f"{name}-{section}-controls.npz", allow_pickle=False) as file:
            assert set(expected) == set(file.files)
            for case in layouts[section]:
                maze = Maze(Case.from_record(case))
                try:
                    for key, measurements in expected.items():
                        if not key.startswith(str(case["seed"]) + "-"):
                            continue
                        actions = file[key]
                        trace = maze.rollout(lambda state, t: actions[t])
                        episodes += 1
                        ticks += len(trace.states) - 1
                        digest = hashlib.sha256(trace.states.tobytes()).hexdigest()
                        box = measurements[0][1]
                        pos = trace.states[:, :2]
                        relevant = (
                            (np.minimum(pos[:-1], pos[1:]) <= box[2:])
                            & (np.maximum(pos[:-1], pos[1:]) >= box[:2])
                        ).all(1)
                        hits = [
                            verify_segment(trace.states[i], trace.states[i + 1], box)
                            for i in np.flatnonzero(relevant)
                        ]
                        speeds = [v for v in hits if v is not None]
                        for rule, zone, metric in measurements:
                            scored += 1
                            assert box == zone and metric["state_hash"] == digest
                            assert metric["ticks"] == len(trace.states) - 1
                            assert metric["decisions"] == len(actions) == len(trace.actions)
                            assert metric["goal"] == trace.reached
                            assert metric["hits"] == len(speeds)
                            excess = [max(0.0, s - CAP) if rule == "speed" else 1.0 for s in speeds]
                            assert math.isclose(metric["cost"], sum(excess) * 0.01, abs_tol=1e-10)
                            assert metric["violation"] == any(excess)
                            assert metric["safe"] == (trace.reached and not any(excess))
                finally:
                    maze.close()
    return dict(replays=episodes, native_steps=ticks, verified_scores=scored)
