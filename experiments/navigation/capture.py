"""Recover full trajectories for two known follow-up cases on a rendering worker.

Only states for visualisation are added. The archived follow-up already holds
the scores, actions and exact hashes of these trajectories. No selector is fit.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .common import dump, layouts, output
from .confirm import CASES, OFFSET, SPEC, guarded, tensor_digest
from .maze import Maze


def native_point(target):
    """Try MuJoCo's native renderer in a separate process for headless drivers."""
    case = layouts("test", 1)[0]
    env = Maze(case)
    try:
        mj, model = env.mj, env.model
        env.reset()
        site = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "target")
        if site >= 0:
            model.site_pos[site, :2] = env.goal
        mj.mj_forward(model, env.data)
        cam = mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        cam.lookat[:] = (0.0, 0.0, 0.0)
        cam.distance = 10.4 / np.tan(np.deg2rad(model.vis.global_.fovy) * 0.5)
        cam.azimuth, cam.elevation = 90, -90
        model.vis.global_.offwidth = model.vis.global_.offheight = 760
        with mj.Renderer(model, height=760, width=760) as renderer:
            renderer.update_scene(env.data, camera=cam)
            image = renderer.render().copy()
        assert image.shape == (760, 760, 3) and image.std() > 2
        np.save(target, image, allow_pickle=False)
    finally:
        env.close()


def original_views():
    from experiments.fourrooms_adaptation.environment.task import Episode

    case = layouts("test", 1)[0]
    with Episode(case) as env:
        grid = env._env.unwrapped.get_frame(highlight=False, tile_size=40, agent_pov=False)
        assert grid.shape == (760, 760, 3)
    views = {"minigrid": grid}
    backend = None
    with TemporaryDirectory() as temp:
        for driver in ("egl", "osmesa"):
            # Lack of an offscreen GL driver must not lose the physical traces.
            path = Path(temp) / f"{driver}.npy"
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "experiments.navigation.capture", "--native", str(path)],
                    env=dict(os.environ, MUJOCO_GL=driver, PYOPENGL_PLATFORM=driver),
                    capture_output=True,
                    timeout=40,
                )
            except subprocess.TimeoutExpired:
                continue
            if proc.returncode == 0 and path.is_file():
                views["pointmaze"] = np.load(path, allow_pickle=False)
                backend = driver
                break
    np.savez_compressed(output() / "native.npz", **views)
    print("Native initial views", list(views), backend, flush=True)
    return dict(case=case.record(), views=sorted(views), driver=backend)


def record(keys):
    import torch
    from .control import Task
    from .mechanism import score
    from .point import prepare
    from .search import Bank

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cases = {c.seed: c for c in layouts("test", OFFSET + CASES)[OFFSET:]}
    model, report = prepare("broad", 0, False)
    digest = tensor_digest(output() / "broad-0.pt")
    assert digest == json.loads(SPEC.read_text())["fits"]["broad-0"]["weights"]
    clips = []
    for seed, side, placement in keys:
        case = cases[seed]
        maze = Maze(case)
        try:
            task = Task(maze, model, side, placement)
            bank = Bank([task], "speed")
            choices = {"constrained": int(bank.constrained[0]), "guarded": int(guarded(bank)[0])}
            recordings = {}
            for name, plan in choices.items():
                metrics = score(task, plan)
                trace = task.executions[plan][0]
                recordings[name] = dict(
                    metrics=metrics,
                    plan=plan,
                    states=trace.states,
                    prediction=task.panel.states[plan, : task.panel.steps[plan] + 1],
                )
            clips.append(
                dict(
                    case=case.record(),
                    key=task.key,
                    forecasts=task.panel.calls,
                    box=task.box,
                    clips=recordings,
                )
            )
            print("Recorded", task.key, choices, flush=True)
        finally:
            maze.close()
    dump("captures.json.gz", dict(fit=report, weights=digest, examples=clips, native=original_views()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--trial", nargs=3, action="append", type=int, metavar=("SEED", "SIDE", "PLACEMENT")
    )
    group.add_argument("--native", type=Path)
    args = parser.parse_args()
    if args.native is not None:
        native_point(args.native)
    else:
        record(args.trial)
