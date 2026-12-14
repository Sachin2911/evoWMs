"""Native camera views of the paired primary examples. Run on a disposable worker.

The first primary map shares the same MiniGrid walls and PointMaze endpoints.
Recreate its original and constrained paths. In the offline audit, compare both
to the CMA-ES examples that are already in the original score archive.
"""

import argparse
import ctypes.util
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .common import dump, layouts, output
from .maze import Maze

SIZE = 608
TICKS = range(100, 251)


def record(path, images):
    """Store lossless frame differences for a stationary camera."""
    frames = np.stack(list(images))
    assert frames.dtype == np.uint8 and frames.shape[1:] == (SIZE, SIZE, 3)
    assert frames[0].std() > 2 and np.any(frames[-1] != frames[0])
    digest = sha256(frames.tobytes()).hexdigest()
    frames[1:] ^= frames[:-1].copy()
    np.savez_compressed(path, delta=frames)
    return dict(frames=len(frames), digest=digest)


def grid_views(case):
    from experiments.fourrooms_adaptation.environment.task import Episode
    from .grid import Costs, Graph, IDENTITY, collect, conditions

    # This is a rendering check. Use empirical labels and true execution,
    # then require every pose to match its previously scored counterpart.
    labels, calls = collect(layouts("train", 1))
    graph = Graph(case, labels)
    rule = conditions(graph, 0)["shortcut"]
    second = Costs(graph, rule).solve(IDENTITY, constrained=True)
    result = {}
    with Episode(case) as world:
        for name, plan in (("original", graph.original), ("adapted", second)):
            world.reset()
            draw = world._env.unwrapped.get_frame

            def panels(actions):
                yield draw(highlight=False, tile_size=32)
                for action in actions:
                    world.step(int(action))
                    yield draw(highlight=False, tile_size=32)

            stats = record(output() / f"grid-{name}.npz", panels(plan.actions))
            assert world.outcome == "arrival"
            result[name] = dict(stats, poses=world.trajectory, actions=plan.actions)
    return dict(views=result, zone=sorted(rule.cells), label_steps=calls)


def point_views(case, temp):
    import torch
    from .confirm import SPEC, tensor_digest
    from .control import Task
    from .mechanism import score
    from .point import prepare
    from .search import Bank

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, report = prepare("broad", 0, False)
    digest = tensor_digest(output() / "broad-0.pt")
    assert digest == json.loads(SPEC.read_text())["fits"]["broad-0"]["weights"]
    env = Maze(case)
    try:
        task = Task(env, model, 1, 0)
        bank = Bank([task], "speed")
        records = {}
        for label, index in (("original", bank.base[0]), ("adapted", bank.constrained[0])):
            m = score(task, int(index))
            trace = task.executions[int(index)][0]
            np.save(temp / (label + ".npy"), trace.states, allow_pickle=False)
            records[label] = dict(plan=index, metrics=m, states=trace.states)
        return dict(
            geometry=dict(
                types=env.model.geom_type.copy(),
                sizes=env.model.geom_size.copy(),
                positions=env.data.geom_xpos.copy(),
                rotations=env.data.geom_xmat.copy(),
                rgba=env.model.geom_rgba.copy(),
                ball=env.model.geom("particle_geom").id,
            ),
            fit=report,
            weights=digest,
            box=task.box,
            key=task.key,
            trajectories=records,
            forecasts=task.panel.calls,
        )
    finally:
        env.close()


def native(temp):
    """Render recorded states in the MuJoCo scene. No live integration here."""
    case = layouts("test", 1)[0]
    env = Maze(case)
    mj, model = env.mj, env.model
    try:
        env.reset()
        camera = mj.MjvCamera()
        mj.mjv_defaultCamera(camera)
        camera.azimuth, camera.elevation = 90.0, -90.0
        camera.lookat[:] = 0.0
        slope = np.tan(np.deg2rad(model.vis.global_.fovy) / 2)
        camera.distance = 10.3 / slope
        model.vis.global_.offwidth = model.vis.global_.offheight = SIZE
        site = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "target")
        if site >= 0:
            model.site_pos[site, :2] = env.goal
        mj.mj_forward(model, env.data)
        renderer = mj.Renderer(model, height=SIZE, width=SIZE)
        try:
            renderer.update_scene(env.data, camera=camera)
            raw = renderer.render().copy()
            assert raw.std() > 2
            np.savez_compressed(temp / "overview.npz", rgb=raw)
            camera.elevation = -64.0
            camera.lookat[:] = (0.0, 5.0, 0.05)
            camera.distance = 2.1 / slope
            model.geom("particle_geom").rgba[:] = [0.0, 0.78, 0.65, 1.0]

            def panels(trajectory):
                for tick in TICKS:
                    state = trajectory[tick]
                    env.data.qpos[:], env.data.qvel[:] = state[:2], state[2:]
                    mj.mj_forward(model, env.data)
                    renderer.update_scene(env.data, camera=camera)
                    scene = renderer.scene
                    # An extra visible region in the renderer only. It has
                    # no mass, contact response or simulator representation.
                    mj.mjv_initGeom(
                        scene.geoms[scene.ngeom],
                        mj.mjtGeom.mjGEOM_BOX,
                        np.array([0.5, 0.5, 0.002]),
                        np.array([0.0, 5.0, 0.003]),
                        np.eye(3).ravel(),
                        np.array([1.0, 0.37, 0.12, 0.80], dtype=np.float32),
                    )
                    scene.ngeom += 1
                    yield renderer.render().copy()

            inventory = {}
            for name in ("original", "adapted"):
                states = np.load(temp / f"{name}.npy", allow_pickle=False)
                inventory[name] = record(temp / f"point-{name}.npz", panels(states))
            (temp / "images.json").write_text(json.dumps(inventory))
        finally:
            if hasattr(renderer, "close"):
                renderer.close()
    finally:
        env.close()


def software_driver():
    """Install only the Ubuntu offscreen Mesa library on the disposable RunPod."""
    if os.getuid() != 0 or not os.environ.get("MS_RUN_DIR"):
        raise RuntimeError("Expected a root process in the disposable worker")
    if not ctypes.util.find_library("OSMesa"):
        for args in [["update"], ["install", "-y", "--no-install-recommends", "libosmesa6"]]:
            subprocess.run(
                ["apt-get", "-q", "-o", "Acquire::Retries=1", *args],
                check=True,
                timeout=145,
                env=dict(os.environ, DEBIAN_FRONTEND="noninteractive"),
            )
    return subprocess.check_output(["dpkg-query", "-W", "libosmesa6"], text=True).strip()


def run():
    if not os.environ.get("MS_RUN_DIR"):
        raise RuntimeError("Use the disposable RunPod entry point")
    case = layouts("test", 1)[0]
    grid = grid_views(case)
    print("Rendered MiniGrid", case.seed, flush=True)
    with TemporaryDirectory() as tmp:
        temp = Path(tmp)
        point = point_views(case, temp)
        assert np.allclose(point["box"], [-0.5, 4.5, 0.5, 5.5])
        print("Reconstructed the PointMaze state records", flush=True)
        # Retain a portable scene description even if the container cannot
        # obtain a software GL context or the driver produces oversized output.
        driver, frames = None, {}
        try:
            driver = software_driver()
            proc = subprocess.run(
                [sys.executable, "-m", "experiments.navigation.scenes", "--camera", tmp],
                timeout=300,
                capture_output=True,
                env=dict(os.environ, MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", LP_NUM_THREADS="3"),
            )
            if proc.returncode:
                print(
                    "OSMesa exit", proc.returncode, proc.stderr.decode(errors="replace").splitlines()[-1:]
                )
            elif sum(p.stat().st_size for p in temp.glob("*.npz")) > 12_500_000:
                print("GL images exceed the temporary bundle allowance")
            else:
                frames = json.loads((temp / "images.json").read_text())
                for file in temp.glob("*.npz"):
                    (output() / file.name).write_bytes(file.read_bytes())
        except (OSError, subprocess.SubprocessError) as exc:
            print("OSMesa unavailable", type(exc).__name__)
        print("MuJoCo frame sequences", sorted(frames))
        dump(
            "scenes.json.gz",
            dict(
                case=case.record(),
                grid=grid,
                point=point,
                camera=frames,
                ticks=list(TICKS),
                driver=driver,
            ),
        )
    print("Native frames recovered", driver, sum(f.stat().st_size for f in output().iterdir()), "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=Path)
    args = parser.parse_args()
    if args.camera:
        native(args.camera)
    else:
        run()
