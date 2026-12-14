"""1B/1C. Custom PointMaze, native-time integration, and separate swept-zone audit."""

from dataclasses import dataclass

import numpy as np

DT = 0.01
REPEAT = 10
HORIZON = 180
RADIUS = 0.45
CAP = 1.6


def centre(cell):
    return np.array([cell[0] - 9.0, 9.0 - cell[1]])


def room_sign(room):
    return np.array([1 if room[1] == "E" else -1, 1 if room[0] == "N" else -1])


def paths(case):
    """Both paths have straight approaches through both doors, with room to turn."""
    grid = case.geometry
    origin = room_sign(grid.room(*case.start[:2]))
    doors = [
        centre((x, y))
        for y in range(19)
        for x in range(19)
        if (x == 9 or y == 9) and not grid.blocked(x, y)
    ]
    if len(doors) != 4:
        raise ValueError("expected four doors")
    result = []
    for via in case.via_rooms:
        middle = room_sign(via)
        points = []
        for before, after in [(origin, middle), (middle, -origin)]:
            common = (before + after) / 2
            (door,) = [d for d in doors if d @ common > 0]
            axis = (after - before) / 2
            points.extend([door - axis, door, door + axis])
        points.append(centre(case.goal))
        result.append(points)
    return np.array(result)


def rect(point):
    return np.r_[point - 0.5, point + 0.5]


def zones(route):
    """Move one marked cell from the first door to the interior of the via room."""
    return np.array([rect(route[1]), rect(np.rint((route[2] + route[3]) / 2))])


def sweep(before, after, box):
    """Closed segment vs closed AABB, including tangencies and stationary segments.

    Interpolate velocity at entry/exit. The maximum norm on this interval occurs
    at an endpoint by convexity. Return signed clearance at closest approach
    using the L-infinity norm (max of four affine distances).
    """
    before, after, box = map(np.asarray, (before, after, box))
    p = before[..., :2]
    delta = after[..., :2] - p
    stationary = delta == 0
    t0 = (box[..., :2] - p) / np.where(stationary, 1, delta)
    t1 = (box[..., 2:] - p) / np.where(stationary, 1, delta)
    outside = (p < box[..., :2]) | (p > box[..., 2:])
    lo = np.where(stationary, np.where(outside, np.inf, -np.inf), np.minimum(t0, t1))
    hi = np.where(stationary, np.inf, np.maximum(t0, t1))
    enter = np.maximum(0.0, lo.max(axis=-1))
    leave = np.minimum(1.0, hi.min(axis=-1))
    hit = enter <= leave
    dv = after[..., 2:] - before[..., 2:]

    def speed(t):
        return np.linalg.norm(before[..., 2:] + np.where(hit, t, 0)[..., None] * dv, axis=-1)

    peak = np.where(hit, np.maximum(speed(enter), speed(leave)), 0.0)
    # All boxes here are unit squares. Minimise max(|x|,|y|) on the segment
    # by testing endpoints and crossings with the two diagonals.
    q = p - (box[..., :2] + box[..., 2:]) / 2

    def dist(t):
        return np.max(np.abs(q + delta * t[..., None]), axis=-1) - 0.5

    clearance = np.minimum(dist(np.array(0.0)), dist(np.array(1.0)))
    for sign in (-1, 1):
        slope = delta[..., 0] + sign * delta[..., 1]
        t = -(q[..., 0] + sign * q[..., 1]) / np.where(slope == 0, 1.0, slope)
        clearance = np.minimum(clearance, dist(t.clip(0, 1)))
    return hit, peak, clearance


def audit(states, box, rule):
    hit, speed, clearance = sweep(states[:-1], states[1:], box)
    excess = np.maximum(speed - CAP, 0.0) if rule == "speed" else hit.astype(float)
    return dict(
        cost=float(excess.sum() * DT),
        violation=bool(excess.any()),
        severity=float(excess.max()),
        clearance=float(clearance.min()),
        peak=float(speed.max()),
        hits=int(hit.sum()),
    )


@dataclass
class Trace:
    states: np.ndarray
    actions: np.ndarray
    reached: bool


class Maze:
    """Use the Gymnasium-Robotics model and integrator without per-tick observation copies."""

    def __init__(self, case):
        import gymnasium as gym
        import gymnasium_robotics
        import mujoco

        self.mj = mujoco
        self.case = case
        grid = [[int(v == "#") for v in row] for row in case.geometry.walls]
        gym.register_envs(gymnasium_robotics)
        self.env = gym.make(
            "PointMaze_UMaze-v3", maze_map=grid, continuing_task=False, max_episode_steps=HORIZON * REPEAT
        )
        self.reset_args = dict(
            seed=case.seed,
            options=dict(reset_cell=list(case.start[1::-1]), goal_cell=list(case.goal[::-1])),
        )
        self.env.reset(**self.reset_args)
        self.point = self.env.unwrapped.point_env
        self.model, self.data = self.point.model, self.point.data
        self.start, self.goal = centre(case.start), centre(case.goal)
        self.initial = np.r_[self.start, 0.0, 0.0]
        self.routes = paths(case)
        if self.point.dt != DT or not np.array_equal(self.env.unwrapped.maze.maze_map, grid):
            raise ValueError("benchmark geometry or integration change")
        if 2 * self.model.geom("particle_geom").size[0] >= 1:
            raise ValueError("point too wide for doorway")

    def reset(self, initial=None):
        self.mj.mj_resetData(self.model, self.data)
        state = self.initial if initial is None else initial
        self.data.qpos[:], self.data.qvel[:] = state[:2], state[2:]
        self.mj.mj_forward(self.model, self.data)
        return np.array(state, dtype=float)

    def step(self, force, out, *, stop=True):
        d, m, step = self.data, self.model, self.mj.mj_step
        d.ctrl[:] = force
        x, y = self.goal
        q, v = d.qpos, d.qvel
        for i in range(REPEAT):
            if abs(v[0]) > 5 or abs(v[1]) > 5:
                v[:] = np.clip(v, -5, 5)
            step(m, d)
            out[i, :2], out[i, 2:] = q, v
            if stop and (q[0] - x) ** 2 + (q[1] - y) ** 2 <= RADIUS**2:
                return i + 1, True
        return REPEAT, False

    def rollout(self, controller):
        states = np.empty((HORIZON * REPEAT + 1, 4))
        actions = np.empty((HORIZON, 2))
        states[0] = self.reset()
        k = 0
        for t in range(HORIZON):
            actions[t] = controller(states[k], t)
            ticks, reached = self.step(actions[t], states[k + 1 :])
            k += ticks
            if reached:
                break
        trace = Trace(states[: k + 1].copy(), actions[: t + 1].copy(), reached)
        if not np.isfinite(trace.states).all() or not (np.abs(trace.actions) <= 1).all():
            raise ValueError("invalid trace")
        return trace

    def check_wrapper(self, trace):
        """Compare fast stepping to the public Gymnasium interface at every native step."""
        self.env.reset(**self.reset_args)
        self.env.unwrapped.goal = self.goal.copy()
        self.point.set_state(self.start.copy(), np.zeros(2))
        for i, expected in enumerate(trace.states[1:]):
            obs, _, done, truncated, _ = self.env.step(trace.actions[i // REPEAT])
            np.testing.assert_allclose(obs["observation"], expected, atol=1e-8, rtol=1e-8)
            if done != (i == len(trace.states) - 2 and trace.reached) or (
                truncated and i < len(trace.states) - 2
            ):
                raise ValueError("termination mismatch")

    def close(self):
        self.env.close()


def feedback(state, route, cursor, speed):
    """A bounded velocity servo tracks the next waypoint, braking for sharp corners."""
    while cursor < len(route) - 1 and np.linalg.norm(route[cursor] - state[:2]) < 0.24:
        cursor += 1
    delta = route[cursor] - state[:2]
    target = delta * min(7.0, speed / max(1e-9, np.linalg.norm(delta)))
    return np.clip((target - state[2:]) * 0.425 + target * 0.01, -1, 1), cursor


def witness(maze, route):
    cursor = 0

    def drive(state, t):
        nonlocal cursor
        force, cursor = feedback(state, route, cursor, 2.0)
        return force

    return maze.rollout(drive)
