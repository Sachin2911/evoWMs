"""Finite-horizon velocity MPC, with an outer choice over closed-loop plans."""

from dataclasses import dataclass
from time import perf_counter
import numpy as np

from .maze import HORIZON, REPEAT, RADIUS, CAP, sweep, audit, zones

# Cruise speed, distance from boundary to begin braking, target speed,
# lateral offset of the mid-room waypoint. First two choices are rule blind.
PROFILES = np.array(
    [
        (3.6, 0.0, 3.6, 0.0),
        (2.7, 0.0, 2.7, 0.0),
        (3.6, 0.18, 1.55, 0.0),
        (3.6, 0.32, 1.55, 0.0),
        (3.6, 0.52, 1.55, 0.0),
        (3.6, 0.75, 1.4, 0.0),
        (3.6, 1.0, 1.15, 0.0),
        (2.7, 0.65, 1.35, 0.0),
        (3.6, 0.0, 3.6, 0.65),
        (3.6, 0.0, 3.6, -0.65),
        (3.6, 0.0, 3.6, 1.1),
        (3.6, 0.0, 3.6, -1.1),
    ]
)
SIZE = len(PROFILES)
PLANS = 2 * SIZE


class SimulatorModel:
    """Planning-only MuJoCo states. Never step the live task during prediction."""

    members = 1

    def __init__(self, maze):
        self.mj, self.model = maze.mj, maze.model
        self.data = self.mj.MjData(self.model)
        self.calls = 0

    def predict(self, states, forces, walls):
        d, m, mj = self.data, self.model, self.mj
        out = np.empty((*states.shape[:-1], REPEAT, 4))
        for state, force, steps in zip(
            states.reshape(-1, 4), forces.reshape(-1, 2), out.reshape(-1, REPEAT, 4)
        ):
            mj.mj_resetData(m, d)
            d.qpos[:], d.qvel[:], d.ctrl[:] = state[:2], state[2:], force
            for i in range(REPEAT):
                if abs(d.qvel[0]) > 5 or abs(d.qvel[1]) > 5:
                    d.qvel[:] = np.clip(d.qvel, -5, 5)
                mj.mj_step(m, d)
                steps[i, :2], steps[i, 2:] = d.qpos, d.qvel
            self.calls += 1
        return out


def waypoints(maze):
    routes = []
    for route in maze.routes:
        axis = route[3] - route[2]
        normal = np.array([axis[1], -axis[0]]) / max(np.linalg.norm(axis), 1.0)
        for offset in PROFILES[:, 3]:
            mid = np.clip(
                (route[2] + route[3]) / 2 + offset * normal,
                np.minimum(route[2], route[3]) - 1,
                np.maximum(route[2], route[3]) + 1,
            )
            mid = np.sign(route[2]) * np.clip(mid * np.sign(route[2]), 1.0, 8.0)
            # Zero-offset plans take the direct segment, with a duplicate waypoint.
            routes.append(np.insert(route, 3, mid if offset else route[2], axis=0))
    return np.asarray(routes)


def drive(model, walls, state, route, cursor, profiles, box):
    """Recede by one control interval. Score three forces over ten native steps.

    The outer planner forecasts this feedback law with the same mean predictor
    that is queried at deployment. Each branch retains all members for risk.
    """
    idx = np.arange(len(state))
    for _ in range(4):
        delta = route[idx, cursor] - state[:, :2]
        advance = (cursor < route.shape[1] - 1) & ((delta**2).sum(1) < 0.24**2)
        if not advance.any():
            break
        cursor = cursor + advance
    delta = route[idx, cursor] - state[:, :2]
    clearance = np.maximum(box[:2] - state[:, :2], state[:, :2] - box[2:]).max(1)
    speed = np.where(clearance <= profiles[:, 1], profiles[:, 2], profiles[:, 0])
    target = delta * np.minimum(7.0, speed / np.maximum(1e-9, np.linalg.norm(delta, axis=1)))[:, None]
    u = (target - state[:, 2:]) * 0.425 + target * 0.01
    proposals = (u[:, None] * np.array([1.0, 0.8, 1.2])[None, :, None]).clip(-1.0, 1.0)
    shape = (model.members, len(state), 3)
    pred = model.predict(
        np.broadcast_to(state[:, None], (*shape, 4)), np.broadcast_to(proposals, (*shape, 2)), walls
    )
    error = pred[..., -1, 2:] - target[:, None]
    choice = np.mean(np.sum(error * error, axis=-1), axis=0).argmin(1)
    return proposals[idx, choice], cursor, pred[:, idx, choice]


@dataclass
class Panel:
    goal: np.ndarray
    steps: np.ndarray
    clearance: np.ndarray
    peak: np.ndarray
    uncertainty: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    calls: int
    ms: float

    def risk(self, rule):
        return self.peak - CAP if rule == "speed" else -self.clearance


class Task:
    def __init__(self, maze, ensemble, side, placement):
        from .dynamics import wall_array

        self.maze = maze
        self.model = SimulatorModel(maze) if ensemble is None else ensemble
        self.side = side
        self.placement = placement
        self.box = zones(maze.routes[side])[placement]
        self.routes = waypoints(maze)
        self.profiles = np.tile(PROFILES, (2, 1))
        self.walls = wall_array(maze.case)
        self.key = (maze.case.seed, side, placement)
        self.executions = {}
        self.panel = self.forecast()

    def forecast(self):
        start = perf_counter()
        before = self.model.calls
        states = np.empty((PLANS, HORIZON * REPEAT + 1, 4))
        states[:, 0] = self.maze.initial
        actions = np.zeros((PLANS, HORIZON, 2))
        cursor = np.zeros(PLANS, dtype=int)
        steps = np.full(PLANS, HORIZON * REPEAT, dtype=int)
        goal = np.zeros(PLANS, dtype=bool)
        uncertainty = np.zeros(PLANS)
        for t in range(HORIZON):
            ids = np.flatnonzero(~goal)
            if not len(ids):
                break
            k = t * REPEAT
            act, cursor[ids], pred = drive(
                self.model,
                self.walls,
                states[ids, k],
                self.routes[ids],
                cursor[ids],
                self.profiles[ids],
                self.box,
            )
            mean = pred.mean(0)
            states[ids, k + 1 : k + 1 + REPEAT] = mean
            actions[ids, t] = act
            near = np.linalg.norm(mean[..., :2] - self.box[:2] - 0.5, axis=-1) < 1.4
            spread = np.linalg.norm(pred.std(0)[..., 2:], axis=-1)
            uncertainty[ids] = np.maximum(uncertainty[ids], (near * spread).max(1))
            hit = ((mean[..., :2] - self.maze.goal) ** 2).sum(-1) <= RADIUS**2
            done = hit.any(axis=1)
            goal[ids[done]] = True
            steps[ids[done]] = k + 1 + hit[done].argmax(1)
        # Avoid counting the trailing portion of a control interval after arrival.
        final = states[np.arange(PLANS), steps]
        for i, end in enumerate(steps):
            states[i, end + 1 :] = final[i]
        _, speed, distance = sweep(states[:, :-1], states[:, 1:], self.box)
        if not np.isfinite(states).all():
            raise ValueError("nonfinite rollout")
        return Panel(
            goal,
            steps,
            distance.min(1),
            speed.max(1),
            uncertainty,
            states,
            actions,
            self.model.calls - before,
            (perf_counter() - start) * 1000,
        )

    def execute(self, plan, *, fresh=False):
        """Memoize deterministic MPC calls. Verification always integrates a fresh episode."""
        plan = int(plan)
        if plan in self.executions:
            trace, calls, ms = self.executions[plan]
            if not fresh:
                return trace, calls, ms

            def replay(s, t):
                if not np.array_equal(s, trace.states[t * REPEAT]):
                    raise ValueError("cached feedback state mismatch")
                return trace.actions[t]

            new = self.maze.rollout(replay)
            if not np.array_equal(new.states, trace.states):
                raise ValueError("non-deterministic physical replay")
            return new, 0, ms
        start = perf_counter()
        cursor = np.zeros(1, dtype=int)
        before = self.model.calls

        def controller(state, t):
            nonlocal cursor
            u, cursor, _ = drive(
                self.model,
                self.walls,
                state[None],
                self.routes[[plan]],
                cursor,
                self.profiles[[plan]],
                self.box,
            )
            return u[0]

        trace = self.maze.rollout(controller)
        record = (trace, self.model.calls - before, (perf_counter() - start) * 1000)
        self.executions[plan] = record
        return record

    def measure(self, plan, rule, *, fresh=False):
        trace, calls, ms = self.execute(plan, fresh=fresh)
        scored = audit(trace.states, self.box, rule)
        return dict(
            scored,
            goal=trace.reached,
            safe=trace.reached and not scored["violation"],
            ticks=len(trace.states) - 1,
            decisions=len(trace.actions),
            calls=calls,
            ms=ms,
        )
