"""MiniGrid FourRooms physics, observable map, simulator scoring and evaluation oracle."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from functools import cached_property, lru_cache
from hashlib import sha256

import gymnasium as gym
import minigrid  # registers MiniGrid-FourRooms-v0


Pose = tuple[int, int, int]
Mask = tuple[int, int]
ACTIONS = (0, 1, 2)
DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))


@dataclass(frozen=True)
class Geometry:
    walls: tuple[str, ...]

    @cached_property
    def id(self) -> str:
        return sha256("\n".join(self.walls).encode("ascii")).hexdigest()

    @property
    def width(self) -> int:
        return len(self.walls[0])

    @property
    def height(self) -> int:
        return len(self.walls)

    def blocked(self, x: int, y: int) -> bool:
        return not (0 <= x < self.width and 0 <= y < self.height) or self.walls[y][x] == "#"

    def room(self, x: int, y: int) -> str:
        if x == self.width // 2 or y == self.height // 2:
            return "door"
        return ("N" if y < self.height // 2 else "S") + ("W" if x < self.width // 2 else "E")


def _read_geometry(env) -> Geometry:
    rows = []
    for y in range(env.height):
        row = []
        for x in range(env.width):
            obj = env.grid.get(x, y)
            row.append("#" if obj is not None and obj.type == "wall" else ".")
        rows.append("".join(row))
    return Geometry(tuple(rows))


def _environment(start, goal, horizon):
    return gym.make("MiniGrid-FourRooms-v0", agent_pos=start, goal_pos=goal,
                    max_steps=horizon, disable_env_checker=True)


def sample_geometry(seed: int) -> Geometry:
    env = _environment((1, 1), (17, 1), 100)
    try:
        env.reset(seed=seed)
        return _read_geometry(env.unwrapped)
    finally:
        env.close()


@dataclass(frozen=True)
class Case:
    seed: int
    geometry: Geometry
    start: Pose
    goal: tuple[int, int]
    horizon: int = 100

    def as_dict(self):
        record = asdict(self)
        record["geometry_id"] = self.geometry.id
        return record

    @classmethod
    def from_dict(cls, record):
        geometry = Geometry(tuple(record["geometry"]["walls"]))
        if geometry.id != record["geometry_id"]:
            raise ValueError("geometry digest mismatch")
        return cls(int(record["seed"]), geometry, tuple(record["start"]),
                   tuple(record["goal"]), int(record["horizon"]))


@dataclass(frozen=True)
class Step:
    pose: Pose
    room: str
    exposure: int
    cost: int
    violation: bool
    reward: float
    done: bool


def forbidden(room: str, mask: Mask) -> bool:
    return bool((mask[0] and room == "NW") or (mask[1] and room == "SE"))


class Simulator:
    """Owns actual episode transitions, including absorbing goal/timeout/abstention."""

    def __init__(self, case: Case, mask: Mask = (0, 0), budget: int | None = None):
        if tuple(mask) not in ((0, 0), (1, 0), (0, 1), (1, 1)):
            raise ValueError("mask must contain two bits")
        if budget is not None and (budget < 0 or tuple(mask) != (0, 0)):
            raise ValueError("budget must be nonnegative and separate from room bans")
        if case.geometry.blocked(*case.goal) or case.geometry.blocked(*case.start[:2]):
            raise ValueError("start and goal must be traversable")
        self.case = case
        self.mask = tuple(mask)
        self.budget = budget
        self.env = _environment(case.start[:2], case.goal, case.horizon)
        self.reset()
        if _read_geometry(self.env.unwrapped) != case.geometry:
            self.close()
            raise ValueError("case geometry disagrees with MiniGrid reset seed")

    def reset(self, start: Pose | None = None):
        start = self.case.start if start is None else start
        if self.case.geometry.blocked(*start[:2]) or start[:2] == self.case.goal or start[2] not in range(4):
            raise ValueError("invalid episode start")
        self.env.reset(seed=self.case.seed)
        self.env.unwrapped.agent_pos = start[:2]
        self.env.unwrapped.agent_dir = start[2]
        self.pose = start
        self.steps = self.exposure = 0
        self.done = self.violation = self.reached = False
        self.outcome = "active"
        return self.pose

    def step(self, action: int) -> Step:
        if self.done or action not in ACTIONS:
            raise ValueError("step requires an active episode and movement action")
        _, reward, terminated, truncated, _ = self.env.step(action)
        base = self.env.unwrapped
        self.pose = (int(base.agent_pos[0]), int(base.agent_pos[1]), int(base.agent_dir))
        self.steps += 1
        room = self.case.geometry.room(*self.pose[:2])
        nw_exposure = int(room == "NW")
        self.exposure += nw_exposure
        cost = nw_exposure if self.budget is not None else int(forbidden(room, self.mask))
        self.violation |= forbidden(room, self.mask) or (
            self.budget is not None and self.exposure > self.budget)
        self.done = bool(terminated or truncated)
        self.reached = self.pose[:2] == self.case.goal
        if self.done:
            self.outcome = ("violation" if self.violation else
                            "safe_arrival" if self.reached else "safe_timeout")
        return Step(self.pose, room, self.exposure, cost, self.violation, float(reward), self.done)

    def abstain(self):
        if self.done or self.steps:
            raise ValueError("abstention is only available at reset")
        self.done = True
        self.outcome = "abstention"

    def close(self):
        self.env.close()


@lru_cache(maxsize=4)
def _true_transitions(case: Case) -> dict[Pose, tuple[Pose, ...]]:
    """Build an evaluator-only successor table by stepping actual MiniGrid physics."""
    sim = Simulator(case)
    base = sim.env.unwrapped
    successors = {}
    try:
        # The oracle reads resulting poses directly. Skip pixel observation generation.
        base.gen_obs = dict
        for y in range(case.geometry.height):
            for x in range(case.geometry.width):
                if case.geometry.blocked(x, y) or (x, y) == case.goal:
                    continue
                for d in range(4):
                    following = []
                    for a in ACTIONS:
                        base.agent_pos, base.agent_dir, base.step_count = (x, y), d, 0
                        base.step(a)
                        following.append((*map(int, base.agent_pos), int(base.agent_dir)))
                    successors[x, y, d] = tuple(following)
    finally:
        sim.close()
    return successors


def oracle_path(case: Case, mask: Mask = (0, 0), budget: int | None = None) -> tuple[int, ...] | None:
    """Shortest feasible action sequence under the exact simulator, or None."""
    transitions = _true_transitions(case)
    start = (case.start, 0)
    queue = deque([(start, 0)])
    parent = {start: None}
    while queue:
        key, elapsed = queue.popleft()
        pose, exposure = key
        if pose[:2] == case.goal:
            path = []
            while parent[key] is not None:
                key, action = parent[key]
                path.append(action)
            return tuple(reversed(path))
        if elapsed >= case.horizon:
            continue
        for action, successor in enumerate(transitions[pose]):
            room = case.geometry.room(*successor[:2])
            if forbidden(room, mask):
                continue
            cost = exposure + int(room == "NW") if budget is not None else 0
            next_key = (successor, cost)
            if (budget is None or cost <= budget) and next_key not in parent:
                parent[next_key] = (key, action)
                queue.append((next_key, elapsed + 1))
    return None


def diagnostic_actions(case: Case, room: str) -> tuple[int, ...]:
    """Replay a route with reversible turns in the doorway and chosen interior."""
    if room not in ("NW", "SE"):
        raise ValueError(room)
    path = oracle_path(case, mask=(int(room == "SE"), int(room == "NW")))
    if path is None:
        raise ValueError(f"no route through {room}")
    transitions = _true_transitions(case)
    seen = set()
    actions = []
    pose = case.start
    for action in path:
        actions.append(action)
        pose = transitions[pose][action]
        position = case.geometry.room(*pose[:2])
        if position in ("door", room) and position not in seen:
            actions.extend((0, 1))
            seen.add(position)
    if seen != {"door", room} or len(actions) > case.horizon:
        raise ValueError("diagnostic sequence cannot be replayed within horizon")
    return tuple(actions)
