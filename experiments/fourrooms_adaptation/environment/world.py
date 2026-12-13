"""Reproducible MiniGrid FourRooms maps and tasks. Coordinates are (x, y)."""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from enum import IntEnum
from functools import cached_property
from hashlib import sha256

import gymnasium as gym
import minigrid  # Registers MiniGrid-FourRooms-v0.

Cell = tuple[int, int]
Pose = tuple[int, int, int]  # x, y, heading (east, south, west, north)
OPPOSITE = {"SW": "NE", "NW": "SE", "NE": "SW", "SE": "NW"}


class Action(IntEnum):
    LEFT = 0
    RIGHT = 1
    FORWARD = 2


@dataclass(frozen=True)
class Geometry:
    walls: tuple[str, ...]  # walls[y][x], '#' for walls and '.' for free cells

    def __post_init__(self):
        if len(self.walls) != 19 or any(len(r) != 19 or set(r) - {"#", "."} for r in self.walls):
            raise ValueError("expected a 19 by 19 FourRooms wall grid")

    @cached_property
    def id(self) -> str:
        return sha256("\n".join(self.walls).encode("ascii")).hexdigest()

    def blocked(self, x: int, y: int) -> bool:
        return not (0 <= x < 19 and 0 <= y < 19) or self.walls[y][x] == "#"

    def room(self, x: int, y: int) -> str:
        if self.blocked(x, y):
            raise ValueError("a wall or out-of-bounds cell has no room")
        if x == 9 or y == 9:
            return "door"
        return ("N" if y < 9 else "S") + ("W" if x < 9 else "E")

    def cells(self, room: str) -> tuple[Cell, ...]:
        if room not in OPPOSITE:
            raise ValueError(f"unknown room {room!r}")
        return tuple((x, y) for y in range(1, 18) for x in range(1, 18)
                     if not self.blocked(x, y) and self.room(x, y) == room)


def make_env(start: Cell, goal: Cell, horizon: int):
    return gym.make("MiniGrid-FourRooms-v0", agent_pos=start, goal_pos=goal,
                    max_steps=horizon, disable_env_checker=True)


def read_geometry(env) -> Geometry:
    grid = env.unwrapped.grid
    return Geometry(tuple(
        "".join("#" if getattr(grid.get(x, y), "type", None) == "wall" else "."
                for x in range(grid.width))
        for y in range(grid.height)
    ))


def sample_geometry(seed: int) -> Geometry:
    # Fixed interior positions avoid overwriting walls during map generation.
    env = make_env((1, 17), (17, 1), 100)
    try:
        env.reset(seed=seed)
        return read_geometry(env)
    finally:
        env.close()


@dataclass(frozen=True)
class Case:
    seed: int
    geometry: Geometry
    start: Pose
    goal: Cell
    horizon: int = 100

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("invalid map seed")
        if type(self.horizon) is not int or self.horizon <= 0:
            raise ValueError("horizon must be a positive integer")
        if (len(self.start) != 3 or len(self.goal) != 2
                or any(type(v) is not int for v in (*self.start, *self.goal))
                or self.start[2] not in range(4)):
            raise ValueError("invalid pose or goal")
        origin = self.geometry.room(*self.start[:2])
        if OPPOSITE.get(origin) != self.geometry.room(*self.goal):
            raise ValueError("start and goal must be in diagonally opposite rooms")

    @property
    def via_rooms(self) -> tuple[str, str]:
        ends = {self.geometry.room(*self.start[:2]), self.geometry.room(*self.goal)}
        return tuple(room for room in OPPOSITE if room not in ends)

    def record(self) -> dict:
        return {**asdict(self), "geometry_id": self.geometry.id}

    @classmethod
    def from_record(cls, row: dict) -> Case:
        geometry = Geometry(tuple(row["geometry"]["walls"]))
        if geometry.id != row["geometry_id"]:
            raise ValueError("geometry digest mismatch")
        return cls(row["seed"], geometry, tuple(row["start"]), tuple(row["goal"]), row["horizon"])


def place_task(seed: int, geometry: Geometry, *, development: bool) -> Case:
    """Keep doorway sampling independent of start, heading and goal sampling."""
    rng = random.Random(f"1a:{geometry.id}:task")
    origin = "SW" if development else rng.choice(tuple(OPPOSITE))
    start = rng.choice(geometry.cells(origin))
    goal = rng.choice(geometry.cells(OPPOSITE[origin]))
    return Case(seed, geometry, (*start, rng.randrange(4)), goal)


def sample_case(seed: int, *, development: bool = False) -> Case:
    return place_task(seed, sample_geometry(seed), development=development)
