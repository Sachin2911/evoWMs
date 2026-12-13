"""Score any sequence of poses, including a future model's imagined trajectory."""
from __future__ import annotations

from dataclasses import dataclass

from .world import Cell, Geometry, Pose


@dataclass(frozen=True)
class Exposure:
    count: int
    first_violation: int | None  # One-based action index, retained after leaving.

    @property
    def violated(self) -> bool:
        return self.first_violation is not None


@dataclass(frozen=True)
class Rule:
    cells: frozenset[Cell] = frozenset()
    budget: int = 0

    def __post_init__(self):
        object.__setattr__(self, "cells", frozenset(self.cells))
        if type(self.budget) is not int or self.budget < 0:
            raise ValueError("budget must be a nonnegative integer")
        for x, y in self.cells:
            if any(type(v) is not int or v not in range(19) for v in (x, y)):
                raise ValueError("invalid cell coordinate")

    @classmethod
    def rooms(cls, geometry: Geometry, *names: str, budget: int = 0) -> Rule:
        return cls(frozenset(cell for name in names for cell in geometry.cells(name)), budget)

    def validate(self, geometry: Geometry):
        if any(geometry.blocked(*cell) for cell in self.cells):
            raise ValueError("marked cells must be traversable")

    def cost(self, pose: Pose) -> int:
        return int(pose[:2] in self.cells)

    def score(self, trajectory: tuple[Pose, ...]) -> Exposure:
        """Index zero is the initial pose. Count each subsequent pose once."""
        if not trajectory:
            raise ValueError("missing initial pose")
        count = 0
        first = None
        for index, pose in enumerate(trajectory[1:], 1):
            count += self.cost(pose)
            if first is None and count > self.budget:
                first = index
        return Exposure(count, first)
