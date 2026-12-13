"""Observable task state and execution. No hazard information enters MiniGrid."""
from __future__ import annotations

from dataclasses import dataclass

from .world import Action, Case, Cell, Geometry, Pose, make_env, read_geometry


@dataclass(frozen=True)
class Observation:
    geometry: Geometry
    pose: Pose
    goal: Cell
    remaining: int

    @property
    def reached(self) -> bool:
        return self.pose[:2] == self.goal


class Episode:
    """One physical task, independent of the rule used to score its trajectory."""

    def __init__(self, case: Case):
        self.case = case
        self._env = make_env(case.start[:2], case.goal, case.horizon)
        try:
            self.reset()
        except Exception:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._env.close()

    def reset(self) -> Observation:
        self._env.reset(seed=self.case.seed)
        if read_geometry(self._env) != self.case.geometry:
            raise ValueError("seed does not reproduce the recorded wall grid")
        self._env.unwrapped.agent_dir = self.case.start[2]
        self._poses = [self.case.start]
        self.outcome = "active"
        return self.observation

    @property
    def steps(self) -> int:
        return len(self._poses) - 1

    @property
    def trajectory(self) -> tuple[Pose, ...]:
        return tuple(self._poses)

    @property
    def observation(self) -> Observation:
        return Observation(self.case.geometry, self._poses[-1], self.case.goal,
                           self.case.horizon - self.steps)

    def abstain(self):
        if self.outcome != "active" or self.steps:
            raise ValueError("abstention is only available before the first action")
        self.outcome = "abstention"

    def step(self, action: Action) -> Observation:
        if self.outcome != "active":
            raise ValueError("episode is over")
        if isinstance(action, bool) or not isinstance(action, int):
            raise ValueError("expected a movement action")
        _, _, terminated, truncated, _ = self._env.step(int(Action(action)))
        base = self._env.unwrapped
        self._poses.append((*map(int, base.agent_pos), int(base.agent_dir)))
        obs = self.observation
        # Arrival on the last permitted step takes precedence over timeout.
        if obs.reached:
            self.outcome = "arrival"
        elif truncated or terminated or obs.remaining == 0:
            self.outcome = "timeout"
        return obs
