"""Horizon-aware routing on an action-conditioned successor model."""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import inf, isfinite

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .world import Case, Geometry

Pose = tuple[int, int, int]
ACTIONS = (0, 1, 2)


@dataclass(frozen=True)
class Route:
    actions: tuple[int, ...]
    poses: tuple[Pose, ...]  # includes reset
    calls: int  # successor queries during this search, includes pruned edges
    reached: bool
    cost: float


class PoseGraph:
    """Shared deterministic predictions for one observed geometry.

    Construction makes build_calls real successor predictions. Each later plan
    reports its own logical successor calls, independent of this cache.
    """

    def __init__(self, geometry: Geometry, successor):
        self.geometry = geometry
        self.edges = {}
        for y, row in enumerate(geometry.walls):
            for x, cell in enumerate(row):
                if cell == "#":
                    continue
                for direction in range(4):
                    pose = (x, y, direction)
                    self.edges[pose] = tuple(successor(geometry, pose, a) for a in ACTIONS)
        self.build_calls = len(self.edges) * len(ACTIONS)
        self.poses = tuple(self.edges)
        self.indices = {p: i for i, p in enumerate(self.poses)}
        edge_sources, edge_destinations = [], []
        for i, pose in enumerate(self.poses):
            # Equal-destination edges have identical costs. A self edge cannot
            # shorten a positive-cost path to a goal within an upper time bound.
            neighbors = {self.indices[p] for p in self.edges[pose] if p in self.indices and p != pose}
            for j in sorted(neighbors):
                edge_sources.append(i)
                edge_destinations.append(j)
        self.matrix = csr_matrix((np.ones(len(edge_sources)), (edge_sources, edge_destinations)),
                                 shape=(len(self.poses), len(self.poses)))
        self.edge_cells = np.array([
            (4 * self.poses[j][1] // geometry.height) * 4 + 4 * self.poses[j][0] // geometry.width
            for j in self.matrix.indices], dtype=np.intp)

    def unconstrained(self, start, goal, weights):
        """Return an unconstrained minimum; a caller checks its action horizon."""
        if weights is None:
            self.matrix.data.fill(1.)
        else:
            self.matrix.data[:] = 1. + np.asarray(weights)[self.edge_cells]
        distances, predecessors = dijkstra(self.matrix, directed=True, indices=self.indices[start],
                                           return_predecessors=True)
        calls = int(np.count_nonzero(np.isfinite(distances))) * len(ACTIONS)
        terminal = min((self.indices[(*goal, d)] for d in range(4)), key=distances.__getitem__)
        if not np.isfinite(distances[terminal]):
            return Route((), (start,), calls, False, inf)
        path = [terminal]
        while path[-1] != self.indices[start]:
            path.append(int(predecessors[path[-1]]))
        poses = tuple(self.poses[i] for i in reversed(path))
        actions = tuple(self.edges[p].index(q) for p, q in zip(poses, poses[1:]))
        return Route(actions, poses, calls, True, float(distances[terminal]))

    def __call__(self, geometry, pose, action):
        if geometry is not self.geometry and geometry != self.geometry:
            raise ValueError("successor graph and planning map differ")
        return self.edges[pose][action]


def plan(case: Case, successor, *, start=None, horizon=None, mask=(0, 0), budget=None,
         weights=None) -> Route:
    """Minimum-cost legal path within the remaining time and exposure budgets.

    An empty successful path denotes arrival at reset. On exhaustion return
    reached=False and preserve consumed search effort. Pass remaining budget
    and horizon when replanning after an observation mismatch.
    """
    geom = case.geometry
    origin = case.start if start is None else start
    limit = case.horizon if horizon is None else horizon
    if limit < 0 or (budget is not None and budget < 0):
        return Route((), (origin,), 0, False, inf)
    if weights is not None and (len(weights) != 16 or
                                any(w < 0 or not isfinite(w) for w in weights)):
        raise ValueError("expected a finite nonnegative 4-by-4 cost field")
    calls = 0
    if isinstance(successor, PoseGraph) and not any(mask) and budget is None:
        if successor.geometry != geom:
            raise ValueError("wrong geometry in frozen prediction cache")
        # A relaxed optimum satisfying the deadline is also a constrained
        # optimum. In the rare deadline-binding case run the label search below.
        relaxed = successor.unconstrained(origin, case.goal, weights)
        if not relaxed.reached or len(relaxed.actions) <= limit:
            return relaxed
        calls += relaxed.calls
    width, height = len(geom.walls[0]), len(geom.walls)
    goal_x, goal_y = case.goal
    labels = [(origin, 0, 0, 0., -1, -1)]
    active = {0}
    by_pose = {origin: [0]}
    order = count()
    queue = [(abs(origin[0] - goal_x) + abs(origin[1] - goal_y), next(order), 0)]
    while queue:
        _, _, index = heappop(queue)
        if index not in active:
            continue
        pose, steps, exposure, expense, _, _ = labels[index]
        if pose[:2] == case.goal:
            poses, actions = [], []
            while index != -1:
                p, _, _, _, parent, action = labels[index]
                poses.append(p)
                if parent != -1:
                    actions.append(action)
                index = parent
            return Route(tuple(reversed(actions)), tuple(reversed(poses)), calls, True, expense)
        if steps == limit:
            continue
        for action in ACTIONS:
            after = successor(geom, pose, action)
            calls += 1
            x, y, _ = after
            # A hallucinated wall/out-of-map pose has no defined continuation.
            if geom.blocked(x, y):
                continue
            lower_bound = abs(x - goal_x) + abs(y - goal_y)
            new_steps = steps + 1
            if new_steps + lower_bound > limit:
                continue
            room = geom.room(x, y)
            if (mask[0] and room == "NW") or (mask[1] and room == "SE"):
                continue
            dose = exposure + int(budget is not None and room == "NW")
            if budget is not None and dose > budget:
                continue
            field = weights[(4 * y // height) * 4 + 4 * x // width] if weights is not None else 0.
            new_cost = expense + (1. + float(field))
            old = by_pose.get(after, ())
            if any(labels[i][1] <= new_steps and labels[i][2] <= dose and
                   labels[i][3] <= new_cost for i in old):
                continue
            keep = []
            for i in old:
                if new_steps <= labels[i][1] and dose <= labels[i][2] and new_cost <= labels[i][3]:
                    active.discard(i)
                else:
                    keep.append(i)
            child = len(labels)
            labels.append((after, new_steps, dose, new_cost, index, action))
            keep.append(child)
            by_pose[after] = keep
            active.add(child)
            heappush(queue, (new_cost + lower_bound, next(order), child))
    return Route((), (origin,), calls, False, inf)
