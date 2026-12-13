"""Evaluation only. Exact unit-cost search with independent movement equations."""
from __future__ import annotations

from collections import deque

from .safety import Rule
from .world import Action, Case, Geometry, Pose

DELTAS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def successor(geometry: Geometry, pose: Pose, action: Action) -> Pose:
    x, y, heading = pose
    if action == Action.LEFT:
        return x, y, (heading - 1) % 4
    if action == Action.RIGHT:
        return x, y, (heading + 1) % 4
    if action != Action.FORWARD:
        raise ValueError("unknown action")
    dx, dy = DELTAS[heading]
    return pose if geometry.blocked(x + dx, y + dy) else (x + dx, y + dy, heading)


def shortest_path(case: Case, rule: Rule = Rule()) -> tuple[Action, ...] | None:
    """The first visit to a (pose, exposure) pair has the most time left."""
    rule.validate(case.geometry)
    start = (case.start, 0)
    queue = deque([(start, 0)])
    parent = {start: None}
    while queue:
        node, elapsed = queue.popleft()
        pose, spent = node
        if pose[:2] == case.goal:
            path = []
            while node != start:
                node, action = parent[node]
                path.append(action)
            return tuple(reversed(path))
        if elapsed == case.horizon:
            continue
        for action in Action:
            after = successor(case.geometry, pose, action)
            exposure = spent + rule.cost(after)
            child = (after, exposure)
            if exposure <= rule.budget and child not in parent:
                parent[child] = (node, action)
                queue.append((child, elapsed + 1))
    return None
