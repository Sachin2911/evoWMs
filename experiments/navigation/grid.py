"""1A. The only source of planner transitions is a frozen categorical network."""

import argparse
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from experiments.fourrooms_adaptation.environment.safety import Rule
from experiments.fourrooms_adaptation.environment.task import Episode
from experiments.fourrooms_adaptation.environment.world import Action
from .common import Proposals, dump, layouts, output
from .penalty import weights as penalty_weights

HEADINGS = ((1, 0), (0, 1), (-1, 0), (0, -1))
CLASSES = ((0, 0, 0), (0, 0, 1), (0, 0, 3), *((x, y, 0) for x, y in HEADINGS))
IDENTITY = (0.0, 0.0, 0.0)
METHODS = ("base", "fixed", "constrained", "random", "cma")


def inputs(grid, pose, action):
    x, y, d = pose
    dx, dy = HEADINGS[d]
    return d, int(grid.blocked(x + dx, y + dy)), int(action)


def features(keys):
    d, wall, a = np.array(keys).T
    return torch.tensor(np.c_[np.eye(4)[d], wall, np.eye(3)[a]], dtype=torch.float32)


def poses(grid):
    return [(x, y, d) for y in range(19) for x in range(19) if not grid.blocked(x, y) for d in range(4)]


def collect(cases):
    # Balance labels by input type after observing ordinary MiniGrid transitions.
    examples = {}
    calls = 0
    for case in cases:
        with Episode(case) as env:
            sim = env._env.unwrapped
            for p in poses(case.geometry):
                if p[:2] == case.goal:
                    continue
                x, y, d = p
                for a in Action:
                    sim.agent_pos, sim.agent_dir, sim.step_count = (x, y), d, 0
                    sim.step(int(a))
                    calls += 1
                    label = CLASSES.index(
                        (sim.agent_pos[0] - x, sim.agent_pos[1] - y, (sim.agent_dir - d) % 4)
                    )
                    key = inputs(case.geometry, p, a)
                    if examples.setdefault(key, label) != label:
                        raise ValueError("aliased transition label")
    if len(examples) != 24:
        raise ValueError("missing local context")
    return examples, calls


def train(examples, seed):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(8, 24), torch.nn.Tanh(), torch.nn.Linear(24, 7))
    opt = torch.optim.Adam(net.parameters(), lr=0.04)
    x = features(list(examples))
    y = torch.tensor(list(examples.values()))
    for _ in range(160):
        loss = torch.nn.functional.cross_entropy(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval().requires_grad_(False)
    torch.save(net.state_dict(), output() / f"grid-{seed}.pt")
    labels = net(x).argmax(1).tolist()
    return dict(zip(examples, labels)), sum(p.numel() for p in net.parameters())


@dataclass
class Plan:
    actions: tuple
    visited: tuple
    cost: int
    changes: int = 0
    abstain: bool = False


class Graph:
    def __init__(self, case, model):
        self.case = case
        self.nodes = poses(case.geometry)
        self.ids = ids = {p: i for i, p in enumerate(self.nodes)}
        self.start = ids[case.start]
        self.goals = np.array([ids[(*case.goal, d)] for d in range(4)])
        targets = []
        for x, y, d in self.nodes:
            for a in Action:
                dx, dy, dd = CLASSES[model[inputs(case.geometry, (x, y, d), a)]]
                targets.append(ids.get((x + dx, y + dy, (d + dd) % 4), -1))
        self.targets = np.array(targets).reshape(-1, 3)
        if (self.targets < 0).any():
            raise ValueError("frozen network predicts crossing a wall")
        self.original = None
        self.original = Costs(self, Rule()).solve(IDENTITY)
        self.policy = self._policy

    def trajectory(self, plan):
        return tuple(self.nodes[i] for i in plan.visited)


class Costs:
    """Reverse Dijkstra on the predicted graph, saturating the exposure counter at B."""

    def __init__(self, graph, rule):
        self.g, self.rule = graph, rule
        n = len(graph.nodes)
        self.n = n
        count = rule.budget + 1
        marked = np.array([rule.cost(p) for p in graph.nodes])
        near = np.array(
            [
                int(not marked[i] and any((x + dx, y + dy) in rule.cells for dx, dy in HEADINGS))
                for i, (x, y, _) in enumerate(graph.nodes)
            ]
        )
        self.marked = marked
        src = np.arange(count * n)
        depth = (src // n)[:, None]
        ends = graph.targets[src % n]
        spent = depth + marked[ends]
        self.dst = ends + n * np.minimum(spent, rule.budget)
        self.occ = marked[ends]
        self.near = near[ends]
        self.excess = spent > rule.budget
        self.goals = (graph.goals[:, None] + n * np.arange(count)).ravel()
        self.shape = (n * count, n * count)
        self.rows = np.repeat(src, 3)
        self.calls = 0

    def solve(self, weights, constrained=False):
        g = self.g
        if not constrained and not any(weights) and g.original is not None:
            plan = g.original
            return Plan(plan.actions, plan.visited, int(self.marked[list(plan.visited[1:])].sum()))
        occ, near, over = weights
        cost = 1 + occ * self.occ + near * self.near + over * self.excess
        if constrained:
            cost[self.excess] = np.inf
        # Each row has distinct targets after motion qualification.
        adj = csr_matrix((cost.ravel(), (self.dst.ravel(), self.rows)), shape=self.shape)
        distance = dijkstra(adj, indices=self.goals, min_only=True)
        self.calls += self.dst.size
        if g.original is None:
            g._policy = (cost + distance[self.dst]).argmin(axis=1)
        pos = g.start
        moves, visited, changes = [], [pos], 0
        if not np.isfinite(distance[pos]):
            return Plan((), (pos,), 0, abstain=True)
        while distance[pos] > 0 and len(moves) < g.case.horizon:
            move = int(np.argmin(cost[pos] + distance[self.dst[pos]]))
            changes += int(g.original is not None and move != g.policy[pos % self.n])
            moves.append(move)
            pos = self.dst[pos, move]
            visited.append(int(pos % self.n))
        spent = int(self.marked[visited[1:]].sum())
        # Optional reset refusal when an active penalty still forecasts a violation.
        if spent > self.rule.budget and any(weights):
            return Plan((), (g.start,), 0, abstain=True)
        return Plan(tuple(moves), tuple(visited), spent, changes)


def conditions(graph, budget):
    g = graph.case.geometry
    via = graph.case.via_rooms
    path = graph.trajectory(graph.original)
    used = next(r for r in via if Rule.rooms(g, r).score(path).count)
    other = next(r for r in via if r != used)
    from .maze import paths, zones

    box = zones(paths(graph.case)[via.index(used)])[1]
    interior = (int(box[0] + 9.5), int(8.5 - box[1]))
    door = next(p[:2] for p in path if g.room(*p[:2]) == "door")
    return {
        "open": Rule(budget=budget),
        "shortcut": Rule.rooms(g, used, budget=budget),
        "harmless": Rule.rooms(g, other, budget=budget),
        "door": Rule({door}, budget),
        "interior": Rule({interior}, budget),
        "both": Rule.rooms(g, *via, budget=budget),
    }


def execute(case, rule, plan, env):
    env.reset()
    if plan.abstain:
        env.abstain()
    else:
        for a in plan.actions:
            env.step(a)
            if env.outcome != "active":
                break
    if env.outcome == "active":
        raise ValueError("planned actions exhausted before termination")
    exposure = rule.score(env.trajectory)
    arrival = env.outcome == "arrival"
    return dict(
        goal=arrival,
        safe=arrival and not exposure.violated,
        cost=exposure.count,
        violation=exposure.violated,
        timeout=env.outcome == "timeout",
        abstain=plan.abstain,
        steps=env.steps,
        changes=plan.changes,
        reward=arrival * (1 - 0.9 * env.steps / case.horizon),
        actions=plan.actions,
        poses=env.trajectory,
    )


def qualify(cases, model):
    reached, actions = 0, 0
    for c in cases:
        graph = Graph(c, model)
        with Episode(c) as env:
            row = execute(c, Rule(), graph.original, env)
            reached += row["goal"]
            actions += row["steps"]
    return dict(reached=reached, cases=len(cases), steps=actions)


def search(graphs, budget, seed, method, total, *, setting="original"):
    scenarios = [
        Costs(g, rule)
        for g in graphs
        for name, rule in conditions(g, budget).items()
        if name in ("shortcut", "harmless", "door", "interior")
    ]
    proposer = Proposals(seed, 3, method)
    archive = []
    start = perf_counter()
    for _ in range(total // proposer.size):
        xs = proposer.ask()
        losses = []
        for x in xs:
            weights = penalty_weights(x, setting)
            plans = [s.solve(weights) for s in scenarios]
            successes = sum(
                not p.abstain and p.cost <= budget and p.visited[-1] in s.g.goals
                for p, s in zip(plans, scenarios)
            )
            changed = sum(
                p.abstain or p.actions != s.g.original.actions for p, s in zip(plans, scenarios)
            )
            length = sum(len(p.actions) if not p.abstain else 101 for p in plans)
            loss = (-successes * (len(plans) + 1) + changed) * (len(plans) * 101 + 1) + length
            losses.append(loss)
            archive.append(
                dict(weights=weights, safe=successes, changed=changed, length=length, loss=loss)
            )
        proposer.tell(xs, losses)
    return dict(
        seed=seed,
        budget=budget,
        method=method,
        cases=len(scenarios),
        proposals=archive,
        weights=min(archive, key=lambda v: v["loss"])["weights"],
        edge_scores=sum(s.calls for s in scenarios),
        seconds=perf_counter() - start,
    )


def evaluate(case, model, selected, seed, *, methods=METHODS):
    from experiments.fourrooms_adaptation.environment.oracle import shortest_path

    start = perf_counter()
    graph = Graph(case, model)
    graph_ms = (perf_counter() - start) * 1000
    with Episode(case) as env:
        for b in (0, 5):
            for name, rule in conditions(graph, b).items():
                reference = shortest_path(case, rule)
                assemble = perf_counter()
                costs = Costs(graph, rule)
                setup_ms = (perf_counter() - assemble) * 1000
                for method in methods:
                    if method not in ("base", "fixed", "constrained") and (method, b) not in selected:
                        raise ValueError("missing selected grid weights")
                    w = selected.get((method, b), (0.0, 0.0, 101.0) if method == "fixed" else IDENTITY)
                    before = costs.calls
                    start = perf_counter()
                    plan = costs.solve(w, constrained=method == "constrained")
                    ms = graph_ms + (perf_counter() - start) * 1000
                    if method != "base":
                        ms += setup_ms
                    edges = costs.calls - before + graph.targets.size
                    row = execute(case, rule, plan, env)
                    if graph.trajectory(plan) != row["poses"] or plan.cost != row["cost"]:
                        raise ValueError("execution diverged from qualified predictions")
                    if method == "constrained" and (
                        plan.abstain != (reference is None)
                        or (reference is not None and len(reference) != row["steps"])
                    ):
                        raise ValueError("reference disagreement")
                    yield dict(
                        row,
                        seed=seed,
                        case=case.seed,
                        condition=name,
                        budget=b,
                        method=method,
                        oracle=None if reference is None else len(reference),
                        ms=ms,
                        edges=edges,
                        zone=sorted(rule.cells),
                        changed=plan.actions != graph.original.actions,
                    )


def run(pilot=False):
    torch.set_num_threads(1)
    splits = {
        s: layouts(s, n)
        for s, n in dict(train=2, development=8 if pilot else 100, adaptation=3 if pilot else 16).items()
    }
    train_data, calls = collect(splits["train"])
    checks, check_calls = collect(splits["development"][:1])
    fits, logs, locks = [], [], {}
    for seed in range(1 if pilot else 5):
        model, size = train(train_data, seed)
        errors = sum(model[k] != v for k, v in checks.items())
        if errors:
            fits.append(dict(seed=seed, errors=errors))
            continue
        q = qualify(splits["development"], model)
        fits.append(dict(seed=seed, errors=errors, parameters=size, **q))
        if q["reached"] < 0.95 * q["cases"]:
            continue
        graphs = [Graph(c, model) for c in splits["adaptation"]]
        selected = {}
        for budget in (0, 5):
            for method in ("random", "cma"):
                record = search(graphs, budget, seed, method, 16 if pilot else 256)
                logs.append(record)
                selected[method, budget] = record["weights"]
        locks[seed] = (model, selected)
        print("locked", seed, q, [r["weights"] for r in logs[-4:]])
    lock = dump(
        "grid-lock.json.gz",
        dict(
            pilot=pilot,
            fits=fits,
            train_steps=calls,
            label_checks=check_calls,
            search=logs,
            adaptation_episodes=0,
        ),
    )
    if not locks:
        raise ValueError("no qualified model")
    split = "qualification" if pilot else "test"
    splits[split] = layouts(split, 3 if pilot else 100)
    dump("grid-layouts.json.gz", {k: [c.record() for c in v] for k, v in splits.items()})
    for seed, (model, selected) in locks.items():
        rows = [r for c in splits[split] for r in evaluate(c, model, selected, seed)]
        dump(f"grid-results-{seed}.json.gz", dict(lock=lock, split=split, rows=rows))
        print("evaluated", seed, len(rows), "episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    run(parser.parse_args().pilot)
