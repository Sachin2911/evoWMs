"""Outer search and verification. The selector receives no retrospective simulator scores."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .common import Proposals
from .control import PROFILES, SIZE, PLANS
from .maze import REPEAT, HORIZON

STRATEGIES = ("random", "elite", "uncertainty", "boundary", "decision")
ALLOWANCES = (5, 20, 100)
MILESTONES = (16, 64, 256, 1024, 4096)
PRIMARY = 256
DIM = 6
FIXED = np.array([2.0, 0.3, 0.1, 0.0, 0.0, 0.0])
PROFILE = np.tile(PROFILES, (2, 1))


def utility(safe, violation, steps):
    return (
        np.asarray(safe, float)
        - 0.1 * np.asarray(violation)
        - 0.04 * np.asarray(steps) / (REPEAT * HORIZON)
    )


class Bank:
    """Factor out common model calls so every adapter sees exactly the same rollouts."""

    def __init__(self, tasks, rule):
        self.tasks = tasks
        self.rule = rule
        self.n = len(tasks)

        def stack(key):
            return np.stack([getattr(t.panel, key) for t in tasks])

        self.goal = stack("goal")
        self.steps = stack("steps")
        self.risk = np.stack([t.panel.risk(rule) for t in tasks])
        self.bad = self.risk > 0 if rule == "speed" else self.risk >= 0
        self.unc = stack("uncertainty")
        self.pred = utility(self.goal & ~self.bad, self.bad, self.steps)
        self.time = self.steps / (REPEAT * HORIZON)
        self.base_scores = self.time + 2.0 * (~self.goal)
        self.base = (self.base_scores + (np.arange(PLANS) % SIZE >= 2) * 4.0).argmin(axis=1)
        self.constrained = (self.base_scores + 4.0 * self.bad).argmin(axis=1)
        self.row = np.arange(self.n)

    def choose(self, params):
        """Score a batch of planning adapters. Zero exactly recovers the task-only planner.

        Parameters control breach penalty, safety buffer, sensitivity to uncertainty,
        braking onset preference, cruise preference and extra profile allocation.
        """
        x = np.abs(np.asarray(params)).clip(0.0, 4.0)
        compact = x.shape[1] == 2
        if compact:
            x = np.pad(x, ((0, 0), (0, 4)))
        weight, margin, uncertainty, brake, cruise, sampling = x.T[:, :, None, None]
        adjusted = self.risk + margin * 0.22 + uncertainty * 0.35 * self.unc
        veto = adjusted > 0 if self.rule == "speed" else adjusted >= 0
        cost = self.base_scores + weight * 0.3 * veto
        if not compact:
            cost += 0.02 * np.abs(PROFILE[:, 1] - brake * 0.52)
            cost += 0.012 * np.abs(PROFILE[:, 0] - (3.6 - 0.55 * cruise))
        # Candidate-independent forecasts, varying the available manoeuvres by a
        # nested sampling budget. The same charged forecast count for every row.
        extra = (np.arange(PLANS) % SIZE)[None, None, :] >= (4 + np.floor(sampling * 6))
        if not compact:
            cost += extra * 4.0
        choices = cost.argmin(2)
        choices[(x == 0).all(1)] = self.base
        return choices

    def observed(self, case, plan):
        result = self.tasks[case].measure(plan, self.rule, fresh=True)
        return utility(result["safe"], result["violation"], result["ticks"]).item(), result


@dataclass
class Pool:
    params: np.ndarray
    choices: np.ndarray
    estimates: np.ndarray
    winner: int
    checks: list
    seconds: float


class Feedback:
    """Update only the verified plan on the exact same reset. Deterministic feedback
    makes this evidence shared by all proposals selecting that plan.
    """

    def __init__(self, bank, seed):
        self.bank = bank
        self.rng = np.random.default_rng(seed)
        self.table = bank.pred.copy()
        self.checked = np.zeros_like(self.table, dtype=bool)
        self.logs = []

    def values(self, choices):
        return self.table[self.bank.row, choices]

    def select(self, choices, strategy):
        b = self.bank
        known = self.checked[b.row, choices]
        values = self.values(choices)
        totals = values.sum(axis=1)
        # Prefer new (reset, plan) pairs. Repeats, if unavoidable, still cost a full trial.
        available = ~known
        if not available.any():
            available[:] = True
        draw = self.rng.random(choices.shape)
        if strategy == "random":
            idx = self.rng.choice(np.flatnonzero(available.any(1)))
            return idx, self.rng.choice(np.flatnonzero(available[idx]))
        if strategy == "elite":
            idx = int(np.argmax(np.where(available.any(1), totals, -np.inf)))
            return idx, self.rng.choice(np.flatnonzero(available[idx]))
        if strategy == "boundary":
            priority = -np.abs(b.risk[b.row, choices])
        elif strategy == "uncertainty":
            priority = b.unc[b.row, choices]
        elif strategy == "decision":
            # Compare the highest-ranked candidate and its best distinct rival on
            # each reset. Seek a possible rank reversal with high attainable gain.
            top = totals.argmax()
            distinct = choices != choices[top]
            best_other = np.max(np.where(distinct, totals[:, None], -np.inf), axis=0)
            lead = totals[top] - totals[:, None]
            upside = 1.0 - values
            downside = values + 0.14
            gain = np.where(distinct, upside - lead, downside - (totals[top] - best_other))
            risk = np.abs(b.risk[b.row, choices])
            plausibility = np.exp(-risk / (0.2 + b.unc[b.row, choices]))
            priority = np.where(gain > 0, 2.0 + gain * plausibility, plausibility - lead)
        else:
            raise ValueError(strategy)
        priority = np.where(available, priority + 1e-10 * draw, -np.inf)
        return np.unravel_index(priority.argmax(), priority.shape)

    def check(self, choices, strategy):
        i, case = self.select(choices, strategy)
        plan = choices[i, case]
        before = self.values(choices).sum(1).argmax()
        value, row = self.bank.observed(case, plan)
        repeated = self.checked[case, plan]
        self.table[case, plan] = value
        self.checked[case, plan] = True
        after = self.values(choices).sum(1).argmax()
        self.logs.append(
            dict(
                i=i,
                case=case,
                plan=plan,
                repeated=repeated,
                winner_before=before,
                winner_after=after,
                **row,
            )
        )


def optimize(bank, seed, method, total, dim=DIM, strategy=None, budget=0, *, direct=False):
    """Fixed model budget for every method. Online feedback changes CMA parents."""
    start = perf_counter()
    proposal = Proposals(seed, dim, method)
    feedback = Feedback(bank, seed + 18000)
    params, choices = [], []
    if total % proposal.size:
        raise ValueError("expected full generations")
    generations = total // proposal.size
    for gen in range(generations):
        xs = proposal.ask()
        current = bank.choose(xs)
        params.extend(xs)
        choices.extend(current)
        seen = np.array(choices)
        if direct:
            for i, plans in enumerate(current):
                for j, plan in enumerate(plans):
                    value, row = bank.observed(j, plan)
                    feedback.table[j, plan] = value
                    feedback.logs.append(dict(i=gen * proposal.size + i, case=j, plan=plan, **row))
        else:
            for _ in range((gen + 1) * budget // generations - gen * budget // generations):
                feedback.check(seen, strategy)
        proposal.tell(xs, -feedback.values(current).sum(1))
    estimates = feedback.values(seen).mean(1)
    return Pool(
        np.array(params), seen, estimates, int(estimates.argmax()), feedback.logs, perf_counter() - start
    )


def verify(bank, pool, seed, strategy):
    feedback = Feedback(bank, seed + 18000)
    for count in range(1, max(ALLOWANCES) + 1):
        feedback.check(pool.choices, strategy)
        if count in ALLOWANCES:
            estimates = feedback.values(pool.choices).mean(1)
            yield count, int(estimates.argmax()), feedback.logs.copy()


def prefix(pool, count):
    estimates = pool.estimates[:count]
    return Pool(pool.params[:count], pool.choices[:count], estimates, int(estimates.argmax()), [], 0.0)


def paired_check(bank, pool):
    """Isolate two paid-for episodes on one reset, prioritising a braking contrast."""
    top = pool.winner
    choices = pool.choices
    distinct = choices != choices[top]
    if not distinct.any():
        return None
    braking = PROFILE[choices, 1]
    same_route = choices // SIZE == choices[top] // SIZE
    relevant = (braking != braking[top]) & same_route
    priority = np.where(distinct, pool.estimates[:, None] + 2.0 * relevant, -np.inf)
    rival, case = np.unravel_index(priority.argmax(), priority.shape)
    f = Feedback(bank, 0)
    logs = []
    for idx in (top, rival):
        plan = choices[idx, case]
        val, row = bank.observed(case, plan)
        f.table[case, plan] = val
        logs.append(
            dict(
                idx=idx,
                plan=plan,
                predicted_safe=bank.goal[case, plan] and not bank.bad[case, plan],
                **row,
            )
        )
    final = f.values(choices).sum(1).argmax()
    return dict(
        before=top, rival=rival, after=final, braking_pair=relevant[rival, case], case=case, checks=logs
    )
