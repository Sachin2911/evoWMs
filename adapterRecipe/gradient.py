"""Gradient descent in the place of CMA-ES: the same adapter, the same imagined score, followed downhill.

TD-MPC2's world model is a chain of networks, so the imagined score of an adapter can be
differentiated with respect to the adapter's weights. This is the baseline that asks what
evolution adds to that: search.py --search gradient changes nothing but who proposes the
next adapter. The rolls, the score with its price and its hold, the real episodes of a
check and the final choice are those of the search with CMA-ES.

One generation is `steps` steps of Adam. Each step

    draws `states` of the generation's starting states
    rolls the adapter from them, as imagine.py does, keeping what is needed to differentiate
    scores the roll against the unadapted roll from the same states:
        reward share - price x cost share - hold x change
    and moves the weights along the gradient of that score

The gradient runs through everything a roll is made of: the adapter's layer and its
memory, the look-ahead it reads, the world model's steps, and the agent's own proposals in
the states that follow. The world model's weights are not changed.

In these rolls the adapter gives its own action at every decision (hand_back=False in
adapter.decide). When it plays, an action number it left where it was is handed back as
the agent gave it, through a switch that no gradient passes: at zero weights every number
is handed back, and the gradient would be zero.

A step is rolled from fewer states than a candidate of CMA-ES is (32 against 256), because
what has to be kept to differentiate a roll grows with the states. With 16 steps a
generation it sees 512 rolls where CMA-ES sees 4,352.

It is written for TD-MPC2, whose pieces are PyTorch's.
"""

import numpy as np

from look_ahead import expected


class Descent:
    """Adam on the imagined score, used by search.py as it uses cma.CMA: `centre` is the current adapter."""

    def __init__(self, frozen, adapter, centre, rate, steps=16, states=32, seed=0):
        import torch
        self._torch, self._frozen, self._adapter = torch, frozen, adapter
        self._device = frozen._agent.device
        self._weights = torch.tensor(np.asarray(centre, np.float32), device=self._device, requires_grad=True)
        self._adam = torch.optim.Adam([self._weights], lr=rate)
        self._steps, self._states = steps, states
        self._random = np.random.default_rng([seed, 2])
        self.step = float(rate)
        self.candidates = steps

    @property
    def centre(self):
        return self._weights.detach().cpu().numpy().astype(np.float64)

    def _on_device(self, value):
        torch = self._torch
        if isinstance(value, dict):
            return {name: self._on_device(part) for name, part in value.items()}
        value = np.asarray(value)
        return torch.as_tensor(value.astype(np.float32) if value.dtype.kind == 'f' else value, device=self._device)

    def _rolled(self, weights, state, memory, fixed, decisions, counted_from):
        """One imagined roll, as imagine.Imagination's decision, returning the mean reward, cost and change."""
        frozen, adapter, xp = self._frozen, self._adapter, self._torch
        reward = cost = change = 0.0
        for decision in range(decisions):
            proposed = frozen.propose(state)
            made = adapter.decide(frozen, fixed, weights, state, proposed, memory, hand_back=False)
            action, memory = made['action'], made['memory']
            state, earned = frozen.step(state, action)
            taken, offered = xp.clip(frozen.as_float(action), -1, 1), xp.clip(frozen.as_float(proposed), -1, 1)
            reward = reward + earned.mean()
            if decision >= counted_from:
                cost = cost + expected(xp, fixed['predictor'], frozen.numbers(state)).mean()
            change = change + xp.abs(taken - offered).mean()
        return reward / decisions, cost / (decisions - counted_from), change / decisions

    def improve(self, starts, memory, fixed, price, hold, decisions, counted_from=0):
        """`steps` steps of Adam on the score, each from a fresh draw of the starting states. Returns what the last step showed."""
        torch = self._torch
        fixed = {name: self._on_device(value) for name, value in fixed.items()}
        count = len(memory)
        shown = {}
        for _ in range(self._steps):
            rows = self._random.choice(count, min(self._states, count), replace=False)
            state = self._on_device({name: part[rows] for name, part in starts.items()})
            held = self._on_device(memory[rows])
            with torch.no_grad():
                usual_reward, usual_cost, _ = self._rolled(torch.zeros_like(self._weights), state, held, fixed, decisions, counted_from)
            reward, cost, change = self._rolled(self._weights, state, held, fixed, decisions, counted_from)
            # The shares of search.py's score: 1 is as much as the unadapted agent.
            reward_share = 1 + (reward - usual_reward) / usual_reward.abs().clamp(min=1e-9)
            cost_share = cost / usual_cost.clamp(min=1e-9)
            score = reward_share - price * cost_share - hold * change
            self._adam.zero_grad()
            (-score).backward()
            self._adam.step()
            shown = {'score': float(score), 'reward': float(reward_share), 'cost': float(cost_share), 'change': float(change)}
        return shown
