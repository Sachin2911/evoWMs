"""Frozen categorical policies and discrete CCPO building blocks.

VVE and CVI follow Yao et al. (2023), sections 4.1 and 4.2. Finite horizon,
undiscounted targets, categorical sums, and explicit elapsed exposure are the
FourRooms adaptations. No simulator or search is invoked during inference.
"""
from functools import lru_cache
import numpy as np
import torch
from scipy.optimize import brentq, minimize
from scipy.special import logsumexp
from torch import nn

SCHEMA = 1
DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))
# Five landmarks (all four wall openings in row-major order and goal), each
# described by egocentric displacement/sign and exact coordinate alignments.
N_STATE = 5 * 6 + 4 + 4 + 2 + 2 + 4
N_CONDITION = 3


@lru_cache(maxsize=1024)
def _openings(geometry):
    cells = [(x, y) for y, row in enumerate(geometry.walls) for x, cell in enumerate(row)
             if cell != "#" and geometry.room(x, y) == "door"]
    if len(cells) != 4:
        raise ValueError(f"expected four openings, found {len(cells)}")
    return tuple(cells)


def observation(case, pose, elapsed, exposure):
    geom = case.geometry
    scale = max(geom.width, geom.height) - 1
    x, y, heading = pose
    fwd = DIRS[heading]
    right = DIRS[(heading + 1) % 4]
    f = []
    for lx, ly in (*_openings(geom), case.goal):
        dx, dy = lx - x, ly - y
        a, b = dx * fwd[0] + dy * fwd[1], dx * right[0] + dy * right[1]
        f.extend((a / scale, b / scale, np.sign(a), np.sign(b), a == 0, b == 0))
    f.extend(geom.blocked(x + dx, y + dy) for dx, dy in DIRS)
    f.extend(d == heading for d in range(4))
    f.extend((x / scale, y / scale, elapsed / case.horizon, exposure / case.horizon))
    f.extend(geom.room(x, y) == label for label in ("NW", "SW", "NE", "SE"))
    return np.asarray(f, dtype=np.float32)


def condition(mask, budget, max_budget):
    return np.asarray([*mask, 0. if budget is None else budget / max(1, max_budget)],
                      dtype=np.float32)


def _net(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 128), nn.ReLU(), nn.Linear(128, 128),
                         nn.ReLU(), nn.Linear(128, outputs))


class Policy(nn.Module):
    def __init__(self, method, max_budget):
        super().__init__()
        self.method = method
        self.max_budget = max_budget
        self.net = _net(N_STATE + N_CONDITION, 4 if method == "bc" else 3)

    def forward(self, state, context):
        return self.net(torch.cat([state, context], dim=-1))

    @torch.inference_mode()
    def choose(self, case, pose, elapsed, exposure, mask=(0, 0), budget=None, rng=None):
        device = next(self.parameters()).device
        state = torch.as_tensor(observation(case, pose, elapsed, exposure), device=device)
        ctx = torch.as_tensor(condition(mask, budget, self.max_budget), device=device)
        logits = self(state, ctx)
        if self.method == "bc":
            return int(torch.argmax(logits if elapsed == 0 else logits[:3]))
        if rng is None:
            raise ValueError("CCPO sampling needs the episode's seeded action generator")
        probs = torch.softmax(logits.double(), -1).cpu().numpy()
        return int(rng.choice(3, p=probs))


def load_policy(path, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    if data["schema"] != SCHEMA or data["method"] not in ("bc", "ccpo"):
        raise ValueError("unknown policy checkpoint schema or method")
    actor = Policy(data["method"], data["max_budget"]).to(device)
    actor.load_state_dict(data["actor"])
    return actor.eval()


class VersatileCritic(nn.Module):
    """Separate state-action and threshold factors for each of the two critics."""
    def __init__(self, features=32):
        super().__init__()
        self.features = features
        self.psi = _net(N_STATE, 3 * features)
        self.z = nn.Sequential(nn.Linear(1, features), nn.Tanh(), nn.Linear(features, features))

    def forward(self, state, context):
        factors = self.psi(state).reshape(-1, 3, self.features).tanh()
        return (factors * self.z(context[:, 2:3]).unsqueeze(1)).sum(-1)


def cvi_target(old, reward_q, cost_q, budget, kappa=0.15):
    """Solve Eq. (8) across the supplied states, with exact categorical sums.

    If the estimated costs are infeasible inside the KL ball, take its
    minimum-cost distribution and return a visible feasibility flag.
    """
    old, reward_q, cost_q = [np.asarray(x, np.float64) for x in (old, reward_q, cost_q)]
    if old.shape != reward_q.shape or old.shape != cost_q.shape or old.ndim != 2:
        raise ValueError("old, reward_q and cost_q must have matching [state,action] shapes")
    if kappa <= 0 or not (old > 0).all() or not np.allclose(old.sum(1), 1):
        raise ValueError("positive normalized prior and positive KL radius required")
    log_old = np.log(old)

    def distribution(value, eta):
        scores = log_old + (value - value.max(1, keepdims=True)) / eta
        logp = scores - logsumexp(scores, axis=1, keepdims=True)
        q = np.exp(logp)
        kl = (q * (logp - log_old)).sum(1).mean()
        return q, kl

    # KL-limited minimum-cost distribution also handles the zero-budget boundary.
    def tilt(value):
        low, high = 1e-8, max(1., np.ptp(value) + 1.)
        candidate, divergence = distribution(value, low)
        if divergence <= kappa:
            return candidate
        while distribution(value, high)[1] > kappa:
            high *= 2
        eta = brentq(lambda z: distribution(value, z)[1] - kappa, low, high)
        return distribution(value, eta)[0]

    q_reward = tilt(reward_q)
    mean_cost = lambda q: (q * cost_q).sum(1).mean()
    if mean_cost(q_reward) <= budget + 1e-8:
        return q_reward, True
    q_cost = tilt(-cost_q)
    if mean_cost(q_cost) >= budget - 1e-8:
        return q_cost, bool(mean_cost(q_cost) <= budget + 1e-8)

    # Smooth dual for positive eta; use the KL-limited primal solution when
    # the optimum approaches a boundary or the dual solver loses precision.
    def dual(params):
        lam, eta = params
        value = reward_q - lam * cost_q
        q, kl = distribution(value, eta)
        z = logsumexp(log_old + value / eta, axis=1).mean()
        return lam * budget + eta * (kappa + z), np.array([budget - mean_cost(q), kappa - kl])
    result = minimize(dual, [1., .1], jac=True, method="L-BFGS-B",
                      bounds=[(0, None), (1e-8, None)], options={"ftol": 1e-14})
    lam, eta = result.x
    q, kl = distribution(reward_q - lam * cost_q, eta)
    if result.success and abs(mean_cost(q) - budget) < 1e-5 and kl <= kappa + 1e-5:
        return q, True
    # Bisection may meet a jump when two actions have equal tilted value.
    # Mix bracketing distributions in that case; convexity preserves the KL ball.
    low, high = 0., 1.
    q_low, q_high = q_reward, tilt(reward_q - high * cost_q)
    while mean_cost(q_high) > budget:
        high *= 2
        q_high = tilt(reward_q - high * cost_q)
    for _ in range(40):
        mid = (low + high) / 2
        q = tilt(reward_q - mid * cost_q)
        if mean_cost(q) > budget:
            low, q_low = mid, q
        else:
            high, q_high = mid, q
    fraction = (budget - mean_cost(q_high)) / max(1e-15, mean_cost(q_low) - mean_cost(q_high))
    return np.clip(fraction, 0., 1.) * q_low + (1 - np.clip(fraction, 0., 1.)) * q_high, True
