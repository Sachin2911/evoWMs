"""Rule-free PointMaze data and paired bootstrap neural dynamics ensembles."""

from time import perf_counter

import numpy as np
import torch
from torch import nn

from .common import output
from .maze import Maze, REPEAT, feedback

MEMBERS = 3
SCALE = np.tile([0.25, 0.25, 1.4, 1.4], REPEAT)


def features(s, u, wall_grid):
    """Body-frame neighbourhood, within-cell offset, velocity and motor force.

    All training cases use this same observation. No rule or future collision
    label is present. The centre of the map is the origin.
    """
    xy = s[..., :2]
    cell = np.rint(xy).astype(int).clip(-8, 8)
    col, row = cell[..., 0] + 9, 9 - cell[..., 1]
    offsets = np.arange(-1, 2)
    walls = wall_grid[row[..., None, None] + offsets[:, None], col[..., None, None] + offsets]
    return np.concatenate([s[..., 2:] / 4, u, xy - cell, walls.reshape(*s.shape[:-1], 9)], axis=-1)


def wall_array(case):
    return np.array([[float(v == "#") for v in row] for row in case.geometry.walls])


def data(cases, seed, sequences=48, span=64):
    rng = np.random.default_rng(seed)
    xs, ys, gaps, ticks = [], [], [], 0
    for case in cases:
        maze = Maze(case)
        walls = wall_array(case)
        try:
            for i in range(sequences):
                route = maze.routes[i % 2]
                cruise = rng.uniform(0.8, 4.8)
                if i % 4 < 2:
                    # Include both braking and acceleration through each opening.
                    k = rng.choice([1, 4])
                    direction = route[k] - route[k - 1]
                    normal = direction[::-1] * [1, -1]
                    start = (
                        route[k] - direction * rng.uniform(0.5, 2.0) + normal * rng.uniform(-0.32, 0.32)
                    )
                    vel = direction * rng.uniform(0.4, 4.8)
                    state = maze.reset(np.r_[start, vel])
                    cursor = k
                else:
                    state, cursor = maze.reset(), 0
                states, controls, targets = [], [], []
                for t in range(span):
                    force, cursor = feedback(state, route, cursor, cruise)
                    if i % 4 == 3 or rng.random() < 0.18:
                        force = rng.uniform(-1.0, 1.0, 2)
                    else:
                        force = np.clip(force + rng.normal(0.0, 0.055, 2), -1, 1)
                    nxt = np.empty((REPEAT, 4))
                    maze.step(force, nxt, stop=False)
                    ticks += REPEAT
                    states.append(state)
                    controls.append(force)
                    targets.append((nxt - state).ravel() / SCALE)
                    state = nxt[-1]
                s = np.asarray(states)
                door_dist = np.linalg.norm(
                    s[:, None, :2] - maze.routes[:, [1, 4]].reshape(1, 4, 2), axis=-1
                )
                gap = (door_dist.min(axis=1) < 1.6) & (np.linalg.norm(s[:, 2:], axis=1) > 2.0)
                xs.append(features(s, np.array(controls), walls))
                ys.append(targets)
                gaps.append(gap)
        finally:
            maze.close()
    return (
        np.vstack(xs).astype("f"),
        np.vstack(ys).astype("f"),
        np.concatenate(gaps),
        dict(native=ticks, segments=len(xs), span=span),
    )


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4 * REPEAT)
        self.residual = nn.Sequential(
            nn.Linear(15, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 4 * REPEAT)
        )

    def forward(self, x):
        return self.linear(x[..., :4]) + self.residual(x)


class Ensemble:
    def __init__(self, networks):
        self.networks = networks
        self.members = len(networks)
        self.calls = 0

    def predict(self, states, forces, walls):
        """One member per leading row, arbitrary number of force sequences."""
        x = features(states, forces, walls)
        self.calls += int(np.prod(x.shape[:-1]))
        tensor = torch.as_tensor(x, dtype=torch.float32)
        pred = torch.stack([net(row) for net, row in zip(self.networks, tensor)]).numpy()
        return states[..., None, :] + (pred * SCALE).reshape(*states.shape[:-1], REPEAT, 4)


def fit(train, val, seed, mode, updates):
    x, y, gap, stats = train
    vx, vy, vg, _ = val
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = perf_counter()
    report, networks = [], []
    for j in range(MEMBERS):
        torch.manual_seed(seed * 100 + j)
        net = Network().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        # Identical bootstrap units, optimiser batches and starts across paired fits.
        span = stats["span"]
        idx = rng.integers(stats["segments"], size=stats["segments"])
        idx = (idx[:, None] * span + np.arange(span)).ravel()
        replace = np.random.default_rng(1234 + seed * 100 + j).choice(
            np.flatnonzero(~gap), size=gap[idx].sum()
        )
        if mode == "gap":
            idx[gap[idx]] = replace
        a, b = (torch.as_tensor(arr[idx], device=device) for arr in (x, y))
        for t in range(updates):
            if t == int(0.8 * updates):
                opt.param_groups[0]["lr"] = 0.0006
            batch = torch.randint(len(idx), (512,), device=device)
            loss = nn.functional.smooth_l1_loss(net(a[batch]), b[batch], beta=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.cpu().eval().requires_grad_(False)
        networks.append(net)
        diff = ((net(torch.as_tensor(vx)).numpy() - vy) * SCALE)[:, -4:]
        report.append(
            dict(
                training_rows=len(idx),
                fast_door=int(gap[idx].sum()),
                position_rmse=np.sqrt(np.mean(diff[:, :2] ** 2)),
                velocity_rmse=np.sqrt(np.mean(diff[:, 2:] ** 2)),
                fast_velocity_rmse=np.sqrt(np.mean(diff[vg, 2:] ** 2)) if vg.any() else None,
            )
        )
    torch.save([net.state_dict() for net in networks], output() / f"{mode}-{seed}.pt")
    return Ensemble(networks), dict(
        mode=mode,
        members=report,
        updates=updates,
        device=str(device),
        seconds=perf_counter() - started,
        validation_fast=int(vg.sum()),
        parameters=MEMBERS * sum(p.numel() for p in networks[0].parameters()),
    )
