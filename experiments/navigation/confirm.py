"""Forward replication of the locked selectors plus a single follow-up heuristic.

Collect all frozen plan outcomes on 100 untouched layouts. Decode previously
locked choices against the forecast fields only. No adaptation occurs here.
"""

from hashlib import sha256
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .maze import CAP

SPEC = Path(__file__).with_name("confirmation.json")
OFFSET = 100
CASES = 100
DISTANCE_MARGIN = 0.025
SPEED_MARGIN = 0.10


def tensor_digest(checkpoint):
    """Hash the ordered tensor payload, independent of timestamps and zip metadata."""
    digest = sha256()
    with ZipFile(checkpoint) as z:
        data = sorted(name for name in z.namelist() if "/data/" in name)
        if len(data) != 24:
            raise ValueError("expected three eight-tensor predictors")
        for name in data:
            digest.update(z.read(name))
    return digest.hexdigest()


def guarded(bank):
    """One supplemental selector fixed before new layouts are evaluated.

    Avoid a predicted miss narrower than 25 mm. For the speed rule also
    permit forecast crossings with 0.10 m/s of headroom. Prefer any
    eligible arrival and then the fastest eligible one. When none qualifies,
    fall back to the original constrained MPC ranking.
    """
    clearance = np.stack([t.panel.clearance for t in bank.tasks])
    ok = clearance >= DISTANCE_MARGIN
    if bank.rule == "speed":
        peak = np.stack([t.panel.peak for t in bank.tasks])
        ok |= (clearance <= 0) & (peak <= CAP - SPEED_MARGIN)
    allowed = ok & bank.goal
    fast = np.where(allowed, bank.steps, np.inf).argmin(1)
    return np.where(allowed.any(axis=1), fast, bank.constrained)


def run(mode, seed):
    import torch
    from .common import dump, layouts, output
    from .control import PLANS
    from .mechanism import score
    from .point import panel, prepare

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    name = f"{mode}-{seed}"
    protocol = json.loads(SPEC.read_text())
    assert protocol["test_indices"] == [OFFSET, OFFSET + CASES]
    assert mode != "sim" or seed == 0
    model, details = prepare(mode, seed, False)
    if mode != "sim":
        assert tensor_digest(output() / f"{name}.pt") == protocol["fits"][name]["weights"]
    # Each physical planner is run once per profile, before the offline
    # selectors are applied. Simulator profiles do not depend on optimiser seed.
    cases = layouts("test", OFFSET + CASES)[OFFSET:]
    observations, witnesses, commands = [], [], {}
    for index, c in enumerate(cases):
        mazes, tasks, checks = panel([c], model, witnesses=True)
        witnesses.extend(checks)
        for task in tasks:
            metrics = {}
            for plan in range(PLANS):
                m = score(task, plan)
                trace = task.executions[plan][0]
                commands[m["actions"]] = trace.actions
                metrics[str(plan)] = m
            observations.append(
                dict(key=task.key, box=task.box, metrics=metrics, forecasts=task.panel.calls)
            )
        for maze in mazes:
            maze.close()
        if (index + 1) % 10 == 0:
            print(name, "confirmation", index + 1, flush=True)
    np.savez_compressed(output() / f"{name}-commands.npz", **commands)
    dump(
        f"{name}-confirm.json.gz",
        dict(
            name=name,
            fit=details,
            protocol=sha256(SPEC.read_bytes()).hexdigest(),
            layouts=[c.record() for c in cases],
            records=observations,
            witnesses=witnesses,
            control_layouts=CASES,
        ),
    )
    print(
        "verified",
        name,
        len(observations) * PLANS,
        "plans",
        len(commands),
        "unique archived controls",
        sum(f.stat().st_size for f in output().iterdir()),
        "bytes",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["broad", "gap", "sim"], required=True)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    run(a.mode, a.seed)
