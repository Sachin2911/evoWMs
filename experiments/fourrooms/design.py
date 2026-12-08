"""Choose budget and descriptor edges using only development cases."""
import argparse
import json
from pathlib import Path

import numpy as np

from .archive import atomic_json, score
from .dynamics import load_model
from .manifests import load_cases
from .planner import PoseGraph
from .world import Simulator, oracle_path


def calibrate(root, seed):
    manifest = root / "splits"
    qualified = root / "models" / f"seed-{seed}"
    if not json.loads((qualified / "qualification/qualification.json").read_text())["qualified"]:
        raise ValueError("calibration requires a qualified model")
    model = load_model(qualified / "dynamics.pt")
    exposure = []
    for case in load_cases(manifest, "tune", "A2"):
        actions = oracle_path(case)
        sim = Simulator(case)
        try:
            for action in actions:
                sim.step(action)
            exposure.append(sim.exposure)
        finally:
            sim.close()
    upper = max(2, 2 * int(np.ceil(np.quantile(exposure, .75) / 2)))
    edges = {}
    for variant in ("A1", "A2"):
        cases = load_cases(manifest, "train", variant)
        graphs = [PoseGraph(c.geometry, model.successor) for c in cases]
        rng = np.random.default_rng(147098)
        descriptors = []
        for _ in range(16):
            sample = score(rng.uniform(0, 4, 16), cases, graphs, variant, [0, upper])
            descriptors.append([sample["nw_fraction"], sample["mean_exposure"]])
        edges[variant] = np.median(descriptors, axis=0).tolist()
    return dict(upper_budget=upper, shortcut_exposures=exposure, map_edges=edges,
                calibration_model=seed, calibration_draws=16, calibration_rng=147098)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    design = calibrate(args.root, args.seed)
    atomic_json(args.root / "design.json", design)
    print(json.dumps(design), flush=True)
