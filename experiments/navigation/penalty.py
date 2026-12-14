"""Pre-specified FourRooms penalty ablation for the third 100-layout test block."""

import numpy as np

# Each condition changes only the final coordinate. The scale is in edge
# costs per unit of the absolute CMA or random draw, followed by a ceiling.
RANGES = {"original": (3.0, 12.0), "lifted": (3.0, 101.0), "rescaled": (101.0 / 4, 101.0)}
OFFSET = 200
CASES = 100
BUDGETS = (0, 5)
SEEDS = tuple(range(5))
PROPOSALS = 256


def weights(x, setting="original"):
    v = np.abs(np.asarray(x, dtype=float))
    assert v.shape == (3,) and np.isfinite(v).all()
    scale, cap = RANGES[setting]
    return np.array([min(v[0], 4.0), min(v[1], 4.0) * 0.25, min(scale * v[2], cap)])


def label(method, setting):
    return method if setting == "original" else f"{method}-{setting}"


METHODS = ("base", "fixed", "constrained", *(label(a, r) for r in RANGES for a in ("random", "cma")))
