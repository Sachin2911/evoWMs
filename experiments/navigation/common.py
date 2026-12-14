"""Protocol shared across the discrete and continuous experiments."""

import gzip
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np


def output():
    return Path(os.environ["MS_RUN_DIR"])


def encode(item):
    if isinstance(item, np.ndarray):
        return item.tolist()
    if isinstance(item, np.generic):
        return item.item()
    raise TypeError(type(item))


def dump(name, item):
    path = output() / name
    op = gzip.open if name.endswith(".gz") else open
    with op(path, "xt", encoding="utf8") as f:
        json.dump(item, f, allow_nan=False, default=encode, sort_keys=True, separators=(",", ":"))
    return sha256(path.read_bytes()).hexdigest()


def layouts(split, count):
    """Generate only the requested split. Exclude the entire old study's seed prefix."""
    from experiments.fourrooms_adaptation.environment.manifests import split_for
    from experiments.fourrooms_adaptation.environment.world import place_task, sample_geometry

    seen = set()
    cases = []
    for seed in range(25000):
        grid = sample_geometry(seed)
        if grid.id in seen:
            continue
        seen.add(grid.id)
        if seed > 716 and split_for(grid.id) == split:
            cases.append(place_task(seed, grid, development=split == "development"))
            if len(cases) == count:
                return cases
    raise ValueError("exhausted unique geometries")


class Proposals:
    """CMA-ES in unconstrained coordinates. Match the entire initial population."""

    def __init__(self, seed, dimensions, method, population=16):
        from cmaes import CMA

        if method not in ("cma", "random"):
            raise ValueError(method)
        self.method = method
        self.size = population
        self.cma = CMA(mean=np.zeros(dimensions), sigma=1.0, seed=seed, population_size=population)
        self.first = True

    def ask(self):
        xs = np.array([self.cma.ask() for _ in range(self.size)])
        if self.first:
            xs[0] = 0.0
            self.first = False
        return xs

    def tell(self, xs, losses):
        if self.method == "cma":
            self.cma.tell(list(zip(xs, np.asarray(losses, dtype=float))))
