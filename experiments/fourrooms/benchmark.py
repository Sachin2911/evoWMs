"""Compute-node CPU packing pilot on a fixed set of development planning workloads."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import resource
import time
from pathlib import Path

from .dynamics import atomic_json, load_model
from .manifests import load_cases
from .planner import PoseGraph, plan
from .world import Simulator


def _initialize(manifest, checkpoint, gate):
    import torch
    torch.set_num_threads(1)
    global cases, model
    cases = load_cases(manifest, "tune", "A1")
    model = load_model(checkpoint)
    # Parent measures the work only after every worker has loaded its inputs.
    gate.wait(timeout=180)


def _exercise(index):
    case = cases[index % len(cases)]
    graph = PoseGraph(case.geometry, model.successor)
    digest = hashlib.sha256()
    calls = graph.build_calls
    # Exercise both fast unconstrained ranking and resource-constrained planning.
    for weights, mask, budget in (([0.] * 16, (0,0), None), ([float(i % 3) for i in range(16)], (0,0), None),
                                  (None, (1,0), None), (None, (0,0), 4)):
        route = plan(case, graph, weights=weights, mask=mask, budget=budget)
        calls += route.calls
        sim = Simulator(case, mask=mask, budget=budget)
        try:
            for action in route.actions:
                if sim.done:
                    break
                sim.step(action)
            digest.update(repr((route.actions, sim.pose, sim.exposure, sim.reached)).encode())
        finally:
            sim.close()
    return (index, digest.hexdigest(), calls, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, os.getpid())


def benchmark(manifest, checkpoint, output, workers=(1,2,4,6), workloads=24):
    if workloads < max(workers) or min(workers) <= 0:
        raise ValueError("provide at least one workload per worker")
    ctx = mp.get_context("spawn")
    waves, expected = [], None
    for n in workers:
        gate = ctx.Barrier(n + 1)
        start = time.perf_counter()
        with ctx.Pool(n, _initialize, (manifest, checkpoint, gate)) as pool:
            gate.wait(timeout=180)
            ready = time.perf_counter()
            rows = pool.map(_exercise, range(workloads), chunksize=1)
            wall = time.perf_counter() - ready
        results = [(idx, sha, calls) for idx, sha, calls, *_ in rows]
        if expected is not None and results != expected:
            raise RuntimeError("packing changed workload results")
        expected = results
        peak_by_pid = {pid: max(row[3] for row in rows if row[4] == pid) for *_, pid in rows}
        waves.append({"workers": n, "workloads": workloads, "work_per_second": workloads / wall,
                      "work_seconds": wall, "setup_seconds": ready-start,
                      "sum_worker_peak_rss_kib": sum(peak_by_pid.values()),
                      "observed_workers": len(peak_by_pid)})
    report = {"packing": waves, "node": platform.node(), "job_id": os.environ.get("SLURM_JOB_ID"),
              "sha256_of_result_keys": hashlib.sha256(json.dumps(expected).encode()).hexdigest(),
              "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
              "scope": "CPU planning and simulator replay, one thread per worker"}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", nargs="+", type=int, default=[1,2,4,6])
    parser.add_argument("--workloads", type=int, default=24)
    print(json.dumps(benchmark(**vars(parser.parse_args()))))
