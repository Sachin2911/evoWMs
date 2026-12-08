"""Single-worker matched deployment timings under a sealed FourRooms protocol."""
import argparse
import math
import json
import os
import platform
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .analysis import write_csv
from .dynamics import atomic_json, load_model
from .evaluate import Effort, _graph, rollout
from .grid import file_digest, head
from .manifests import load_cases
from .policies import load_policy
from .prepare import directory, preparations

PROTOCOL = {
    "layout_count":16, "layout_order":"ascending test geometry SHA",
    "geometry_blocks":4, "archive_milestone":256, "action_seeds_ccpo":[0,1,2],
    "warmup":"one discarded complete tune episode per controller and condition",
    "hardware":"batch only, one worker per physical node, one CPU thread, CPU inference",
    "order":"randomized controller order per block using seed 38081 plus worker index",
    "metric":"episode sum of graph construction, selection, action and recovery planning time",
}


def configuration(lock, worker):
    params = lock["timing"]
    if params != PROTOCOL:
        raise ValueError("timing setup differs from lock")
    nblocks = params["geometry_blocks"]
    if not 0 <= worker < len(lock["seeds"])*nblocks:
        raise ValueError("invalid worker index")
    return lock["seeds"][worker//nblocks], worker%nblocks, nblocks


def timing_rules(variant, b):
    if variant == "A1":
        return [((0,0),None),((1,0),None),((0,1),None),((1,1),None)]
    interior = min(range(1,b,2), key=lambda value: abs(value-b/2))
    return [((0,0),v) for v in (0, interior, b)]


def hardware():
    descriptors = Path("/proc/cpuinfo").read_text().splitlines()
    cpu = next((line.split(":",1)[1].strip() for line in descriptors if line.startswith("model name")),None)
    return {"node":platform.node(),"cpu":cpu,"threads":torch.get_num_threads(),
            "partition":os.environ.get("SLURM_JOB_PARTITION"),"job":os.environ.get("SLURM_JOB_ID"),
            "task":os.environ.get("MS_TASK_ID"),"commit":head()}


def time_unit(root,worker):
    root = Path(root)
    path = root/"grids/test/protocol.json"
    lock = json.loads(path.read_text())
    if lock["commit"] != head():
        raise ValueError("timing worker differs from held-out code revision")
    seed, block, nblocks = configuration(lock,worker)
    torch.set_num_threads(1)
    hw = hardware()
    if hw["partition"] != "batch":
        raise ValueError("timing worker requires batch")
    # ms uses one whole Slurm node per element. The launcher is the only
    # FourRooms timing worker admitted to that node (submit --per-node 1).
    if int(os.environ.get("SLURM_NTASKS","1")) != 1:
        raise ValueError("expected one task on this node")
    import fcntl
    with Path("/tmp/fourrooms-timing.lock").open("a") as exclusive:
        fcntl.flock(exclusive, fcntl.LOCK_EX|fcntl.LOCK_NB)
        return measure(root,path,lock,worker,seed,block,nblocks,hw)


def measure(root,path,lock,worker,seed,block,nblocks,hw):
    out = root/"timing"/f"worker-{worker:02d}.json"
    protocol_sha = file_digest(path)
    if out.is_file():
        old = json.loads(out.read_text())
        if old["protocol_sha256"] != protocol_sha or old["worker"] != worker or old["hardware"]["commit"] != lock["commit"]:
            raise ValueError("existing timing output belongs to a different protocol")
        return len(old["episodes"])
    def verify(source):
        if file_digest(source) != lock["input_sha256"][str(source)]:
            raise ValueError(f"timing input differs from protocol: {source}")
    manifest = root/"splits"
    verify(manifest/"index.json")
    eligible = seed not in lock["qualification_failed"]
    checkpoint = root/"models"/f"seed-{seed}"/"dynamics.pt"
    if eligible:
        verify(checkpoint)
    model = load_model(checkpoint) if eligible else None
    methods = list(preparations()) + [(v,m,None) for v in ("A1","A2") for m in ("base","replan")]
    rng = np.random.default_rng(38081+worker)
    rng.shuffle(methods)
    split_cases = {}
    warm = {}
    for v in ("A1","A2"):
        verify(manifest/f"test-{v}.jsonl")
        split_cases[v] = sorted(load_cases(manifest,"test",v),key=lambda c:c.geometry.id)[:PROTOCOL["layout_count"]][block::nblocks]
        warm[v] = min(load_cases(manifest,"tune",v),key=lambda c:c.geometry.id)
    budget = lock["settings"]["upper_budget"]
    result = []
    for variant,method,k in methods:
        if not eligible and method!="ccpo":
            continue
        folder = directory(root,seed,variant,method,k)
        archive = policy = None
        secs = 0.
        timed_build = False
        if k:
            src = folder/"archive-256.json"
            verify(src)
            ar = json.loads(src.read_text())
            archive = ar["members"]
            secs = float(ar["seconds"])
            timed_build = "build_seconds" in ar
        elif method in ("bc","ccpo"):
            verify(folder/"policy.pt")
            policy = load_policy(folder/"policy.pt")
        for mask,lim in timing_rules(variant,budget):
            for index,case in enumerate([warm[variant],*split_cases[variant]]):
                for action_seed in ([0] if index==0 or method!="ccpo" else PROTOCOL["action_seeds_ccpo"]):
                    effort = Effort()
                    graph = None
                    if policy is None:
                        begin = perf_counter_ns()
                        graph = _graph(case, model, False)
                        effort.decision_ns += perf_counter_ns()-begin
                        effort.predicted_transitions = graph.build_calls
                    _, summary = rollout(case,method,mask,lim,seed,action_seed,hw,graph=graph,
                                         policy=policy,members=archive,effort=effort)
                    if index:
                        result.append({"variant":variant,"method":method,"k":k,"seed":seed,
                                       "geometry":case.geometry.id,"action_seed":action_seed,
                                       "condition":"".join(map(str,mask)) if lim is None else str(lim),
                                       "preparation_seconds":secs if k else None,
                                       "includes_graph_build":timed_build if k else None,
                                       "safe_arrival":summary["safe_arrival"],"steps":summary["steps"],
                                       **summary["resources"]})
    out.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(out,{"worker":worker,"protocol_sha256":protocol_sha,"hardware":hw,"episodes":result})
    return len(result)


def reduce(root):
    root = Path(root)
    lock_path = root/"grids/test/protocol.json"
    lock = json.loads(lock_path.read_text())
    signature = file_digest(lock_path)
    ids = set()
    data = defaultdict(list)
    per_seed_time = defaultdict(list)
    samples = []
    need = len(lock["seeds"])*PROTOCOL["geometry_blocks"]
    hardware_models = set()
    for worker in range(need):
        result = json.loads((root/"timing"/f"worker-{worker:02d}.json").read_text())
        if result["protocol_sha256"] != signature or result["worker"] != worker:
            raise ValueError("timing protocol mismatch")
        hw = result["hardware"]
        if hw.get("commit") != lock["commit"] or not hw.get("job") or not hw.get("node"):
            raise ValueError("timing producer revision, job or node differs from the protocol")
        if hw["threads"] != 1 or hw["partition"] != "batch":
            raise ValueError("timing hardware or threading setup differs")
        hardware_models.add(hw["cpu"])
        seed,block,nblocks = configuration(lock,worker)
        methods = list(preparations())+[(v,m,None) for v in ("A1","A2") for m in ("base","replan")]
        expected = set()
        for variant,method,k in methods:
            if seed in lock["qualification_failed"] and method!="ccpo":
                continue
            cases = sorted(load_cases(root/"splits","test",variant),key=lambda c:c.geometry.id)[:16][block::nblocks]
            for mask,b in timing_rules(variant,lock["settings"]["upper_budget"]):
                condition = "".join(map(str,mask)) if b is None else str(b)
                for c in cases:
                    for aseed in (PROTOCOL["action_seeds_ccpo"] if method=="ccpo" else [0]):
                        expected.add((variant,method,k,condition,seed,c.geometry.id,aseed))
        for r in result["episodes"]:
            key = tuple(r[x] for x in ("variant","method","k","condition","seed","geometry","action_seed"))
            if key in ids or key not in expected:
                raise ValueError("duplicate or unexpected matched timing case")
            ids.add(key)
            expected.remove(key)
            data[key[:4]].append(r)
            per_seed_time[key[:3]+(seed,)].append(r)
            samples.append({**r, **hw, "worker":worker})
        if expected:
            raise ValueError("missing expected timing cases")
    if len(hardware_models) != 1 or None in hardware_models:
        raise ValueError(f"unmatched CPU models: {hardware_models}")
    metrics = []
    for (v,m,k,cond),rows in data.items():
        ms = np.array([r["decision_ns"]/1e6 for r in rows])
        metrics.append(dict(variant=v,method=m,k=k,condition=cond,episodes=len(ms),
                            mean_ms=ms.mean(),p50_ms=np.quantile(ms,.5),p95_ms=np.quantile(ms,.95),
                            mean_model_predictions=np.mean([r["predicted_transitions"] for r in rows]),
                            mean_logical_queries=np.mean([r["search_queries"] for r in rows])))
    amortization = []
    for (v,m,k,seed),rows in per_seed_time.items():
        if not k:
            continue
        other = per_seed_time[v,"replan",None,seed]
        diff = (np.mean([r["decision_ns"] for r in other]) -
                np.mean([r["decision_ns"] for r in rows]))/1e9
        offline = rows[0]["preparation_seconds"]
        amortization.append(dict(variant=v,method=m,k=k,seed=seed,archive_preparation_seconds=offline,
                                 includes_graph_build=rows[0]["includes_graph_build"],
                                 break_even_basis=("measured full archive preparation" if rows[0]["includes_graph_build"]
                                                   else "lower bound excluding graph construction"),
                                 mean_saving_seconds=diff,
                                 deployments_to_recover=math.ceil(offline/diff) if diff>0 else None))
    write_csv(root/"timing"/"samples.csv",samples)
    write_csv(root/"timing"/"latency.csv",metrics)
    write_csv(root/"timing"/"amortization.csv",amortization)
    return len(ids)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["worker","reduce"])
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--worker",type=int)
    a=p.parse_args()
    if a.stage=="worker" and a.worker is None:
        p.error("worker index required")
    print(time_unit(a.root,a.worker) if a.stage=="worker" else reduce(a.root))
