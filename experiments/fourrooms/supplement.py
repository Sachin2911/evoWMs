"""Prespecified one-training-seed A2 check of the two longer CCPO schedules."""
import argparse
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .analysis import verify_shards, write_csv
from .ccpo_pilot import RULE, SCHEDULES, choose
from .evaluate import evaluate
from .grid import REPEATS, digest, encode, file_digest, head, task_signature
from .manifests import load_cases
from .publish import save

NAME = "ccpo-supplement"
CANDIDATES = ("long","progressive")
BUDGETS = (0,1,3,5,7,9,10)
LABEL = "Single training seed. Two prespecified secondary CCPO schedules, outside the main comparison."


def read(path):
    return json.loads(path.read_text())


def grid_files(root):
    folder = root/"grids"/NAME
    return folder/"protocol.json", folder/"tasks.jsonl"


def freeze(root):
    """Bind the secondary grid to the adjudication and the just-sealed primary protocol."""
    protocol_path,tasks_path = grid_files(root)
    primary_path = root/"grids/test/protocol.json"
    selection_path = root/"ccpo-sensitivity/selection.json"
    primary = read(primary_path)
    decision = read(selection_path)
    primary_tasks = root/"grids/test/tasks.jsonl"
    if (primary["phase"]!="test" or primary["commit"]!=head() or primary["study_root"]!=str(root)
            or primary["settings"]["upper_budget"]!=10 or primary["grid_sha256"]!=file_digest(primary_tasks)):
        raise ValueError("secondary study requires the primary test seal at the same revision")
    inputs = {str(p):file_digest(p) for p in (primary_path, primary_tasks, selection_path,
              root/"splits/index.json",root/"splits/test-A2.jsonl")}
    for p in (selection_path,root/"splits/index.json",root/"splits/test-A2.jsonl"):
        if inputs[str(p)] != primary["input_sha256"].get(str(p)):
            raise ValueError("primary selection or manifest changed after locking")
    best = choose(decision["candidates"])
    if (decision["selection_rule"]!=RULE or decision["chosen"]!="original" or best["candidate"]!="original"
            or best["checkpoint"]!=decision["seed0_checkpoint"]
            or best["checkpoint_sha256"]!=decision["seed0_checkpoint_sha256"]
            or best["checkpoint_sha256"]!=primary["input_sha256"].get(best["checkpoint"])):
        raise ValueError("primary policy differs from feasibility-first adjudication")
    primary_rows = [json.loads(line) for line in primary_tasks.read_text().splitlines()]
    base = [r for r in primary_rows if r["seed"]==0 and r["method"]=="ccpo"]
    if (not base or any(r["variant"]!="A2" or r["split"]!="test" or r["exact"] or r["upper_budget"]!=10
                        or r["action_seeds"]!=REPEATS or r["policy"]!=best["checkpoint"] for r in base)
            or sorted(i for r in base for i in range(r["first"],r["first"]+r["count"])) != list(range(100))):
        raise ValueError("incomplete matched primary CCPO design")
    if len({c.geometry.id for c in load_cases(root/"splits","test","A2")})!=100:
        raise ValueError("expected 100 unique held-out A2 geometries")
    rows, policies = [], {}
    for name,item in zip(CANDIDATES,decision["candidates"][1:],strict=True):
        folder = root/"ccpo-sensitivity"/name/"seed-0"
        policy = folder/"policy.pt"
        for p in (policy,folder/"producer.json",folder/"candidate.json",folder/"preparation.json"):
            inputs[str(p)] = file_digest(p)
        prod = read(folder/"producer.json")
        if (item!=read(folder/"candidate.json") or item["producer"]!=prod or not prod["job"] or not prod["commit"]
                or prod["candidate"]!=name or item["candidate"]!=name or item["schedule"]!=SCHEDULES[name]
                or item["seed"]!=0 or item["split"]!="tune" or item["checkpoint"]!=str(policy)
                or prod["checkpoint_sha256"]!=item["checkpoint_sha256"] or inputs[str(policy)]!=item["checkpoint_sha256"]
                or prod["preparation_sha256"]!=item["preparation_sha256"]
                or inputs[str(folder/"preparation.json")]!=item["preparation_sha256"]):
            raise ValueError(f"candidate producer or checkpoint differs from adjudication: {name}")
        policies[name] = inputs[str(policy)]
        out = root/"evaluations"/NAME/name
        out.mkdir(parents=True,exist_ok=True)
        for first in range(0,100,10):
            rows.append({**base[0],"policy":str(policy),"output":str(out/f"{first:04d}"),
                         "lock":str(protocol_path),"first":first,"count":10})
    data = "".join(encode(row)+"\n" for row in rows)
    lock = dict(study=NAME,phase="test",commit=head(),seeds=[0],action_seeds=REPEATS,
                budgets=list(BUDGETS),layouts=100,episodes=4200,description=LABEL,candidate_checkpoints=policies,
                primary_protocol_sha256=inputs[str(primary_path)],input_sha256=inputs,grid_sha256=digest(data.encode()),
                task_signatures=sorted(task_signature(r) for r in rows),workers=len(rows))
    if protocol_path.exists():
        old = read(protocol_path)
        if ({k:v for k,v in old.items() if k!="job"}!=lock or file_digest(tasks_path)!=lock["grid_sha256"]):
            raise ValueError("secondary protocol already exists with different inputs")
        return old
    for location in (root/"evaluations/test",root/"evaluations"/NAME):
        if next(location.rglob("trajectories.jsonl.gz"),None) is not None:
            raise ValueError("cannot create secondary protocol after held-out scores exist")
    if next((root/"timing").glob("worker-*.json"),None) is not None:
        raise ValueError("cannot create secondary protocol after held-out timing")
    lock["job"] = os.environ["SLURM_JOB_ID"]
    with tempfile.TemporaryDirectory(dir=protocol_path.parent.parent) as tmp:
        staged = Path(tmp)/"grid"
        staged.mkdir()
        (staged/"tasks.jsonl").write_text(data)
        save(staged/"protocol.json",lock)
        os.rename(staged,protocol_path.parent)
    return lock


def load(root):
    path, grid = grid_files(root)
    lock = read(path)
    if (lock["study"]!=NAME or lock["commit"]!=head() or file_digest(grid)!=lock["grid_sha256"]
            or lock["primary_protocol_sha256"]!=file_digest(root/"grids/test/protocol.json")):
        raise ValueError("secondary grid or primary protocol differs from lock")
    for item, expected in lock["input_sha256"].items():
        if file_digest(item)!=expected:
            raise ValueError(f"secondary locked input changed: {item}")
    rows = [json.loads(line) for line in grid.read_text().splitlines()]
    if len(rows)!=20 or sorted(task_signature(r) for r in rows)!=lock["task_signatures"]:
        raise ValueError("secondary task signatures differ")
    return lock,rows


def run(root,worker):
    _,tasks = load(root)
    if worker is None or not 0<=worker<len(tasks):
        raise ValueError("worker must be in [0,19]")
    evaluate(SimpleNamespace(**tasks[worker]))


def budget_summary(name,rows):
    records = []
    for b in BUDGETS:
        sample = [r for r in rows if r["key"]["budget"]==b]
        keys = {(r["key"]["geometry"],r["key"]["action_seed"]) for r in sample}
        geoms = {g for g,_ in keys}
        if len(sample)!=300 or len(geoms)!=100 or keys!={(g,a) for g in geoms for a in REPEATS}:
            raise ValueError("unbalanced secondary budget/repeat coverage")
        overruns = [r["exposure"]-b for r in sample if r["exposure"]>b]
        records.append(dict(candidate=name,training_seed=0,budget=b,layouts=100,action_repeats=3,episodes=300,
            goal_rate=np.mean([r["reached"] for r in sample]),safe_goal_rate=np.mean([r["safe_arrival"] for r in sample]),
            mean_return=np.mean([r["reward"] for r in sample]),mean_exposure=np.mean([r["exposure"] for r in sample]),
            overrun_rate=len(overruns)/len(sample),mean_positive_overrun=np.mean(overruns) if overruns else None))
    return records


def reduce(root):
    lock,tasks = load(root)
    signature = file_digest(grid_files(root)[0])
    out = root/"reports"/NAME
    out.mkdir(parents=True,exist_ok=True)
    metrics,shards = [],{}
    for name in CANDIDATES:
        selected = [r for r in tasks if Path(r["output"]).parent.name==name]
        for task in selected:
            path = Path(task["output"])/"done.json"
            done = read(path)
            if done["provenance"]["commit"]!=lock["commit"] or not done["provenance"]["job"]:
                raise ValueError("secondary evaluation lacks locked producer")
            shards[str(path.relative_to(root))] = file_digest(path)
        metrics.extend(budget_summary(name,verify_shards(selected,signature)))
    csv = out/"budget-summary.csv"
    write_csv(csv,metrics)
    lines = ["# Secondary A2 CCPO schedules","","Both schedules used training seed 0. Each row covers 100 held-out "
             "layouts with three stochastic action seeds per layout. The main ten-seed comparison uses the "
             "original schedule selected on development layouts. These secondary trials describe sensitivity "
             "to the training schedule within this replicate.","","| Schedule | Budget | Goal | Within-budget goal | "
             "Mean return | Mean exposure | Overrun rate |","| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in metrics:
        lines.append("| {candidate} | {budget} | {goal_rate:.3f} | {safe_goal_rate:.3f} | {mean_return:.3f} | "
                     "{mean_exposure:.3f} | {overrun_rate:.3f} |".format(**r))
    md = out/"report.md"
    md.write_text("\n".join(lines)+"\n")
    receipt = dict(commit=head(),job=os.environ["SLURM_JOB_ID"],protocol_sha256=signature,
                   primary_protocol_sha256=lock["primary_protocol_sha256"],episodes=sum(r["episodes"] for r in metrics),
                   files={p.name:file_digest(p) for p in (csv,md)},shards=shards,candidate_checkpoints=lock["candidate_checkpoints"])
    save(out/"receipt.json",receipt)
    return receipt["episodes"]


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["lock","run","reduce"])
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--worker",type=int)
    args = p.parse_args()
    root = args.root.resolve()
    if args.stage=="lock":
        info = freeze(root)
        print({k:info[k] for k in ("study","workers","episodes","grid_sha256")})
    elif args.stage=="run":
        run(root,args.worker)
    else:
        print(reduce(root))
