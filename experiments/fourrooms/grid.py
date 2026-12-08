"""Materialize development grids and precommit a verifiable held-out test protocol."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

from .manifests import load_cases
from .prepare import preparations, directory

FIELDS = ("manifest", "split", "variant", "method", "seed", "checkpoint", "policy",
          "archive", "output", "lock", "first", "count", "upper_budget", "action_seeds", "exact")
SEEDS = list(range(10))
REPEATS = [0,1,2]


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def head():
    return subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()


def rows_for(root, phase, failed, block=10):
    design = json.loads((root/"design.json").read_text())
    upper = design["upper_budget"]
    plans = list(preparations()) + [(v,m,None) for v in ("A1","A2") for m in ("base","replan")]
    split = "tune" if phase == "dev" else "test"
    n_geometry = {v:len(load_cases(root/"splits",split,v)) for v in ("A1","A2")}
    for seed in (SEEDS if phase == "test" else [0]):
        for variant, method, k in plans:
            if seed in failed and method != "ccpo":
                continue
            case_count = n_geometry[variant]
            if phase == "test" and case_count != 100:
                raise ValueError("expected exactly 100 test geometries for each variant")
            is_policy = method in ("bc","ccpo")
            for exact in ((False,True) if phase == "test" and k else (False,)):
                prep = directory(root,seed,variant,method,k,exact)
                model = root/"models"/f"seed-{seed}"/"dynamics.pt"
                for n in ((16,64,256) if k else (None,)):
                    for first in range(0,case_count,block):
                        group = ("exact" if exact else "learned")
                        label = f"{method}-K{k}-n{n}" if k else method
                        yield {
                            "manifest":str(root/"splits"),"split":split,"variant":variant,"method":method,
                            "seed":seed,"checkpoint":str(model) if not (exact or is_policy) else None,
                            "policy":str(prep/"policy.pt") if is_policy else None,
                            "archive":str(prep/f"archive-{n}.json") if k else None,
                            "output":str(root/"evaluations"/phase/group/f"seed-{seed}"/variant/label/f"{first:04d}"),
                            "lock":str(root/"grids"/"test"/"protocol.json") if phase=="test" else None,
                            "first":first,"count":min(block,case_count-first),"upper_budget":upper,
                            "action_seeds":REPEATS if method=="ccpo" else [0],"exact":exact}


def task_signature(row):
    return digest(encode({key:row[key] for key in FIELDS}).encode())


def distribute(rows, workers):
    if workers < 1 or workers > 100:
        raise ValueError("use between 1 and 100 array workers per grid")
    # Greedy longest-processing-time scheduling. Split at equal geometry
    # boundaries and estimate per-block work from rules, repeats and K replays.
    def cost(row):
        repeats = len(row["action_seeds"])
        rule_count = 4 if row["variant"]=="A1" else row["upper_budget"]//2 + (2 if row["split"]=="test" else 1)
        if row["archive"]:
            k = 1 if "-K1-" in row["output"] else 4
            per_case = 2 * k + 1
        else:
            per_case = 2 if row["method"]=="ccpo" else 1
        return row["count"] * rule_count * repeats * per_case
    groups = [[] for _ in range(min(len(rows),workers))]
    loads = [0]*len(groups)
    for i in sorted(range(len(rows)),key=lambda i:-cost(rows[i])):
        j = min(range(len(loads)),key=loads.__getitem__)
        groups[j].append(i)
        loads[j] += cost(rows[i])
    return groups


def _input_paths(row):
    yield Path(row["manifest"])/"index.json"
    yield Path(row["manifest"])/f"{row['split']}-{row['variant']}.jsonl"
    for key in ("checkpoint","policy","archive"):
        if row[key]:
            yield Path(row[key])


def create(root, phase, workers=52, block=10, pilot_review=None):
    if block < 1:
        raise ValueError("block must be positive")
    root = Path(root).resolve()
    target = root/"grids"/phase
    reports = {s:root/"models"/f"seed-{s}"/"qualification"/"qualification.json"
               for s in (SEEDS if phase == "test" else [0])}
    failed = [s for s,path in reports.items() if not json.loads(path.read_text())["qualified"]]
    rows = list(rows_for(root,phase,failed,block))
    if len({r["output"] for r in rows}) != len(rows):
        raise ValueError("overlapping shard destinations")
    # NFS negative directory caches can outlive a successful mkdir on another
    # node. One coordinator establishes all parents before the array is queued.
    for parent in sorted({Path(r["output"]).parent for r in rows}):
        parent.mkdir(parents=True, exist_ok=True)
    groups = distribute(rows,workers)
    indices = json.dumps(groups)
    data = "".join(encode(row)+"\n" for row in rows)
    inputs = {path for row in rows for path in _input_paths(row)}
    inputs.update(reports.values())
    inputs.add(root/"design.json")
    if phase == "test":
        if not pilot_review:
            raise ValueError("supply reviewed development checks file with --pilot-review")
        inputs.add(Path(pilot_review).resolve())
        selection = root/"ccpo-sensitivity/selection.json"
        inputs.add(selection)
        inputs.update(root/"environment"/name for name in ("image.sha256","freeze.txt"))
    hashes = {str(path):file_digest(path) for path in sorted(inputs)}
    if phase == "test":
        decision = json.loads(selection.read_text())
        adjudication = json.loads(Path(pilot_review).read_text())
        if adjudication.get("selection_sha256") != hashes[str(selection)]:
            raise ValueError("development review differs from the signed CCPO selection")
        expected = str(directory(root,0,"A2","ccpo",None)/"policy.pt")
        routed = {r["policy"] for r in rows if r["method"]=="ccpo" and r["seed"]==0}
        if (routed != {expected} or decision["seed0_checkpoint"] != expected
                or hashes.get(expected) != decision["seed0_checkpoint_sha256"]):
            raise ValueError("held-out seed-zero CCPO differs from adjudicated checkpoint")
    from .timing import PROTOCOL as timing_protocol
    protocol = {
        "schema":1, "phase":phase, "commit":head(), "seeds":SEEDS if phase=="test" else [0],
        "timing":timing_protocol,"study_root": str(root),"qualification_failed":failed,"action_seeds":REPEATS,
        "settings":json.loads((root/"design.json").read_text()),"geometry_block":block,
        "workers":len(groups), "tasks":len(rows),"input_sha256":hashes,
        "grid_sha256":digest(data.encode()),"assignments_sha256":digest(indices.encode()),
        "task_signatures":sorted(task_signature(row) for row in rows),
        "analysis":{"paired_bootstrap_draws":2000,"bootstrap_seed":4812,
                    "primary_A1":"logical AND of opposing mask successes within reset and action seed",
                    "primary_A2":"return and exposure at each budget; probability of exceeding budget",
                    "visual_selection":"lowest eligible manifest ID per category"},
    }
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if json.loads((target/"protocol.json").read_text()) != protocol:
            raise ValueError("existing protocol differs; use a versioned study root for a changed study")
        if file_digest(target/"tasks.jsonl") != protocol["grid_sha256"] or file_digest(target/"workers.json") != protocol["assignments_sha256"]:
            raise ValueError("existing protocol grid or assignments damaged")
        return protocol
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp)/"grid"
        stage.mkdir()
        (stage/"tasks.jsonl").write_text(data)
        (stage/"workers.json").write_text(indices)
        (stage/"protocol.json").write_text(encode(protocol)+"\n")
        os.rename(stage,target)
    return protocol


def verify_test_task(args):
    row = {k:getattr(args,k) for k in FIELDS}
    for key in ("manifest","checkpoint","policy","archive","output","lock"):
        if row[key] is not None:
            row[key] = str(row[key])
    if not row["lock"]:
        raise ValueError("held-out evaluation requires a protocol lock")
    lock = json.loads(Path(row["lock"]).read_text())
    if (lock["phase"] != "test" or lock["commit"] != head() or
            task_signature(row) not in lock["task_signatures"]):
        raise ValueError("test task or worker revision differs from locked grid")
    for path in _input_paths(row):
        if file_digest(path) != lock["input_sha256"][str(path)]:
            raise ValueError(f"locked input changed: {path}")


def run(root,phase,worker):
    from .evaluate import evaluate
    base = Path(root)/"grids"/phase
    protocol = json.loads((base/"protocol.json").read_text())
    if head() != protocol["commit"]:
        raise ValueError("worker revision differs from sealed grid")
    if file_digest(base/"tasks.jsonl") != protocol["grid_sha256"] or file_digest(base/"workers.json") != protocol["assignments_sha256"]:
        raise ValueError("worker schedule or grid differs from lock")
    groups = json.loads((base/"workers.json").read_text())
    tasks = [json.loads(line) for line in (base/"tasks.jsonl").read_text().splitlines()]
    if not 0 <= worker < len(groups):
        raise ValueError("worker index outside grid")
    for i in groups[worker]:
        row = tasks[i]
        print(f"worker={worker} task={i} method={row['method']} seed={row['seed']} first={row['first']}",flush=True)
        evaluate(SimpleNamespace(**row))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command",required=True)
    for cmd in ("dev","lock","run"):
        sub = cmds.add_parser(cmd)
        sub.add_argument("--root",type=Path,required=True)
        if cmd == "run":
            sub.add_argument("--worker",type=int,required=True)
            sub.add_argument("--phase",choices=["dev","test"],required=True)
        else:
            sub.add_argument("--workers",type=int,default=52)
            sub.add_argument("--block",type=int,default=10)
            if cmd=="lock":
                sub.add_argument("--pilot-review",type=Path,required=True)
    args = p.parse_args()
    if args.command=="run":
        run(args.root,args.phase,args.worker)
    else:
        lock = create(args.root,"test" if args.command=="lock" else "dev",args.workers,args.block,
                      getattr(args,"pilot_review",None))
        print(json.dumps({k:lock[k] for k in ("phase","commit","workers","tasks","grid_sha256","qualification_failed")}),flush=True)


if __name__ == "__main__":
    main()
