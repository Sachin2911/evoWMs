"""Dispatch a deterministic method/seed preparation grid on compute workers."""
import argparse
import os
import time
import json
import subprocess
import sys
from pathlib import Path


SCHEDULES = {
    "original": [],
    "long": ["--rounds", "120", "--episodes-per-budget", "16"],
    "progressive": ["--rounds", "120", "--episodes-per-budget", "16", "--curriculum", "progressive"],
}


def preparations():
    for variant in ("A1","A2"):
        for method,k in (("evolution",4),("random",4),("map",4),("evolution",1),("random",1)):
            yield variant,method,k
        yield variant,"bc",None
    yield "A2","ccpo",None


def directory(root, seed, variant, method, k, exact=False):
    if method == "ccpo" and (root/"ccpo-sensitivity/selection.json").is_file():
        chosen = json.loads((root/"ccpo-sensitivity/selection.json").read_text())["chosen"]
        if chosen not in SCHEDULES:
            raise ValueError("unknown adjudicated CCPO schedule")
        if chosen != "original":
            return root/"ccpo-sensitivity"/chosen/f"seed-{seed}"
    group = "exact" if exact else "learned"
    label = method if k is None else f"{method}-K{k}"
    return root / "preparations" / group / f"seed-{seed}" / variant / label


def prepare(root, seed, variant, method, k, design, exact=False):
    manifest = root / "splits"
    out = directory(root,seed,variant,method,k,exact)
    model = root / "models" / f"seed-{seed}"
    checkpoint = model / "dynamics.pt"
    if method != "ccpo" and not json.loads((model/"qualification/qualification.json").read_text())["qualified"]:
        print(f"Seed {seed} failed qualification: skip dependent preparation", flush=True)
        return
    base = [sys.executable,"-m"]
    common = ["--seed",str(seed),"--variant",variant,"--method",method,"--manifest",str(manifest)]
    if k:
        cmd = base+["experiments.fourrooms.archive",*common,"--output",str(out),
                    "--upper-budget",str(design["upper_budget"]),"--k",str(k),"--checkpoint",str(checkpoint)]
        if method == "map":
            cmd.extend(["--edges",*map(str, design["map_edges"][variant])])
        if exact:
            cmd.append("--exact")
    else:
        cmd = base+["experiments.fourrooms.train_policy",*common,"--out",str(out),
                    "--max-budget",str(design["upper_budget"])]
        if method == "bc":
            cmd.extend(["--dynamics",str(checkpoint)])
        else:
            cmd.extend(SCHEDULES.get(out.parent.name, []))
    start = time.perf_counter()
    subprocess.run(cmd, check=True)
    producer = {"commit": subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                "job": os.environ["SLURM_JOB_ID"], "task": os.environ.get("MS_TASK_ID"),
                "attempt_seconds": time.perf_counter()-start}
    tmp = out / "producer.tmp"
    tmp.write_text(json.dumps(producer))
    os.replace(tmp,out / "producer.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--task",type=int,required=True)
    p.add_argument("--exact",action="store_true")
    a = p.parse_args()
    rows = [r for r in preparations() if not a.exact or r[2]]
    if not 0 <= a.task < len(rows):
        p.error("preparation index out of range")
    prepare(a.root,a.seed,*rows[a.task],json.loads((a.root/"design.json").read_text()),exact=a.exact)
