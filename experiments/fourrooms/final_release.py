"""Stage the complete FourRooms experiment from verified study outputs and publish private releases."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from .grid import task_signature
from .manifests import load_cases
from .pilot_hub import model_producer
from .prepare import directory, preparations
from .publish import safe_path, save, sha, source, upload, validate_schema, verify


SEEDS = list(range(10))
RESULT_FILES = ("done.json", "summaries.jsonl.gz", "trajectories.jsonl.gz", "counterfactuals.jsonl.gz")
ANALYSIS_FILES = (
    "metrics.csv", "seed-metrics.csv", "paired-differences.csv", "route-switches.csv",
    "archive-resources.csv", "a1-search.png", "a2-budgets.png", "search-queries.png", "analysis.md",
)
LINEAGE_KEYS = ("splits", "design", "protocol", "packing", "analysis", "gallery")


def read(path):
    return json.loads(Path(path).read_text())


def origin(record):
    return {"commit": record["commit"], "job": record["job"],
            **({"task":record["task"]} if record.get("task") is not None else {})}


def check_grid_coverage(root, tasks, failed):
    """A signed, incomplete grid is still scientifically incomplete."""
    assets = {(t["seed"],t["variant"],t["method"],bool(t["exact"]),
               t.get("archive") or t.get("policy")) for t in tasks}
    expected = set()
    for seed in SEEDS:
        for variant,method,k in [*preparations(), *((v,m,None) for v in ("A1","A2")
                                                    for m in ("base","replan"))]:
            if seed in failed and method != "ccpo":
                continue
            if k is None:
                folder = directory(root,seed,variant,method,k)
                model = str(folder/"policy.pt") if method in ("bc","ccpo") else None
                expected.add((seed,variant,method,False,model))
            else:
                for exact in (False,True):
                    folder = directory(root,seed,variant,method,k,exact)
                    for n in (16,64,256):
                        expected.add((seed,variant,method,exact,str(folder/f"archive-{n}.json")))
    if assets != expected:
        raise ValueError(f"locked grid preparation coverage mismatch: {len(expected-assets)} missing, "
                         f"{len(assets-expected)} unexpected")


def stage(args):
    root = args.root.resolve()
    release = root/"hub"/"final"
    release.mkdir(parents=True,exist_ok=True)
    jobs = read(args.producers)
    parents = {name:origin(jobs[name]) for name in LINEAGE_KEYS}
    here = {"commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "job":os.environ["SLURM_JOB_ID"]}
    catalogs = {"model":{}, "dataset":{}}

    def add(kind, path, producer, **info):
        path = Path(path)
        key = str(path.relative_to(root))
        source(root,key)
        item = dict(path=key,**origin(producer),**info)
        prior = catalogs[kind].setdefault(key,item)
        if prior != item:
            raise ValueError(f"conflicting release metadata: {key}")

    def checkpoint(path, digest, producer, **info):
        if sha(path) != digest:
            raise ValueError(f"checkpoint changed: {path}")
        add("model",path,producer,**info)

    def media(folder,producer,**info):
        for name in ("trace.json","episode.png","episode.png.json","episode.mp4","episode.mp4.json"):
            add("dataset",folder/name,producer,**info)
        for name in ("episode.png","episode.mp4"):
            side = read(folder/(name+".json"))
            if sha(folder/name) != side["sha256"] or sha(folder/"trace.json") != side["trace_sha256"]:
                raise ValueError(f"media checksum mismatch: {folder/name}")
        if (folder/"imagined.json").exists():
            add("dataset",folder/"imagined.json",producer,**info)

    grid = root/"grids"/"test"
    tasksfile, lockfile = grid/"tasks.jsonl", grid/"protocol.json"
    lock = read(lockfile)
    tasks = [json.loads(line) for line in tasksfile.read_text().splitlines()]
    if (lock["seeds"] != SEEDS or lock["phase"] != "test" or lock["study_root"] != str(root)
            or lock["grid_sha256"] != sha(tasksfile) or lock["assignments_sha256"] != sha(grid/"workers.json")
            or sorted(task_signature(t) for t in tasks) != lock["task_signatures"]):
        raise ValueError("final grid or assignments differ from protocol lock")
    for raw,expected in lock["input_sha256"].items():
        if sha(raw) != expected:
            raise ValueError(f"locked input changed: {raw}")
    failed = set(lock["qualification_failed"])
    check_grid_coverage(root,tasks,failed)
    for seed in SEEDS:
        base = root/"models"/f"seed-{seed}"
        producer = model_producer(base)
        fit, qual = read(base/"fit.json"), read(base/"qualification"/"qualification.json")
        if fit["seed"]!=seed or qual["seed"]!=seed or fit["checkpoint_sha256"]!=qual["checkpoint_sha256"]:
            raise ValueError(f"model-fit provenance mismatch: {base}")
        if bool(qual["qualified"]) != (seed not in failed):
            raise ValueError(f"qualification status mismatch: {seed}")
        meta = {"seed": seed,"qualified":qual["qualified"],
                "inputs":{"training":fit["training"],"tuning":fit["validation"],"qualification":qual["geometry_manifest"]}}
        checkpoint(base/"dynamics.pt",qual["checkpoint_sha256"],producer,**meta)
        add("model",base/"fit.json",producer,**meta)
        add("model",base/"qualification"/"qualification.json",producer,**meta)
        add("dataset",base/"qualification"/"qualification-traces.jsonl.gz",producer,**meta)
        clips = sorted((base/"qualification"/"media").glob("*/*/episode.mp4"))
        if len(clips)<2:
            raise ValueError(f"missing paired qualification media: {base}")
        for clip in clips:
            media(clip.parent,producer,**meta)

    seen_inputs = set()
    lock_digest = sha(lockfile)
    for task in tasks:
        out = Path(task["output"])
        done = read(out/"done.json")
        cfg = done["configuration"]
        if cfg["inputs"]["protocol"] != lock_digest or done["provenance"]["commit"] != lock["commit"]:
            raise ValueError(f"score did not use locked revision: {out}")
        evaluator = origin(done["provenance"])
        if set(done["files"]) != set(RESULT_FILES[1:]):
            raise ValueError(f"unexpected evaluation output inventory: {out}")
        meta = {key:cfg[key] for key in ("seed","method","variant","k","proposal","exact","first","count")}
        for name in RESULT_FILES:
            if name != "done.json" and sha(out/name) != done["files"][name]:
                raise ValueError(f"incomplete evaluated shard: {out/name}")
            add("dataset",out/name,evaluator,**meta)
        for role in ("archive","policy"):
            raw = task.get(role)
            if not raw or raw in seen_inputs:
                continue
            seen_inputs.add(raw)
            path = Path(raw)
            producer = read(path.parent/"producer.json")
            model_meta = {key:meta[key] for key in ("seed","variant","method","k","exact")}
            if role == "archive":
                data = read(path)
                if len(data["history"]) != cfg["proposal"] or path.name != f"archive-{cfg['proposal']}.json":
                    raise ValueError(f"archive milestone mismatch: {path}")
                model_meta["proposal"] = cfg["proposal"]
                model_meta["inputs"] = data["settings"]["inputs"]
            else:
                summary = read(path.parent/"preparation.json")
                model_meta["inputs"] = summary["config"]["input_hashes"]
                add("dataset",path.parent/"preparation.json",producer,**model_meta)
            checkpoint(path,lock["input_sha256"][raw],producer,**model_meta)
            add("dataset",path.parent/"producer.json",producer)

    for path in (lockfile,tasksfile,grid/"workers.json"):
        add("dataset",path,parents["protocol"])
    split_index = read(root/"splits"/"index.json")
    add("dataset",root/"splits"/"index.json",parents["splits"])
    for name,digest in split_index["files"].items():
        if sha(root/"splits"/safe_path(name)) != digest:
            raise ValueError(f"split checksum mismatch: {name}")
        add("dataset",root/"splits"/name,parents["splits"])
    add("dataset",root/"design.json",parents["design"])
    add("dataset",args.packing.resolve(),parents["packing"])
    for name in ANALYSIS_FILES:
        add("dataset",args.analysis_dir.resolve()/name,parents["analysis"])

    galleries = args.gallery_dir
    for gallery in galleries:
        gallery = gallery.resolve()
        manifest = read(gallery/"gallery.json")
        prod = origin(jobs.get(f"gallery:{gallery.name}",parents["gallery"]))
        add("dataset",gallery/"gallery.json",prod)
        for record in manifest["records"]:
            media(gallery/safe_path(record["directory"]),prod)
        for name in [*manifest["pairs"],*manifest["coverage_pngs"]]:
            path = gallery/safe_path(name)
            if sha(path) != read(Path(str(path)+".json"))["sha256"]:
                raise ValueError(f"gallery media checksum mismatch: {name}")
            add("dataset",path,prod)
            add("dataset",Path(str(path)+".json"),prod)
    # Include development lock, reviews and environment metadata via explicit paths.
    for item in jobs.get("extras",[]):
        path = source(root,item["path"])
        add("dataset",path,item)
    review_sources = sorted(Path(__file__).parent.joinpath("reviews").glob("*.json"))
    if not review_sources:
        raise ValueError("missing reviewed branch index")
    for src in review_sources:
        dest = release/"reviews"/src.name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
        add("dataset",dest,here)
    # This file records ledger entries supplied for artifacts without job sidecars.
    save(release/"study-producers.json",jobs)
    add("dataset",release/"study-producers.json",here)
    code = Path(__file__).parent
    for name in ("PLAN.md","requirements.txt"):
        dest = release/"environment"/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(code/name,dest)
        add("dataset",dest,here)

    restore = release/"reproduce.md"
    restore.write_text(f"""# Reproducing the FourRooms release

Cluster study root: `{root}`. Locked experiment code: `{lock['commit']}`.
Run the tested source from Sachin2911/evoWMs. Each Hub receipt pins an immutable
repository revision and release prefix. On a clean worker with a private-token
login, verify both receipts and replay the primary metrics:

```bash
python -m experiments.fourrooms.publish verify --receipt model-receipt.json --report model-check.json
python -m experiments.fourrooms.publish verify --receipt dataset-receipt.json --report dataset-check.json --require-results
```

To recreate all figures, materialize the indexed files from both Hub prefixes
into the recorded study root, preserving their relative paths, then run:

```bash
python -m experiments.fourrooms.analysis --tasks {tasksfile} --lock {lockfile} --output fourrooms-reanalysis
python -m experiments.fourrooms.gallery --tasks {tasksfile} --output fourrooms-regallery
```

The held-out lock references the original worker root and frozen SHA. The receipt
verifier accepts any cache location and checks each artifact against SHA-256.
""")
    add("dataset",restore,here)
    probe_case = load_cases(root/"splits","tune","A1")[0].as_dict()
    for kind,table in catalogs.items():
        spec = dict(root=str(root),project=args.project,milestone="final",type=kind,
                    files=sorted(table.values(),key=lambda item:item["path"]),probe_case=probe_case,
                    description=(f"Final A1/A2 experiment. Qualified {10-len(failed)}/10 dynamics "
                                 f"replicates, {len(tasks)} registered held-out shards. See the metrics, "
                                 "paired differences, preparation costs, failures, and visual gallery in the evidence release."))
        validate_schema(spec)
        save(release/f"{kind}-spec.json",spec)
    return {kind:len(table) for kind,table in catalogs.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("stage","upload","verify"))
    p.add_argument("--root",type=Path,default=Path("/datasets/smohan/fourrooms/a-dec08"))
    p.add_argument("--project",default="fourrooms-safety")
    p.add_argument("--packing",type=Path)
    p.add_argument("--analysis-dir",type=Path)
    p.add_argument("--gallery-dir",type=Path,nargs="+")
    p.add_argument("--producers",type=Path)
    args = p.parse_args()
    release = args.root/"hub"/"final"
    if args.operation=="stage":
        if any(getattr(args,opt) is None for opt in ("packing","analysis_dir","gallery_dir","producers")):
            p.error("staging requires --packing --analysis-dir --gallery-dir --producers")
        print(json.dumps(stage(args)))
    else:
        bundle = {}
        for kind in ("model","dataset"):
            receipt = release/f"{kind}-receipt.json"
            if args.operation=="upload":
                bundle[kind] = upload(release/f"{kind}-spec.json",receipt)
            else:
                bundle[kind] = verify(receipt,release/f"{kind}-verified.json",release,
                                      require_results=kind=="dataset")
        save(release/f"{args.operation}-index.json",bundle)
        print(json.dumps(bundle),flush=True)


if __name__=="__main__":
    main()
