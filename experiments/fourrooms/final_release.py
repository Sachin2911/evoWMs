"""Stage the complete FourRooms experiment from verified study outputs and publish private releases."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from .grid import task_signature
from .manifests import load_cases
from .pilot_hub import model_producer
from .prepare import directory, preparations
from .publish import retry, safe_path, save, sha, source, upload, validate_schema, verify


SEEDS = list(range(10))
RESULT_FILES = ("done.json", "summaries.jsonl.gz", "trajectories.jsonl.gz", "counterfactuals.jsonl.gz")
ANALYSIS_FILES = (
    "metrics.csv", "seed-metrics.csv", "paired-differences.csv", "route-switches.csv",
    "archive-resources.csv", "a1-search.png", "a2-budgets.png", "a2-return-cost.png",
    "search-queries.png", "analysis.md",
)
LINEAGE_KEYS = ("splits", "design", "protocol", "packing", "analysis", "gallery",
                "environment", "pilot", "adjudication", "timing", "paper_report")


def read(path):
    return json.loads(Path(path).read_text())


def origin(record):
    return {"commit": record["commit"], "job": record["job"],
            **({"task":record["task"]} if record.get("task") is not None else {})}


def development_bundle(root, dest, *, expected_tasks=148, expected_episodes=6336):
    """Archive the signed original pilot grid and its scored bytes with portable member paths."""
    grid = root/"grids"/"dev"
    sealed = {f:(grid/f).read_bytes() for f in ("protocol.json","tasks.jsonl","workers.json")}
    lock = json.loads(sealed["protocol.json"])
    pilot = read(root/"reports/dev/pilot-review.json")
    tasks = [json.loads(line) for line in sealed["tasks.jsonl"].splitlines()]
    workers = json.loads(sealed["workers.json"])
    digest = lambda data: hashlib.sha256(data).hexdigest()
    if (lock["phase"]!="dev" or lock["study_root"]!=str(root) or lock["seeds"]!=[0]
            or len(tasks)!=expected_tasks or lock["tasks"]!=len(tasks)
            or lock["grid_sha256"]!=digest(sealed["tasks.jsonl"]) or lock["grid_sha256"]!=pilot["grid_sha256"]
            or pilot["protocol_sha256"]!=digest(sealed["protocol.json"])
            or lock["assignments_sha256"]!=digest(sealed["workers.json"]) or len(workers)!=lock["workers"]
            or sorted(i for group in workers for i in group)!=list(range(len(tasks)))
            or sorted(task_signature(t) for t in tasks)!=lock["task_signatures"]
            or len({t["output"] for t in tasks})!=len(tasks) or pilot["scored_episodes"]!=expected_episodes):
        raise ValueError("development grid differs from original audited pilot")

    def add_member(archive,name,stream,size):
        info = tarfile.TarInfo(str(safe_path(name)))
        info.size = size
        info.mode = 0o644
        archive.addfile(info,stream)

    class CheckedReader:
        def __init__(self, stream):
            self.stream = stream
            self.digest = hashlib.sha256()
        def read(self,n):
            chunk = self.stream.read(n)
            self.digest.update(chunk)
            return chunk

    episodes = 0
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
        with gzip.GzipFile(fileobj=tmp,filename="",mode="wb",mtime=0,compresslevel=1) as compressed:
            with tarfile.open(fileobj=compressed,mode="w|",format=tarfile.PAX_FORMAT) as archive:
                for name,data in sorted(sealed.items()):
                    add_member(archive,f"grids/dev/{name}",io.BytesIO(data),len(data))
                for t in sorted(tasks,key=lambda t:t["output"]):
                    rel = Path(t["output"]).relative_to(root)
                    if rel.parts[:2]!=("evaluations","dev") or t["split"]!="tune" or t["seed"]!=0:
                        raise ValueError("unexpected development task path, split or seed")
                    done_key = str(rel/"done.json")
                    raw = source(root,done_key).read_bytes()
                    done = json.loads(raw)
                    cfg = done["configuration"]
                    fields = ("variant","method","seed","split","first","count","action_seeds","exact","upper_budget")
                    inputs = {"splits":lock["input_sha256"][str(Path(t["manifest"])/"index.json")]}
                    for role,field in (("dynamics","checkpoint"),("archive","archive"),("policy","policy")):
                        if t[field]:
                            inputs[role] = lock["input_sha256"][t[field]]
                    conditions = 4 if t["variant"]=="A1" else t["upper_budget"]//2+1
                    count = t["count"]*conditions*len(t["action_seeds"])
                    if (set(done["files"])!=set(RESULT_FILES[1:]) or done["rows"]!=count
                            or done["provenance"]["commit"]!=lock["commit"] or not done["provenance"]["job"]
                            or cfg["commit"]!=lock["commit"] or cfg["inputs"]!=inputs
                            or any(cfg[k]!=t[k] for k in fields)):
                        raise ValueError(f"development shard receipt differs from signed task: {rel}")
                    episodes += count
                    add_member(archive,done_key,io.BytesIO(raw),len(raw))
                    for filename,expected in sorted(done["files"].items()):
                        name = str(rel/filename)
                        with source(root,name).open("rb") as stream:
                            checked = CheckedReader(stream)
                            add_member(archive,name,checked,os.fstat(stream.fileno()).st_size)
                            if checked.digest.hexdigest()!=expected or stream.read(1):
                                raise ValueError(f"development shard checksum mismatch: {name}")
        if episodes!=expected_episodes:
            raise ValueError("development bundle differs from audited episode denominator")
        tmp.flush()
        try:
            os.link(tmp.name,dest)
        except FileExistsError:
            if sha(tmp.name)!=sha(dest):
                raise ValueError("existing development bundle differs from verified inputs")
    return dict(scored_episodes=episodes,development_tasks=len(tasks),
                tar_members=3+len(tasks)*len(RESULT_FILES),grid_sha256=lock["grid_sha256"])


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


def sensitivity_receipts(root, add, locked):
    selection = root/"ccpo-sensitivity"/"selection.json"
    if locked.get(str(selection)) != sha(selection):
        raise ValueError("CCPO sensitivity selection differs from held-out lock")
    add("dataset",selection,read(selection))
    add("dataset",selection.with_suffix(".md"),read(selection))
    folder = root/"hub"/"ccpo-sensitivity"
    catalog = folder/"selection.json"
    dataset_spec = read(folder/"dataset-spec.json")
    rel = str(catalog.relative_to(root))
    staged = next(r for r in dataset_spec["files"] if r["path"] == rel)
    add("dataset",catalog,staged)
    for kind in ("model","dataset"):
        rp = folder/f"{kind}-receipt.json"
        vp = folder/f"{kind}-verified.json"
        receipt, checked = read(rp), read(vp)
        keys = ("repo","revision","index_sha256","prefix","type","url")
        if (receipt["type"] != kind or not receipt["prefix"].startswith("releases/ccpo-sensitivity-")
                or any(receipt[k]!=checked[k] for k in keys)
                or checked["verified_files"] != len(read(folder/f"{kind}-spec.json")["files"])
                or kind == "model" and set(checked["reloaded_models"]) != set(read(catalog)["models"])):
            raise ValueError(f"CCPO sensitivity {kind} verification differs from release")
        add("dataset",rp,{"commit":receipt["upload_commit"],"job":receipt["job"]})
        add("dataset",vp,{"commit":checked["code_revision"],"job":checked["verification_job"]})


def pinned_supplement_models(root, checkpoint_hashes, dest, add, producer):
    """Bind both already-trained diagnostic policies to the previously verified private model revision."""
    hub = root/"hub"/"ccpo-sensitivity"
    ref = read(hub/"model-verified.json")
    src = Path(retry(lambda: hf_hub_download(ref["repo"], f"{ref['prefix']}/index.json",
                                             repo_type="model", revision=ref["revision"])))
    if sha(src) != ref["index_sha256"]:
        raise ValueError("supplement model release inventory differs from pinned checksum")
    files = {row["path"]:row for row in read(src)["files"]}
    models = {}
    if set(checkpoint_hashes) != {"long","progressive"}:
        raise ValueError("incorrect supplemental checkpoint schedules")
    for candidate,digest in sorted(checkpoint_hashes.items()):
        rel = f"ccpo-sensitivity/{candidate}/seed-0/policy.pt"
        row = files[rel]
        if (row["sha256"] != digest or sha(source(root,rel)) != digest
                or rel not in ref["reloaded_models"] or row.get("schedule") != candidate):
            raise ValueError(f"supplement checkpoint differs from pinned model: {candidate}")
        models[candidate] = {"path":rel,"sha256":digest,"producer":origin(row),
                             "url":f"https://huggingface.co/{ref['repo']}/blob/{ref['revision']}/{ref['prefix']}/{rel}"}
    dest.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dest/"model-inventory.json")
    add("dataset",dest/"model-inventory.json",{"commit":ref["upload_commit"],"job":ref["job"]})
    save(dest/"frozen-models.json",{**{k:ref[k] for k in ("repo","revision","prefix","index_sha256")},
                                    "models":models})
    add("dataset",dest/"frozen-models.json",producer)


def stage_supplement(root, add, main_lock_digest, producer):
    name = "ccpo-supplement"
    grid,report = root/"grids"/name,root/"reports"/name
    lock_file,task_file = grid/"protocol.json",grid/"tasks.jsonl"
    lock,receipt = read(lock_file),read(report/"receipt.json")
    tasks = [json.loads(line) for line in task_file.read_text().splitlines()]
    digest,policies = sha(lock_file),lock["candidate_checkpoints"]
    if (lock["study"]!=name or lock["phase"]!="test" or lock["primary_protocol_sha256"]!=main_lock_digest
            or lock["grid_sha256"]!=sha(task_file) or receipt["protocol_sha256"]!=digest
            or receipt["primary_protocol_sha256"]!=main_lock_digest or receipt["candidate_checkpoints"]!=policies
            or sorted(task_signature(t) for t in tasks)!=sorted(lock["task_signatures"])):
        raise ValueError("supplement report, task grid or primary protocol binding changed")
    for raw,expected in lock["input_sha256"].items():
        path = source(root,str(Path(raw).relative_to(root)))
        if sha(path)!=expected:
            raise ValueError(f"locked supplemental input changed: {path}")
    add("dataset",lock_file,lock)
    add("dataset",task_file,lock)
    if set(receipt["files"])!={"budget-summary.csv","report.md"}:
        raise ValueError("incomplete supplementary report")
    for filename,expected in receipt["files"].items():
        path = report/filename
        if sha(path)!=expected:
            raise ValueError(f"supplementary table or report changed: {filename}")
        add("dataset",path,receipt)
    add("dataset",report/"receipt.json",receipt)
    shards = {}
    blocks = set()
    episodes = 0
    for t in tasks:
        out = Path(t["output"])
        schedule = out.parent.name
        first = t["first"]
        expected = root/"evaluations"/name/schedule/f"{first:04d}"
        policy = root/"ccpo-sensitivity"/schedule/"seed-0"/"policy.pt"
        if (schedule not in policies or out!=expected or t["policy"]!=str(policy) or t["count"]!=10
                or t["seed"]!=0 or t["split"]!="test" or t["variant"]!="A2" or t["method"]!="ccpo"
                or t["action_seeds"]!=[0,1,2] or t["exact"] or t["lock"]!=str(lock_file)):
            raise ValueError("incorrect supplemental held-out episode configuration")
        blocks.add((schedule,first))
        done_file = out/"done.json"
        shard = read(done_file)
        cfg = shard["configuration"]
        if (cfg["inputs"]["protocol"]!=digest or cfg["inputs"]["policy"]!=policies[schedule]
                or shard["provenance"]["commit"]!=lock["commit"]
                or set(shard["files"])!=set(RESULT_FILES[1:])):
            raise ValueError("supplement evaluation receipt does not match locked inputs")
        shards[str(done_file.relative_to(root))] = sha(done_file)
        episodes += shard["rows"]
        meta = dict(study=name,schedule=schedule,seed=0,first=first,count=t["count"])
        for fname in RESULT_FILES:
            if fname!="done.json" and sha(out/fname)!=shard["files"][fname]:
                raise ValueError(f"supplemental score shard changed: {out/fname}")
            add("dataset",out/fname,shard["provenance"],**meta)
    if (len(tasks)!=20 or blocks!={(s,i) for s in ("long","progressive") for i in range(0,100,10)}
            or receipt["shards"]!=shards or receipt["episodes"]!=episodes):
        raise ValueError("supplement scorer and reducer coverage differ")
    pinned_supplement_models(root,policies,root/"hub"/"final"/name,add,producer)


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
    for name in ("results.md","report-inputs.json"):
        add("dataset",args.analysis_dir.resolve()/name,parents["paper_report"])
    for name in ("freeze.txt","image.sha256"):
        add("dataset",root/"environment"/name,parents["environment"])
    for name in ("pilot-review.json","pilot-review.md","pilot-curves.csv"):
        add("dataset",root/"reports"/"dev"/name,parents["pilot"])
    pilot_bundle = release/"development-trajectories.tar.gz"
    bundle_info = development_bundle(root,pilot_bundle)
    add("dataset",pilot_bundle,here,**bundle_info)
    adjudication = source(root,jobs["adjudication"]["path"])
    if lock["input_sha256"].get(str(adjudication)) != sha(adjudication):
        raise ValueError("development adjudication is absent from held-out lock")
    sensitivity_receipts(root,add,lock["input_sha256"])
    stage_supplement(root,add,lock_digest,here)
    if str(adjudication.relative_to(root)) not in catalogs["dataset"]:
        add("dataset",adjudication,parents["adjudication"])
    for worker in range(len(lock["seeds"])*lock["timing"]["geometry_blocks"]):
        path = root/"timing"/f"worker-{worker:02d}.json"
        record = read(path)
        if (record["worker"] != worker or record["protocol_sha256"] != lock_digest
                or record["hardware"]["commit"] != lock["commit"] or not record["episodes"]):
            raise ValueError(f"timing worker differs from held-out lock: {path}")
        add("dataset",path,record["hardware"])
    for name in ("samples.csv","latency.csv","amortization.csv"):
        add("dataset",root/"timing"/name,parents["timing"])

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
    report = read(args.analysis_dir/"report-inputs.json")
    if (str(report["job"]) != str(parents["paper_report"]["job"])
            or report["commit"] != parents["paper_report"]["commit"]
            or sha(args.analysis_dir/"results.md") != report["output_sha256"]):
        raise ValueError("paper report or its producer changed")
    for raw,digest in report["sha256"].items():
        key = str(Path(raw).relative_to(root))
        if not any(key in catalog for catalog in catalogs.values()) or sha(source(root,key)) != digest:
            raise ValueError(f"paper report input missing from release or changed: {key}")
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

To recreate all figures, materialize the indexed files from both final Hub
prefixes into the recorded study root, preserving their relative paths.
The supplemental reducer also requires the original seed-zero sensitivity
model and evidence prefixes. Use the revisions in
`hub/ccpo-sensitivity/model-verified.json` and `hub/ccpo-sensitivity/dataset-verified.json` relative to the study
root. The policy links and hashes are in `hub/final/ccpo-supplement/frozen-models.json`.
Run each reduction at its recorded producer revision from a clean clone:

```bash
git checkout --detach {parents['analysis']['commit']}
python -m experiments.fourrooms.analysis --tasks {tasksfile} --lock {lockfile} --output fourrooms-reanalysis
git checkout --detach {parents['gallery']['commit']}
python -m experiments.fourrooms.gallery --tasks {tasksfile} --output fourrooms-regallery
git checkout --detach {parents['timing']['commit']}
python -m experiments.fourrooms.timing reduce --root {root}
git checkout --detach {lock['commit']}
python -m experiments.fourrooms.supplement reduce --root {root}
git checkout --detach {parents['paper_report']['commit']}
python -m experiments.fourrooms.paper_report --root {root} --analysis-dir fourrooms-reanalysis
```

The held-out lock references the original worker root and frozen SHA. The receipt
verifier accepts any cache location and checks each artifact against SHA-256.
The original development pilot bundle at `hub/final/development-trajectories.tar.gz`
contains 6,336 episodes in 148 shards. Extract it into an empty directory.
Member paths are relative to the study root. The original protocol, tasks,
assignments and shard receipts retain their exact recorded bytes.
""")
    add("dataset",restore,here)
    probe_case = load_cases(root/"splits","tune","A1")[0].as_dict()
    for kind,table in catalogs.items():
        spec = dict(root=str(root),project=args.project,milestone="final",type=kind,
                    files=sorted(table.values(),key=lambda item:item["path"]),probe_case=probe_case,
                    description=(f"Final A1/A2 experiment. Qualified {10-len(failed)}/10 dynamics "
                                 f"replicates, {len(tasks)} registered held-out shards. See the metrics, "
                                 "paired differences, preparation costs, failures, and visual gallery in the evidence release."))
        if kind == "dataset":
            summary = str((args.analysis_dir.resolve()/"analysis.md").relative_to(root))
            spec["entrypoints"] = {
                "Study results":str((args.analysis_dir.resolve()/"results.md").relative_to(root)),
                "Statistical analysis":summary,
                "Report input inventory":str((args.analysis_dir.resolve()/"report-inputs.json").relative_to(root)),
                "Development adjudication":str(adjudication.relative_to(root)),
                "Original development grid and 6,336 scored episodes (tar.gz)":str(pilot_bundle.relative_to(root)),
                "CCPO sensitivity selection":"ccpo-sensitivity/selection.md",
                "Verified sensitivity model revision":"hub/ccpo-sensitivity/model-verified.json",
                "Verified sensitivity evidence revision":"hub/ccpo-sensitivity/dataset-verified.json",
                "Seed-zero supplementary held-out diagnostics":"reports/ccpo-supplement/report.md",
                "Revision-pinned supplementary policy checkpoints":"hub/final/ccpo-supplement/frozen-models.json",
                "Isolated deployment latency":"timing/latency.csv",
                "Archive amortization":"timing/amortization.csv",
                "Reproduction instructions":str(restore.relative_to(root)),
            }
        validate_schema(spec)
        save(release/f"{kind}-spec.json",spec)
    return {kind:len(table) for kind,table in catalogs.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("stage","upload","verify","development-bundle"))
    p.add_argument("--root",type=Path,default=Path("/datasets/smohan/fourrooms/a-dec08"))
    p.add_argument("--project",default="fourrooms-safety")
    p.add_argument("--packing",type=Path)
    p.add_argument("--analysis-dir",type=Path)
    p.add_argument("--gallery-dir",type=Path,nargs="+")
    p.add_argument("--producers",type=Path)
    args = p.parse_args()
    args.root = args.root.resolve()
    release = args.root/"hub"/"final"
    if args.operation=="development-bundle":
        output = release/"development-trajectories.tar.gz"
        print(json.dumps({**development_bundle(args.root,output),"sha256":sha(output)}),flush=True)
        return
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
