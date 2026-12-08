"""Stage and publish FourRooms development milestones from reviewed shared-storage outputs."""
import argparse
import gzip
import json
import os
import subprocess
from pathlib import Path

from .manifests import load_cases
from .prepare import directory, preparations
from .publish import save, sha, upload, validate_schema, verify


def model_producer(folder):
    with gzip.open(folder/"qualification"/"qualification-traces.jsonl.gz", "rt") as f:
        first = json.loads(next(f))
    info = first["base"]["provenance"]
    return {"commit":info["code_revision"], "job":info["job_id"]}


def build(root, stage, seeds, project="fourrooms-safety", *, preparations_only=None):
    """Whitelist the named pilot outputs, deriving producer IDs from actual workers."""
    root = Path(root).resolve()
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("expected distinct preparation seeds")
    available = {f"{v}-{m}" + (f"-K{k}" if k is not None else "") for v,m,k in preparations()}
    if preparations_only and (stage != "pilot-preparations" or set(preparations_only) - available):
        raise ValueError("unrecognized pilot preparations")
    catalogs = {"model":[], "dataset":[]}
    def add(kind, file, producer, **info):
        if not file.is_file():
            raise FileNotFoundError(file)
        rel = str(file.relative_to(root))
        catalogs[kind].append({"path":rel, **producer, **info})

    for seed in seeds:
        base = root/"models"/f"seed-{seed}"
        if stage == "qualification":
            producer = model_producer(base)
            stat = json.loads((base/"qualification/qualification.json").read_text())
            if stat["seed"] != seed or stat["checkpoint_sha256"] != sha(base/"dynamics.pt"):
                raise ValueError(f"qualification and checkpoint disagree at {base}")
            fit_stat = json.loads((base/"fit.json").read_text())
            if fit_stat["checkpoint_sha256"] != stat["checkpoint_sha256"]:
                raise ValueError("fit artifact and frozen qualification weights disagree")
            meta = dict(seed=seed, qualified=stat["qualified"],
                        inputs={"qualification_cases":stat["geometry_manifest"],
                                "training_cases":fit_stat["training"]})
            for kind, name in (("model","dynamics.pt"),("model","fit.json"),
                               ("model","qualification/qualification.json"),
                               ("dataset","qualification/qualification-traces.jsonl.gz")):
                add(kind, base/name, producer, **meta)
            media = base/"qualification/media"
            for fixture in sorted(media.glob("*/*/episode.mp4")):
                for name in ("trace.json","episode.png","episode.png.json","episode.mp4","episode.mp4.json"):
                    add("dataset",fixture.parent/name,producer,**meta)
                imagined = fixture.parent/"imagined.json"
                if imagined.exists():
                    add("dataset",imagined,producer,**meta)
        else:
            for variant, method, k in preparations():
                label = f"{variant}-{method}" + (f"-K{k}" if k is not None else "")
                if preparations_only and label not in preparations_only:
                    continue
                folder = directory(root, seed, variant, method, k)
                with (folder/"producer.json").open() as f:
                    produced = json.load(f)
                producer = {key:produced[key] for key in ("commit","job")}
                meta = dict(seed=seed,variant=variant,method=method,k=k, task=produced.get("task"))
                if k is not None:
                    archives = []
                    for file in sorted(folder.glob("archive-*.json")):
                        data = json.loads(file.read_text())
                        n = len(data["history"])
                        if (file.name != f"archive-{n}.json" or data["settings"]["method"] != method
                            or int(data["settings"]["seed"]) != seed or data["settings"]["variant"] != variant):
                            raise ValueError(f"unexpected preparation at {file}")
                        add("model",file,producer,**meta,proposal=n,inputs=data["settings"]["inputs"])
                        archives.append(file)
                    if not archives:
                        raise ValueError(f"no archive checkpoints in {folder}")
                else:
                    stat = json.loads((folder/"preparation.json").read_text())
                    if stat["config"]["seed"] != seed or stat["config"]["method"] != method:
                        raise ValueError(f"training metadata and requested policy differ at {folder}")
                    add("model",folder/"policy.pt",producer,**meta,inputs=stat["config"]["input_hashes"])
                    add("dataset",folder/"preparation.json",producer,**meta)

    # Archive-only pilot waves also expose the versioned catalog as dataset evidence.
    release = root/"hub"/stage
    picked = {"stage":stage, "seeds":seeds, "models":[r["path"] for r in catalogs["model"]]}
    if not picked["models"]:
        raise ValueError("empty pilot model inventory")
    save(release/"selection.json",picked)
    here = {"commit":subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
            "job":os.environ.get("SLURM_JOB_ID","manual")}
    add("dataset",release/"selection.json",here)
    probe_case = load_cases(root/"splits","tune","A1")[0].as_dict()
    for kind, files in catalogs.items():
        spec = dict(root=str(root), project=project, milestone=stage, type=kind, files=files,
                    description=f"FourRooms development {stage} for preparation seeds {seeds}. "
                                "Checkpoints and source provenance are listed in the inventory.",
                    probe_case=probe_case)
        validate_schema(spec)
        save(release/f"{kind}-spec.json",spec)
    return {kind:len(files) for kind,files in catalogs.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=["stage","upload","verify"])
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--milestone",choices=["qualification","pilot-preparations"],required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[0])
    p.add_argument("--project",default="fourrooms-safety")
    p.add_argument("--preparations",nargs="+",help="specific completed pilot labels e.g. A1-bc A2-ccpo A1-evolution-K4")
    args = p.parse_args()
    release = args.root/"hub"/args.milestone
    if args.operation == "stage":
        print(json.dumps(build(args.root,args.milestone,args.seeds,args.project,
                               preparations_only=args.preparations)))
    else:
        for kind in ("model","dataset"):
            receipt = release/f"{kind}-receipt.json"
            if args.operation == "upload":
                report = upload(release/f"{kind}-spec.json", receipt)
            else:
                report = verify(receipt,release/f"{kind}-verified.json",
                                cache_parent=str(release))
            print(json.dumps(report),flush=True)


if __name__ == "__main__":
    main()
