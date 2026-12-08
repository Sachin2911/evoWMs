"""Publish reviewed FourRooms artifacts to private, ownership-marked Hugging Face repos."""
from __future__ import annotations

import argparse
import csv
import gzip
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from huggingface_hub.errors import RepositoryNotFoundError
from requests.exceptions import ConnectionError as HTTPConnectionError, Timeout

from .dynamics import load_model
from .manifests import load_cases
from .planner import plan
from .policies import condition, load_policy, observation, VersatileCritic
from .world import Case


MARKER = "fourrooms-project.json"
ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,100}$")
SHA = re.compile(r"^[0-9a-f]{40}$")
BAD = {"token", "credentials", "password", "secrets"}
WEIGHTS = {"policy.pt", "dynamics.pt"}
ARCHIVE = re.compile(r"^archive-\d+\.json$")
FORMATS = {".md", ".json", ".jsonl", ".gz", ".png", ".mp4", ".pdf", ".svg", ".csv",
           ".parquet", ".txt", ".sha256", ".yaml", ".yml", ".toml"}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(json_bytes(value))
    os.replace(tmp.name, path)


def safe_path(value):
    if not isinstance(value,str) or not value or "\\" in value:
        raise ValueError(f"invalid release path: {value!r}")
    path = PurePosixPath(value)
    if str(path) != value or path.is_absolute() or any(
        part.startswith(".") or part.lower() in BAD or not re.fullmatch(r"[\w.-]+",part)
        for part in path.parts
    ):
        raise ValueError(f"unsafe release path: {value!r}")
    return path


def source(root, name):
    p = root / safe_path(name)
    if not p.is_file() or not p.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"allowlisted source missing or external: {name}")
    return p


def validate_schema(spec):
    if spec["type"] not in ("model","dataset"):
        raise ValueError("choose model or dataset")
    for key in ("project","milestone"):
        if not ID.fullmatch(spec[key]):
            raise ValueError(f"invalid {key}")
    if not spec["files"]:
        raise ValueError("empty release allowlist")
    paths = set()
    for row in spec["files"]:
        path = safe_path(row["path"])
        src = safe_path(row.get("source", row["path"]))
        if (str(path) in paths or not row.get("job") or
            not SHA.fullmatch(str(row.get("commit","")))):
            raise ValueError("duplicate path or missing producer job/full SHA")
        valid_name = lambda p: p.suffix in FORMATS or p.name in WEIGHTS
        if not valid_name(src) or not valid_name(path):
            raise ValueError(f"unsupported file: {src}")
        if (path.name in WEIGHTS or ARCHIVE.fullmatch(path.name)) and spec["type"] != "model":
            raise ValueError("checkpoint belongs in model repository")
        if path.name == "index.json" and len(path.parts) == 1:
            raise ValueError("index.json is reserved at release root")
        paths.add(str(path))
    if any(str(safe_path(value)) not in paths for value in spec.get("entrypoints",{}).values()):
        raise ValueError("release entrypoint missing from allowlist")
    return spec


def build_spec(args):
    rows = [json.loads(line) for line in args.allowlist.read_text().splitlines() if line.strip()]
    for row in rows:
        row.setdefault("job", args.producer_job)
        row.setdefault("commit", args.producer_commit)
    spec = dict(type=args.type,root=str(args.root.resolve()),project=args.project,
                milestone=args.milestone,files=rows,description=args.description)
    if args.manifest:
        spec["probe_case"] = load_cases(args.manifest,"tune","A1")[0].as_dict()
    validate_schema(spec)
    for row in rows:
        source(args.root,row.get("source",row["path"]))
    save(args.spec,spec)


@lru_cache(maxsize=2)
def probe_graph(case):
    from .evaluate import _graph
    return _graph(case,None,True)


def probe(path, basename, case):
    if basename == "dynamics.pt":
        return {"argmax_48_features":load_model(path).choices}
    if basename == "policy.pt":
        actor = load_policy(path)
        state = torch.as_tensor(observation(case,case.start,0,0)).unsqueeze(0)
        ctx = torch.as_tensor(condition((0,0),0,actor.max_budget)).unsqueeze(0)
        with torch.inference_mode():
            result = {"actor_logits":actor(state,ctx).flatten().tolist()}
            if actor.method == "ccpo":
                data = torch.load(path,map_location="cpu",weights_only=True)
                for key in ("reward_critic","cost_critic"):
                    critic = VersatileCritic()
                    critic.load_state_dict(data[key])
                    result[key] = critic(state,ctx).flatten().tolist()
        return result
    if ARCHIVE.fullmatch(basename):
        members = json.loads(path.read_text())["members"]
        paths = [plan(case,probe_graph(case),weights=m["weights"]) for m in members]
        from .evaluate import eligible
        selected = []
        for mask in ((0,0),(1,0),(0,1)):
            candidates = [i for i,r in enumerate(paths) if eligible(r,case,mask,None)]
            selected.append(min(candidates,key=lambda i:len(paths[i].actions)) if candidates else -1)
        return {"member":selected, "lengths":[len(r.actions) if r.reached else -1 for r in paths]}
    return None


def inventory(spec):
    validate_schema(spec)
    root = Path(spec["root"])
    case = Case.from_dict(spec["probe_case"]) if spec.get("probe_case") else None
    entries = []
    for row in spec["files"]:
        key = row["path"]
        path = source(root, row.get("source",key))
        base = Path(key).name
        if (base in WEIGHTS or ARCHIVE.fullmatch(base)) and case is None:
            raise ValueError("checkpoint verification requires a development probe case")
        entries.append({**{k:v for k,v in row.items() if k != "source"},
                        "sha256":sha(path), "bytes":path.stat().st_size, "probe":probe(path,base,case)})
    return {"schema":1,"project":spec["project"],"milestone":spec["milestone"],"type":spec["type"],
            **({"entrypoints":spec["entrypoints"]} if spec.get("entrypoints") else {}),
            "description":spec.get("description",""),"probe_case":spec.get("probe_case"),
            "files":sorted(entries,key=lambda r:r["path"])}


def check_downloads(index, folder):
    case = Case.from_dict(index["probe_case"]) if index.get("probe_case") else None
    tested = []
    for row in index["files"]:
        path = source(folder,row["path"])
        if path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
            raise ValueError(f"artifact checksum mismatch: {path}")
        if row["probe"] is not None:
            actual = probe(path,Path(row["path"]).name,case)
            if actual.keys() != row["probe"].keys():
                raise ValueError(f"loader result schema mismatch: {path}")
            for name,expected in row["probe"].items():
                if name in ("actor_logits","reward_critic","cost_critic"):
                    np.testing.assert_allclose(actual[name],expected,rtol=1e-5,atol=1e-6)
                elif actual[name] != expected:
                    raise ValueError(f"discrete reload disagreement: {path} {name}")
            tested.append(row["path"])
    return tested


def private_repo(api, namespace, project, kind):
    repo = f"{namespace}/{project}-{'models' if kind == 'model' else 'evidence'}"
    marker = {"project":project,"study":"evoWMs/experiments/fourrooms","type":kind}
    try:
        info = api.repo_info(repo,repo_type=kind)
    except RepositoryNotFoundError:
        api.create_repo(repo,repo_type=kind,private=True,exist_ok=False)
        api.create_commit(repo,repo_type=kind,commit_message="Initialize private FourRooms project",
                          operations=[CommitOperationAdd(MARKER,json_bytes(marker))])
        info = api.repo_info(repo,repo_type=kind)
    if not info.private:
        raise ValueError("refusing to publish to a public repository")
    if MARKER not in api.list_repo_files(repo,repo_type=kind,revision=info.sha):
        raise ValueError(f"existing repository lacks experiment marker: {repo}; select a fresh project name")
    marker_path = hf_hub_download(repo,MARKER,repo_type=kind,revision=info.sha)
    if json.loads(Path(marker_path).read_text()) != marker:
        raise ValueError("existing Hub repository belongs to another project")
    return repo,info.sha


def transient_delay(error, attempt):
    """Use the resolver's rate-limit hint for recoverable HTTP or transport failures."""
    item = error
    while item is not None:
        response = getattr(item,"response",None)
        if response is not None and getattr(response,"status_code",None):
            if response.status_code not in (408, 429, 500, 502, 503, 504):
                return None
            wait = response.headers.get("Retry-After","")
            if wait.isdigit():
                return max(1,int(wait))
            limit = re.search(r"(?:^|;)\s*t=(\d+)",response.headers.get("RateLimit",""))
            if limit and response.status_code == 429:
                return 1+int(limit[1])
            return min(180,5*2**attempt)
        if isinstance(item,(HTTPConnectionError,Timeout)):
            return min(180,5*2**attempt)
        item = item.__cause__ or item.__context__
    return None


def retry(operation):
    for attempt in range(8):
        try:
            return operation()
        except Exception as exc:
            delay = transient_delay(exc,attempt)
            if attempt==7 or delay is None:
                raise
            time.sleep(delay)


def commit_batch(api,repo,kind,head,entries,message):
    """Resume a commit even when the Hub accepted it before disconnecting."""
    def commit():
        latest = api.repo_info(repo,repo_type=kind).sha
        pending = entries
        if latest != head:
            paths = set(api.list_repo_files(repo,repo_type=kind,revision=latest))
            # Every batch includes an immutable, content-addressed release path.
            pending = [(p,s) for p,s in entries if p not in paths or p == "README.md"]
            if all(p=="README.md" for p,_ in pending):
                return latest
        operations = [CommitOperationAdd(p,s) for p,s in pending]
        return api.create_commit(repo,repo_type=kind,parent_commit=latest,
                                 operations=operations,commit_message=message).oid
    return retry(commit)


def upload(spec_file,receipt):
    spec = json.loads(Path(spec_file).read_text())
    index = inventory(spec)
    api = HfApi()
    namespace = retry(api.whoami)["name"]
    kind, project, stage = spec["type"],spec["project"],spec["milestone"]
    repo,head = retry(lambda: private_repo(api,namespace,project,kind))
    # Include digest in directory key so corrections never overwrite an older inventory.
    fingerprint = hashlib.sha256(json_bytes(index)).hexdigest()
    prefix = f"releases/{stage}-{fingerprint[:16]}"
    existing = set(retry(lambda: api.list_repo_files(repo,repo_type=kind,revision=head)))
    root = Path(spec["root"])
    pending = []
    rows = {r["path"]:r for r in spec["files"]}
    for entry in index["files"]:
        key = entry["path"]
        dest = f"{prefix}/{key}"
        if dest not in existing:
            path = source(root,rows[key].get("source",key))
            pending.append((dest,path))
    for i in range(0,len(pending),64):
        head = commit_batch(api,repo,kind,head,pending[i:i+64],
                            f"Upload {stage} files {i+1}–{min(i+64,len(pending))}")
    card = f"""# FourRooms safety {kind} release

{spec.get("description","")}

Milestone **{stage}** includes {len(index["files"])} allowlisted files. The inventory
records producer revisions, qualification artifacts and deterministic reload probes.

[Revision inventory]({prefix}/index.json)

Load dynamics via `experiments.fourrooms.dynamics.load_model`; load categorical
policies via `experiments.fourrooms.policies.load_policy`. Genome JSON files
contain members' 16 spatial weights. Reproduce verification on a cluster worker
with `python -m experiments.fourrooms.publish verify --receipt RECEIPT --report REPORT`.
The indexed producer SHAs identify the matching source in Sachin2911/evoWMs.
"""
    if index.get("entrypoints"):
        card += "\n"+"\n".join(f"- [{label}]({prefix}/{name})" for label,name in index["entrypoints"].items())+"\n"
    if f"{prefix}/index.json" not in existing:
        head = commit_batch(api,repo,kind,head,[(f"{prefix}/index.json",json_bytes(index)),
                          ("README.md",card.encode())],f"Seal {stage} inventory {fingerprint[:16]}")
    url = "https://huggingface.co/" + ("datasets/" if kind=="dataset" else "") + repo
    result = dict(repo=repo, type=kind, revision=head, prefix=prefix, index_sha256=fingerprint,
                  url=f"{url}/tree/{head}/{prefix}", job=os.environ.get("SLURM_JOB_ID"),
                  upload_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    save(receipt,result)
    return result


def verify_result_release(index, folder):
    """Regenerate primary metrics from released step traces and replay two scored cases."""
    from .analysis import recompute
    from .world import Geometry, Simulator
    tables = [r for r in index["files"] if Path(r["path"]).name == "metrics.csv"]
    if len(tables) != 1:
        raise ValueError("result release must include one metrics.csv")
    sums = defaultdict(lambda:[0.,0])
    seen_layouts = set()
    episodes = 0
    replayed = {}
    for row in index["files"]:
        path = Path(row["path"])
        if path.name != "trajectories.jsonl.gz":
            continue
        secondary = path.parts[:2] == ("evaluations","ccpo-supplement")
        if secondary != (row.get("study")=="ccpo-supplement"):
            raise ValueError("released trace location differs from its signed study")
        if secondary:
            continue
        paired = {}
        totals = defaultdict(lambda:[0.,0])
        seen = set()
        layouts = set()
        with gzip.open(folder/row["path"],"rt") as stream:
            for line in stream:
                trace = json.loads(line)
                key = trace["key"]
                if key["split"] != "test":
                    continue
                scored = recompute(trace)
                episodes += 1
                group = tuple("" if key[k] is None else str(key[k])
                              for k in ("variant","method","k","proposal","exact"))
                cell = (key["seed"],key["geometry"])
                condition = key["budget"] if key["budget"] is not None else tuple(key["mask"])
                identity = group,cell,condition,key["action_seed"]
                if identity in seen:
                    raise ValueError("duplicate released episode")
                seen.add(identity)
                layouts.add((group,cell))
                if key["variant"] == "A1":
                    mask = tuple(key["mask"])
                    if mask in ((0,1),(1,0)):
                        pair = group,cell,key["action_seed"]
                        stored = paired.setdefault(pair,{})
                        if mask in stored:
                            raise ValueError("repeated primary A1 trace")
                        stored[mask] = scored["safe_arrival"]
                else:
                    for name, val in (("reward",scored["reward"]),("cost",scored["cumulative_cost"]),
                                      ("safe",scored["safe_arrival"]),("violation",scored["violation"])):
                        stat = totals[group,str(key["budget"]),name,cell]
                        stat[0] += val
                        stat[1] += 1
                if key["variant"] not in replayed and scored["steps"] and not key["exact"]:
                    geometry = Geometry(tuple("".join("#" if w else "." for w in rr) for rr in trace["walls"]))
                    case = Case(key["case_seed"],geometry,tuple(trace["start"]),tuple(trace["goal"]),trace["horizon"])
                    sim = Simulator(case,mask=tuple(key["mask"] or (0,0)), budget=key["budget"])
                    try:
                        for step in trace["steps"]:
                            observed = sim.step(step["action"])
                            if observed.pose != tuple(step["pose"]) or observed.reward != step["reward"]:
                                raise ValueError("release replay disagrees with recorded step")
                        if not sim.done or sim.outcome != scored["outcome"]:
                            raise ValueError("release replay disagrees with terminal state")
                    finally:
                        sim.close()
                    replayed[key["variant"]] = key

        if not seen_layouts.isdisjoint(layouts):
            raise ValueError("duplicate released seed and geometry block")
        seen_layouts.update(layouts)
        for (group,cell,_),pair in paired.items():
            if set(pair) != {(0,1),(1,0)}:
                raise ValueError("missing A1 rule reversal")
            stat = totals[group,"paired","safe",cell]
            stat[0] += int(all(pair.values()))
            stat[1] += 1
        for (group,cond,metric,_), (value,count) in totals.items():
            stat = sums[group,cond,metric]
            stat[0] += value / count
            stat[1] += 1
    if set(replayed) != {"A1","A2"}:
        raise ValueError("both variants need a replayable scored episode")
    declared = set()
    with (folder/tables[0]["path"]).open() as stream:
        for row in csv.DictReader(stream):
            if not (row["variant"]=="A1" and row["condition"]=="paired" and row["metric"]=="safe"
                    or row["variant"]=="A2" and row["metric"] in ("reward","cost","safe","violation")):
                continue
            group = tuple(row[k] for k in ("variant","method","k","proposal","exact"))
            field = group,row["condition"],row["metric"]
            if field not in sums or field in declared:
                raise ValueError("metric table and released trace groups differ")
            declared.add(field)
            val,count = sums[field]
            if int(row["n_cells"]) != count or not np.isclose(val/count,float(row["value"]),rtol=0,atol=1e-10):
                raise ValueError(f"released primary metric differs: {field}")
    if declared != set(sums):
        raise ValueError("primary metrics missing from released table")
    return {"replayed":replayed,"primary_metrics":len(sums),"scored_traces":episodes}


def verify_supplement_release(index, folder):
    """Re-score every secondary held-out step trace from its private-release bytes."""
    from .analysis import read_rows, recompute
    from .supplement import BUDGETS, CANDIDATES, budget_summary
    name = "ccpo-supplement"
    lock_path = folder/"grids"/name/"protocol.json"
    lock = json.loads(lock_path.read_text())
    report_dir = folder/"reports"/name
    receipt = json.loads((report_dir/"receipt.json").read_text())
    if (receipt["protocol_sha256"]!=sha(lock_path) or
            lock["primary_protocol_sha256"]!=sha(folder/"grids"/"test"/"protocol.json")):
        raise ValueError("released supplemental and primary protocols disagree")
    cases = load_cases(folder/"splits","test","A2")
    scores = {candidate:[] for candidate in CANDIDATES}
    blocks = set()
    for row in index["files"]:
        path = Path(row["path"])
        if path.name!="trajectories.jsonl.gz" or row.get("study")!=name:
            continue
        candidate,first = row["schedule"],row["first"]
        expected_path = Path("evaluations")/name/candidate/f"{first:04d}"/path.name
        if (path!=expected_path or candidate not in scores or row["seed"]!=0 or row["count"]!=10
                or (candidate,first) in blocks):
            raise ValueError("released supplement trace differs from its scored block")
        blocks.add((candidate,first))
        expected = {(c.geometry.id,b,a) for c in cases[first:first+10]
                    for b in BUDGETS for a in (0,1,2)}
        for trace in read_rows(folder/path):
            key = trace["key"]
            ident = key["geometry"],key["budget"],key["action_seed"]
            if (ident not in expected or key["variant"]!="A2" or key["split"]!="test" or key["method"]!="ccpo"
                    or key["seed"]!=0 or key["exact"] or trace["rule"]!={"budget":key["budget"]}):
                raise ValueError("unregistered supplemental episode")
            expected.remove(ident)
            scores[candidate].append({**recompute(trace),"key":key})
        if expected:
            raise ValueError("incomplete released supplemental block")
    if blocks!={(c,i) for c in CANDIDATES for i in range(0,100,10)}:
        raise ValueError("missing released supplemental scores")
    metrics = [r for candidate in CANDIDATES for r in budget_summary(candidate,scores[candidate])]
    with (report_dir/"budget-summary.csv").open() as stream:
        declared = list(csv.DictReader(stream))
    if len(metrics)!=len(declared):
        raise ValueError("incomplete released supplemental table")
    for observed,stored in zip(metrics,declared):
        if stored.keys()!=observed.keys():
            raise ValueError("supplemental table fields differ")
        for field,value in observed.items():
            same = (stored[field]==value if isinstance(value,str) else stored[field]=="" if value is None
                    else np.isclose(float(stored[field]),value,rtol=0,atol=1e-10))
            if not same:
                raise ValueError(f"released supplemental metric differs: {field}")
    episodes = sum(len(rows) for rows in scores.values())
    if episodes!=receipt["episodes"] or episodes!=lock["episodes"]:
        raise ValueError("supplemental episode count differs from sealed design")
    return {"episodes":episodes,"budget_rows":len(metrics),"training_seeds":[0]}

@contextmanager
def verification_cache(parent, ref):
    if parent is None:
        with tempfile.TemporaryDirectory() as directory:
            yield Path(directory)
        return
    parent = Path(parent)/".pinned-downloads"
    parent.mkdir(parents=True,exist_ok=True)
    key = hashlib.sha256(json_bytes([ref["repo"],ref["type"],ref["revision"],ref["index_sha256"]])).hexdigest()
    cache = parent/key
    with (parent/(key+".lock")).open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        cache.mkdir(mode=0o700,exist_ok=True)
        yield cache
        # Keep interrupted transfers for the same immutable release only. Free a
        # successfully verified copy so a subsequent verification starts clean.
        shutil.rmtree(cache)


def verify(receipt, report, cache_parent=None, *, require_results=False):
    ref = json.loads(Path(receipt).read_text())
    if not SHA.fullmatch(ref["revision"]) or not re.fullmatch(r"[0-9a-f]{64}",ref["index_sha256"]):
        raise ValueError("requires full immutable Hub commit")
    safe_path(ref["prefix"])
    if not retry(lambda: HfApi().repo_info(ref["repo"],repo_type=ref["type"],revision=ref["revision"])).private:
        raise ValueError("release repository is public")
    with verification_cache(cache_parent,ref) as cache:
        def download(name):
            path = retry(lambda: hf_hub_download(ref["repo"],f"{ref['prefix']}/{name}",
                         repo_type=ref["type"],revision=ref["revision"],cache_dir=cache))
            return Path(path)

        index_path = download("index.json")
        if sha(index_path) != ref["index_sha256"]:
            raise ValueError("pinned inventory digest mismatch")
        index = json.loads(index_path.read_text())
        checked = Path(cache)/"files"
        # Allow for cached interrupted transfers and duplicate content. The
        # verified view is hard-linked, so it takes no second copy of the bytes.
        required = {}
        for row in index["files"]:
            name = safe_path(row["path"])
            if not (index_path.parent/name).is_file():
                required[row["sha256"]] = row["bytes"]
        if sum(required.values()) > shutil.disk_usage(cache).free:
            raise OSError("insufficient verification cache space for pinned release")

        def fetch(row):
            name = safe_path(row["path"])
            blob = download(name).resolve(strict=True)
            if not blob.is_relative_to(Path(cache).resolve()):
                raise ValueError("downloaded file points outside verification cache")
            target = checked/name
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                os.link(blob,target)
            elif not target.samefile(blob):
                raise ValueError("interrupted cache link differs from pinned Hub blob")
        with ThreadPoolExecutor(max_workers=3) as workers:
            for _ in workers.map(fetch,index["files"]):
                pass
        probes = check_downloads(index,checked)
        result = {**ref,"verified_files":len(index["files"]),"reloaded_models":probes,
                  "verified_bytes":sum(row["bytes"] for row in index["files"]),
                  "verification_job":os.environ.get("SLURM_JOB_ID"),
                  "code_revision":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()}
        if require_results:
            result["results_audit"] = verify_result_release(index,checked)
            result["supplement_audit"] = verify_supplement_release(index,checked)
        save(report,result)
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="cmd",required=True)
    s = commands.add_parser("spec",help="stage JSONL rows with path, optional source, producer job and commit")
    s.add_argument("--allowlist",required=True,type=Path)
    s.add_argument("--root",required=True,type=Path)
    s.add_argument("--manifest",type=Path,help="use first tune case for fixed reload probes")
    s.add_argument("--type",choices=("model","dataset"),required=True)
    s.add_argument("--milestone",required=True)
    s.add_argument("--project",default="fourrooms-safety")
    s.add_argument("--description",required=True)
    s.add_argument("--producer-job")
    s.add_argument("--producer-commit")
    s.add_argument("--spec",required=True,type=Path)
    s = commands.add_parser("upload")
    s.add_argument("--spec",required=True)
    s.add_argument("--receipt",required=True)
    s = commands.add_parser("verify")
    s.add_argument("--receipt",required=True)
    s.add_argument("--report",required=True)
    s.add_argument("--cache-parent")
    s.add_argument("--require-results",action="store_true",help="replay A1/A2 and compare trace-derived primary metrics with the published table")
    args = p.parse_args()
    if args.cmd == "spec":
        build_spec(args)
    elif args.cmd == "upload":
        print(json.dumps(upload(args.spec,args.receipt)))
    else:
        print(json.dumps(verify(args.receipt,args.report,args.cache_parent,require_results=args.require_results)))


if __name__ == "__main__":
    main()
