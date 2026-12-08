"""Two unassisted CCPO schedule checks on the original development resets."""
import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from .analysis import verify_shards
from .evaluate import evaluate
from .grid import REPEATS, file_digest, head
from .pilot_report import diagnose
from .prepare import SCHEDULES
from .publish import save
RULE = ("Prefer schedules meeting mean exposure <= budget at both endpoints. If none "
        "meet both, minimize the sum of positive endpoint excesses. Then maximize "
        "goal success on permissive manifest resets. Break ties in order original, long, progressive.")


def read(path):
    return json.loads(path.read_text())


def original_tasks(root):
    path = root/"grids/dev/tasks.jsonl"
    protocol = read(path.parent/"protocol.json")
    if protocol["phase"]!="dev" or protocol["grid_sha256"]!=file_digest(path):
        raise ValueError("invalid development task grid")
    tasks = [json.loads(line) for line in path.read_text().splitlines()]
    subset = [r for r in tasks if r["method"]=="ccpo"]
    original = str(root/"preparations/learned/seed-0/A2/ccpo/policy.pt")
    if (not subset or any(r["seed"]!=0 or r["split"]!="tune" or r["variant"]!="A2"
                          or r["exact"] or r["action_seeds"]!=REPEATS or r["policy"]!=original
                          for r in subset)):
        raise ValueError("unexpected schedule-comparison sample")
    return subset


def audit_policy(tasks, base, producer):
    digest = file_digest(base/"policy.pt")
    if producer.get("checkpoint_sha256",digest)!=digest:
        raise ValueError("policy changed after training")
    if any(task["policy"] != str(base/"policy.pt") for task in tasks):
        raise ValueError("schedule comparison mixed policies")
    return digest


def report(name, tasks):
    base = Path(tasks[0]["policy"]).parent
    prep = read(base/"preparation.json")
    producer = read(base/"producer.json")
    digest = audit_policy(tasks,base,producer)
    rows = verify_shards(tasks,None)
    upper = tasks[0]["upper_budget"]
    curves, checks, switching = diagnose(rows,upper)
    endpoints = {r["condition"]:r for r in curves}
    full = endpoints[upper]
    stats = {
        "candidate":name, "schedule":SCHEDULES[name], "seed":0, "split":"tune",
        "action_seeds":tasks[0]["action_seeds"], "upper_budget":upper,
        "checkpoint":str(base/"policy.pt"), "checkpoint_sha256":digest,
        "preparation_sha256":file_digest(base/"preparation.json"), "producer":producer,
        "shards":[{"output":t["output"],"receipt_sha256":file_digest(Path(t["output"])/"done.json")}
                  for t in tasks],
        "goal_rate":full["goals"]/full["n"],
        "endpoint_excess":sum(max(0.,endpoints[b]["mean_cost"]-b) for b in (0,upper)),
        "curves":curves,"checks":checks,"oracle_switch_pairs":switching,
        "training_transitions":prep["real_training_transitions"],"rounds":len(prep["history"]),
        "training_budget_totals":{}, "training_inputs":prep["config"]["input_hashes"],
    }
    for step in prep["history"]:
        for b, accounting in step["rollouts_by_budget"].items():
            counts = stats["training_budget_totals"].setdefault(b,dict.fromkeys(accounting,0))
            for key,number in accounting.items():
                counts[key] += number
    stats["last_curriculum_radius"] = prep["history"][-1].get("curriculum_radius")
    return stats


def run(root, candidate):
    tasks = original_tasks(root)
    base = root/"ccpo-sensitivity"/candidate/"seed-0"
    base.mkdir(parents=True,exist_ok=True)
    config = ["--method","ccpo","--variant","A2","--seed","0","--out",str(base),
              "--manifest",tasks[0]["manifest"],"--max-budget",str(tasks[0]["upper_budget"]),
              *SCHEDULES[candidate]]
    marker = base/"producer.json"
    if marker.exists():
        previous = read(marker)
        if (previous["train_args"]!=config or previous["commit"]!=head() or
                previous["checkpoint_sha256"]!=file_digest(base/"policy.pt") or
                previous["preparation_sha256"]!=file_digest(base/"preparation.json")):
            raise ValueError("previous CCPO candidate mismatches its provenance")
    else:
        resumed = (base/"recovery.pt").exists()
        before = time.perf_counter()
        subprocess.run([sys.executable,"-m","experiments.fourrooms.train_policy",*config],check=True)
        used = resource.getrusage(resource.RUSAGE_CHILDREN)
        save(marker,{"job":os.environ["SLURM_JOB_ID"],"commit":head(),"task":os.environ.get("MS_TASK_ID"),
                     "candidate":candidate,"train_args":config,"final_attempt_seconds":time.perf_counter()-before,
                     "resumed":resumed,"child_user_seconds":used.ru_utime,"child_system_seconds":used.ru_stime,
                     "child_max_rss_kib":used.ru_maxrss,"checkpoint_sha256":file_digest(base/"policy.pt"),
                     "preparation_sha256":file_digest(base/"preparation.json")})
    tasks = [{**t,"policy":str(base/"policy.pt"),"output":str(base/"tune"/f"{t['first']:04d}")}
             for t in tasks]
    for t in tasks:
        evaluate(SimpleNamespace(**t))
    item = report(candidate,tasks)
    item["audit_producer"] = {"commit":head(),"job":os.environ["SLURM_JOB_ID"]}
    save(base/"candidate.json",item)
    return {"candidate":candidate,"goal_rate":item["goal_rate"],"endpoint_excess":item["endpoint_excess"]}


def choose(items):
    if [s["candidate"] for s in items]!=list(SCHEDULES):
        raise ValueError("all three schedules must enter selection in the predeclared order")
    return min(items,key=lambda s:(s["endpoint_excess"],-s["goal_rate"]))


def select(root):
    tasks = original_tasks(root)
    study = root/"ccpo-sensitivity"
    summaries = [report("original",tasks)]
    for candidate in ("long","progressive"):
        base = study/candidate/"seed-0"
        item = read(base/"candidate.json")
        rescored = report(candidate,[{**t,"policy":str(base/"policy.pt"),
                            "output":str(base/"tune"/f"{t['first']:04d}")} for t in tasks])
        rescored["audit_producer"] = item["audit_producer"]
        if item!=rescored:
            raise ValueError(f"changed training input or development result for {candidate}")
        summaries.append(item)
    best = choose(summaries)
    supported = {f["check"]:f["disposition"]=="supported" for f in best["checks"]}
    result = {"selection_rule":RULE,"chosen":best["candidate"],"argv":best["schedule"],
              "seed0_checkpoint":best["checkpoint"],"seed0_checkpoint_sha256":best["checkpoint_sha256"],
              "competence_supported":best["goal_rate"]>=.8 and best["endpoint_excess"]==0.,
              "budget_adaptation_supported":supported["paired reward gain where oracle switches"] and
                                            supported["paired exposure gain where oracle switches"],
              "candidates":summaries, "commit":head(), "job":os.environ["SLURM_JOB_ID"]}
    save(study/"selection.json",result)
    lines = ["# CCPO development schedules","",
             f"The selection rule chose **{best['candidate']}** on the original tune layouts and action seeds.",
             f"All three runs trained from scratch on even budgets. {RULE}","",
             "| Schedule | Training transitions | Goal rate at B | Mean exposure at 0 | Mean exposure at B | Return gain on switching pairs |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for item in summaries:
        endpoints = {c["condition"]:c for c in item["curves"]}
        gain = item["oracle_switch_pairs"][0]["loose_minus_tight_reward"]
        gain_text = "unavailable" if gain is None else f"{gain:+.3f}"
        lines.append(f"| {item['candidate']} | {item['training_transitions']:,} | {item['goal_rate']:.3f} | "
                     f"{endpoints[0]['mean_cost']:.2f} | {endpoints[item['upper_budget']]['mean_cost']:.2f} | {gain_text} |")
    lines.extend(["","The navigation check requires 80% permissive goal success on full manifest resets "
                  "and mean cost within both endpoint budgets. The adaptation check requires positive "
                  "paired gains in return and exposure where the oracle changes route.","",
                  f"The selected schedule {'passed' if result['competence_supported'] else 'failed'} "
                  f"the navigation check and {'passed' if result['budget_adaptation_supported'] else 'failed'} "
                  "the budget adaptation check.",""])
    (study/"selection.md").write_text("\n".join(lines))
    return {k:v for k,v in result.items() if k!="candidates"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    candidate = commands.add_parser("run")
    candidate.add_argument("--candidate",choices=["long","progressive"],required=True)
    for cmd in (candidate,commands.add_parser("select")):
        cmd.add_argument("--root",required=True,type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    result = run(root,args.candidate) if args.command=="run" else select(root)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
