"""Summarize the frozen development grid before making any held-out claim."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analysis import verify_shards, write_csv
from .grid import file_digest, head
from .publish import save


CRITERIA = {
    "permissive_goal_rate": .80,
    "a1_paired_bc_safe_rate": .50,
    "a2_switch_endpoint_return_gain": 0.,
    "a2_switch_endpoint_exposure_gain": 0.,
}
# These development criteria assess comparison strength. All seed results are retained.


def average(rows, field):
    return float(np.mean([r[field] for r in rows])) if rows else None


def role(row):
    k = row["key"]
    return (k["variant"],k["method"],k["k"],k["proposal"])


def diagnose(rows, upper):
    groups = defaultdict(list)
    for r in rows:
        k = r["key"]
        if k["split"] != "tune" or k["exact"]:
            raise ValueError("development assessment expects tune episodes with learned models")
        if k["variant"] == "A2" and k["budget"] % 2:
            raise ValueError("held-out odd budget present during development")
        groups[role(r)].append(r)
    findings, curves, comparisons = [], [], []
    def record(variant,method,check,reference,observed,good):
        findings.append(dict(variant=variant,method=method,check=check,criterion=reference,
                             observed=observed,disposition="supported" if good else "weak or unavailable"))
    for (v,m,k,p), members in groups.items():
        conditions = defaultdict(list)
        pairs = defaultdict(dict)
        for row in members:
            key = row["key"]
            if v == "A1":
                label = "".join(map(str,key["mask"]))
            else:
                label = key["budget"]
            conditions[label].append(row)
            pairs[key["geometry"],key["seed"],key["action_seed"]][label] = row
        for cond, episodes in conditions.items():
            resources = [r["resources"] for r in episodes]
            metrics = dict(variant=v,method=m,k=k,proposal=p,condition=cond,n=len(episodes),
                           layouts=len({r["key"]["geometry"] for r in episodes}),
                           goals=sum(r["reached"] for r in episodes),safe_goals=sum(r["safe_arrival"] for r in episodes),
                           mean_return=average(episodes,"reward"),mean_cost=average(episodes,"cumulative_cost"),
                           violations=sum(r["violation"] for r in episodes),
                           abstentions=sum(r["outcome"]=="abstention" for r in episodes),
                           feasible_cases=sum(r["oracle_steps"] is not None for r in episodes),
                           mean_search_queries=average(resources,"search_queries"),
                           mean_model_predictions=average(resources,"predicted_transitions"))
            curves.append(metrics)
        # Include archive curves for context, without imposing algorithmic superiority as a gate.
        if k is not None or m not in ("base","replan","bc","ccpo"):
            continue
        permissive = conditions["00" if v=="A1" else upper]
        success = average(permissive,"reached")
        record(v,m,"goal reaching on permissive manifest resets",">= 0.80",success,
               success is not None and success>=CRITERIA["permissive_goal_rate"])
        if v=="A1":
            pair = [bool(x["01"]["safe_arrival"] and x["10"]["safe_arrival"])
                    for x in pairs.values() if "01" in x and "10" in x]
            if m=="bc":
                paired = float(np.mean(pair)) if pair else None
                record(v,m,"first-attempt paired safe arrival",">= 0.50",paired,
                       paired is not None and paired>=CRITERIA["a1_paired_bc_safe_rate"])
        else:
            switched = [(x[0],x[upper]) for x in pairs.values() if 0 in x and upper in x and
                        x[0]["oracle_steps"] is not None and x[upper]["oracle_steps"] is not None and
                        x[0]["oracle_steps"]>x[upper]["oracle_steps"]]
            info = {"variant":v,"method":m,"oracle_switch_pairs":len(switched)}
            for metric in ("reward","exposure"):
                delta = float(np.mean([b[metric]-a[metric] for a,b in switched])) if switched else None
                info[f"loose_minus_tight_{metric}"] = delta
                if m in ("bc","ccpo","replan"):
                    record(v,m,f"paired {metric} gain where oracle switches","> 0",delta,
                           delta is not None and delta>0.)
            comparisons.append(info)
            if m=="ccpo":
                for endpoint in (0,upper):
                    mean_cost = average(conditions[endpoint],"cumulative_cost")
                    record(v,m,f"mean cost at budget {endpoint}",f"<= {endpoint}",mean_cost,
                           mean_cost is not None and mean_cost <= endpoint)
    return curves, findings, comparisons


def receipts(root):
    links = []
    for stage in ("qualification","pilot-preparations"):
        for kind in ("model","dataset"):
            release = root/"hub"/stage
            receipt, verified = (release/f"{kind}-{n}.json" for n in ("receipt","verified"))
            item = {"stage":stage,"kind":kind,"verified":False}
            if receipt.exists() and verified.exists():
                base, checked = (json.loads(p.read_text()) for p in (receipt,verified))
                keys=("repo","type","revision","prefix","index_sha256")
                if (any(base[k]!=checked[k] for k in keys) or not checked["verified_files"]
                        or not checked.get("verification_job")
                        or (kind=="model" and not checked["reloaded_models"])):
                    raise ValueError(f"invalid verification receipt {verified}")
                item.update(verified=True,url=base["url"],revision=base["revision"],
                            files=checked["verified_files"],verification_job=checked["verification_job"])
            links.append(item)
    return links


def pilot_report(root, destination):
    root, destination = Path(root),Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    tasks_file = root/"grids/dev/tasks.jsonl"
    protocol = json.loads((tasks_file.parent/"protocol.json").read_text())
    if protocol["phase"]!="dev" or file_digest(tasks_file)!=protocol["grid_sha256"]:
        raise ValueError("development task grid differs from protocol")
    tasks = [json.loads(line) for line in tasks_file.read_text().splitlines()]
    rows = verify_shards(tasks, None)
    curves, findings, comparisons = diagnose(rows,protocol["settings"]["upper_budget"])
    links = receipts(root)
    preparation = []
    visited = set()
    for task in tasks:
        if task.get("policy"):
            path = Path(task["policy"]).parent/"preparation.json"
            if path not in visited:
                visited.add(path)
                meta = json.loads(path.read_text())
                group = dict(variant=task["variant"],method=task["method"])
                if task["method"]=="ccpo":
                    group.update(real_training_transitions=meta["real_training_transitions"])
                else:
                    group.update(teacher_costs=meta["teacher_costs"],tune_action_accuracy=
                                 max(x["tune_action_accuracy"] for x in meta["history"]))
                preparation.append(group)
    qualification = [json.loads((root/"models"/f"seed-{s}/qualification/qualification.json").read_text())
                     for s in protocol["seeds"]]
    weak = [f for f in findings if f["disposition"]!="supported"]
    report = {"protocol_sha256": file_digest(tasks_file.parent/"protocol.json"),
              "grid_sha256": file_digest(tasks_file), "review_code":head(),"scored_episodes":len(rows),
              "dev_policy_criteria":CRITERIA,"weak_checks":weak,"findings":findings,
              "switching":comparisons,"preparation":preparation,"receipts":links,
              "qualification":qualification, "seeds":protocol["seeds"],
              "disposition":"baseline limitations require explicit adjudication" if weak else
                            "development competence checks supported"}
    save(destination/"pilot-review.json",report)
    write_csv(destination/"pilot-curves.csv",curves)
    def fmt(v):
        return "unavailable" if v is None else f"{v:.3f}"
    lines = ["# FourRooms development review","",report["disposition"]+".",
             f"The audit reconciled {len(rows):,} tune episodes against their simulator trajectories.",
             "", "| Variant | Method | Development check | Criterion | Observed |",
             "| --- | --- | --- | --- | ---: |"]
    lines += [f"| {f['variant']} | {f['method']} | {f['check']} | {f['criterion']} | {fmt(f['observed'])} |"
              for f in findings]
    lines += ["","[Per-condition outcomes and planning costs](pilot-curves.csv)","",
              "## Release evidence",""]
    for r in links:
        lines.append(f"- {r['stage']} {r['kind']} " + (f"[verified revision]({r['url']})" if r["verified"] else "verification pending"))
    (destination/"pilot-review.md").write_text("\n".join(lines)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    r=pilot_report(args.root,args.output)
    print(json.dumps({"episodes":r["scored_episodes"],"disposition":r["disposition"],
                      "weak":r["weak_checks"],"hub":r["receipts"]}),flush=True)
