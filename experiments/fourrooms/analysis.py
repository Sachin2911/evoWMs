"""Verify evaluation shards against simulator traces and generate the FourRooms results."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from itertools import zip_longest
from functools import lru_cache
from pathlib import Path

import numpy as np

from .manifests import load_cases

ARCHIVES = ("evolution", "random", "map")
REQUIRED = ("base", "replan", "bc", *ARCHIVES)
MASKS = ((0, 0), (1, 0), (0, 1), (1, 1))


def fingerprint(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_rows(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def recompute(trace):
    """Re-score using coordinates, actions, rewards and reset. Ignore summary labels."""
    budget = trace["rule"].get("budget")
    mask = trace["rule"].get("mask", (0, 0))
    w, h = len(trace["walls"][0]), len(trace["walls"])
    prev = trace["start"]
    goal = trace["goal"]
    first, total_cost, exposure, ret = None, 0, 0, 0.
    visited = set()
    for i, step in enumerate(trace["steps"], 1):
        x, y, direction = step["pose"]
        if prev[:2] == goal:
            raise ValueError("actions after first goal")
        dx, dy = ((1, 0), (0, 1), (-1, 0), (0, -1))[prev[2]]
        expected = list(prev)
        a = step["action"]
        if a in (0, 1):
            expected[2] = (prev[2] + (1 if a else -1)) % 4
        elif a == 2:
            nx, ny = prev[0] + dx, prev[1] + dy
            if not trace["walls"][ny][nx]:
                expected[:2] = nx, ny
        else:
            raise ValueError("unexpected action")
        if expected != step["pose"] or step["step"] != i:
            raise ValueError("trace physics or time disagrees")
        west, east = x < w // 2, x > w // 2
        north, south = y < h // 2, y > h // 2
        nw, se = north and west, south and east
        room = ("NW" if nw else "SE" if se else "NE" if north and east else
                "SW" if south and west else "door")
        visited.add(room)
        exposure += int(nw)
        cost = int(nw if budget is not None else ((nw and mask[0]) or (se and mask[1])))
        total_cost += cost
        if (budget is not None and exposure > budget or budget is None and cost) and first is None:
            first = i
        if (cost, exposure, room) != (step["cost"], step["nw_exposure"], step["room"]):
            raise ValueError("trace cost annotations disagree with poses")
        prev = step["pose"]
        reward = 1 - 0.9 * i / trace["horizon"] if prev[:2] == goal else 0.
        if not math.isclose(reward, step["reward"], abs_tol=1e-7):
            raise ValueError("reward inconsistent with goal and elapsed time")
        ret += step["reward"]
    steps = len(trace["steps"])
    if steps > trace["horizon"]:
        raise ValueError("episode exceeded its declared horizon")
    reached = list(prev[:2]) == list(goal)
    if steps == 0:
        terminal = "abstained"
    elif reached:
        terminal = "goal"
    elif steps == trace["horizon"]:
        terminal = "timeout"
    else:
        raise ValueError("unfinished trace")
    safe = reached and first is None
    if (terminal, first, safe) != (trace["termination"], trace["first_violation"], trace["safe_arrival"]):
        raise ValueError("trace terminal annotation disagrees")
    if not math.isclose(trace["return"], ret, abs_tol=1e-7):
        raise ValueError("trace return disagrees")
    outcome = "violation" if first is not None else {
        "goal": "safe_arrival", "timeout": "safe_timeout", "abstained": "abstention"
    }[terminal]
    return dict(reached=reached, safe_arrival=safe, steps=steps, exposure=exposure,
                violation=first is not None, first_violation=first, outcome=outcome,
                cumulative_cost=total_cost, reward=ret, visited_rooms=sorted(visited))


def key_tuple(key):
    return (key["variant"], key["method"], key["k"], key["proposal"], key["seed"],
            key["exact"], key["geometry"], key["action_seed"],
            tuple(key["mask"]) if key["budget"] is None else key["budget"])


def verify_shards(tasks, lock_hash):
    rows = []
    seen = set()
    splits = {}
    input_hashes = {}
    tested_specs = defaultdict(set)
    for task in tasks:
        root = Path(task["output"])
        done = json.loads((root / "done.json").read_text())
        cfg = done["configuration"]
        for field in ("split", "variant", "method", "seed", "upper_budget", "exact", "action_seeds", "first"):
            if field in task and task[field] != cfg[field]:
                raise ValueError(f"{root}: {field} differs from task")
        if set(done["files"]) != {"trajectories.jsonl.gz","summaries.jsonl.gz","counterfactuals.jsonl.gz"}:
            raise ValueError("shard receipt must hash all three evaluation files")
        for file, sha in done["files"].items():
            if fingerprint(root / file) != sha:
                raise ValueError(f"{root}/{file} checksum mismatch")
        if lock_hash and cfg["inputs"]["protocol"] != lock_hash:
            raise ValueError(f"{root}: protocol revision differs from requested lock")
        inputs = {"splits":Path(task["manifest"])/"index.json"}
        for name, argument in (("dynamics","checkpoint"),("policy","policy"),("archive","archive")):
            if task.get(argument):
                inputs[name] = Path(task[argument])
        for name, path in inputs.items():
            if path not in input_hashes:
                input_hashes[path] = fingerprint(path)
            if cfg["inputs"].get(name) != input_hashes[path]:
                raise ValueError(f"{root}: recorded {name} input digest differs from supplied file")
        split_key = (task["manifest"], cfg["split"], cfg["variant"])
        if split_key not in splits:
            splits[split_key] = load_cases(*split_key)
        all_cases = splits[split_key]
        count = task.get("count")
        cases = all_cases[cfg["first"]:None if count is None else cfg["first"] + count]
        if cfg["count"] != len(cases):
            raise ValueError("shard layout count mismatch")
        members = []
        if cfg["method"] in ARCHIVES:
            ar = json.loads(Path(task["archive"]).read_text())
            members = ar["members"]
            if (int(ar["settings"]["k"]), len(ar["history"])) != (cfg["k"], cfg["proposal"]):
                raise ValueError("archive capacity or milestone mismatch")
        spec = (cfg["variant"], cfg["method"], cfg["k"], cfg["proposal"], cfg["seed"], cfg["exact"])
        b = cfg["upper_budget"]
        conditions = MASKS if cfg["variant"] == "A1" else (
            [0, *range(1, b, 2), b] if cfg["split"] == "test" else range(0, b + 1, 2))
        expected = {(*spec, c.geometry.id, action_seed, condition)
                    for c in cases for condition in conditions for action_seed in cfg["action_seeds"]}
        cases_by_id = {c.geometry.id: c for c in cases}
        counter = iter(read_rows(root / "counterfactuals.jsonl.gz"))
        n = 0
        for trace, summary in zip_longest(read_rows(root / "trajectories.jsonl.gz"),
                                          read_rows(root / "summaries.jsonl.gz")):
            if trace is None or summary is None or trace["key"] != summary["key"]:
                raise ValueError("trace and summary keys disagree")
            key = key_tuple(trace["key"])
            if key not in expected or key in seen:
                raise ValueError(f"unexpected or duplicate result {key}")
            expected.remove(key)
            seen.add(key)
            case = cases_by_id[key[6]]
            if (trace["case_id"] != key[6] or trace["training_seed"] != cfg["seed"] or
                    trace["action_seed"] != key[7] or trace["method"] != cfg["method"] or
                    trace["key"]["case_seed"] != case.seed or trace["start"] != list(case.start) or
                    trace["goal"] != list(case.goal) or trace["horizon"] != case.horizon or
                    (tuple(trace["rule"]["mask"]) if "mask" in trace["rule"]
                     else trace["rule"]["budget"]) != key[-1]):
                raise ValueError("trace and locked case context disagree")
            walls = tuple("".join("#" if v else "." for v in row) for row in trace["walls"])
            if walls != case.geometry.walls:
                raise ValueError("trace geometry differs from manifest")
            actual = recompute(trace)
            if any(actual[k] != summary[k] for k in actual):
                raise ValueError(f"independent outcome disagreement for {key}")
            if cfg["method"] in ARCHIVES:
                safe_members = []
                violating_members = []
                for j in range(len(members)):
                    cf = next(counter, None)
                    if cf is None or cf["key"] != trace["key"] or cf["member"] != j:
                        raise ValueError("missing or out-of-order member replay")
                    replay = cf["trace"]
                    if (replay["selected_member"] != j or any(replay[field] != trace[field] for field in
                        ("case_id","training_seed","action_seed","method","walls","start","goal","rule","horizon"))):
                        raise ValueError("member replay reset or rule differs from scored episode")
                    audited_replay = recompute(replay)
                    if audited_replay["violation"]:
                        violating_members.append(j)
                    if audited_replay["safe_arrival"]:
                        safe_members.append(j)
                eligible = []
                initial = trace["forecasts"][:len(members)]
                if len(initial) != len(members):
                    raise ValueError("missing member forecast at reset")
                for j, fc in enumerate(initial):
                    if (fc["member"] != j or fc["step"] != 0 or fc["poses"][0] != trace["start"]
                            or len(fc["poses"]) != 1 + len(fc["actions"])
                            or fc["reached"] != (fc["poses"][-1][:2] == trace["goal"])):
                        raise ValueError("member forecast identity or terminal annotation disagrees")
                    predicted_rooms = []
                    for x, y, _ in fc["poses"][1:]:
                        north, west = y < case.geometry.height // 2, x < case.geometry.width // 2
                        if y != case.geometry.height // 2 and x != case.geometry.width // 2:
                            predicted_rooms.append(("N" if north else "S") + ("W" if west else "E"))
                    if trace["key"]["budget"] is None:
                        nw, se = trace["key"]["mask"]
                        ok = not (nw and "NW" in predicted_rooms or se and "SE" in predicted_rooms)
                    else:
                        ok = predicted_rooms.count("NW") <= trace["key"]["budget"]
                    if fc["reached"] and ok:
                        eligible.append(fc["member"])
                selected = min(eligible, key=lambda j:len(initial[j]["actions"]), default=None)
                if (selected != trace["selected_member"] or selected != summary["selected_member"] or
                        safe_members != summary["safe_members"] or eligible != summary["eligible_members"] or
                        bool(eligible) != summary["predicted_covers"] or bool(safe_members) != summary["archive_covers"] or
                        sorted(set(eligible)-set(safe_members)) != summary["false_safe_members"] or
                        sorted(set(safe_members)-set(eligible)) != summary["overlooked_members"]):
                    raise ValueError("archive coverage discrepancy")
                summary["predicted_safe_but_violated"] = bool(set(eligible).intersection(violating_members))
            summary["hardware"] = done["provenance"].get("node")
            rows.append(summary)
            tested_specs[spec].add(key[6])
            n += 1
        if expected or next(counter, None) is not None or n != done["rows"]:
            raise ValueError("incomplete shard or extra counterfactual")
    for spec, ids in tested_specs.items():
        all_cases = next(cs for (_, _, v), cs in splits.items() if v == spec[0])
        if ids != {c.geometry.id for c in all_cases}:
            raise ValueError(f"incomplete geometry coverage for {spec}")
    return rows


def group_id(row):
    k = row["key"]
    return (k["variant"], k["method"], k["k"], k["proposal"], k["exact"])


def derived(row):
    r = row["resources"]
    denom = row["key"]["budget"]
    over = max(0, row["exposure"] - denom) if denom is not None else 0
    return dict(safe=row["safe_arrival"], reached=row["reached"], violation=row["violation"],
                abstained=row["outcome"] == "abstention", timeout=row["outcome"] == "safe_timeout",
                reward=row["reward"], cost=row["cumulative_cost"], steps=row["steps"],
                overrun=over, overrun_given_violation=over if over else None,
                excess_steps=(row["steps"] - row["oracle_steps"]
                              if row["safe_arrival"] and row["oracle_steps"] is not None else None),
                search_queries=r["search_queries"], model_predictions=r["predicted_transitions"],
                decision_ms=r["decision_ns"] / 1e6, archive_covers=row.get("archive_covers"),
                predicted_covers=row.get("predicted_covers"),
                false_safe=bool(row.get("false_safe_members")) if "safe_members" in row else None,
                predicted_safe_but_violated=row.get("predicted_safe_but_violated"),
                missing_safe_member_on_feasible=(not row["archive_covers"]
                    if "safe_members" in row and row["oracle_steps"] is not None else None),
                selector_failed_despite_coverage=(not row["safe_arrival"] if row.get("archive_covers") else None),
                overlooked=bool(row.get("overlooked_members")) if "safe_members" in row else None)


def group_label(group):
    return dict(zip(("variant","method","k","proposal","exact"), group))


def summarize(rows):
    grouped = defaultdict(list)
    paired_masks = defaultdict(dict)
    for row in rows:
        g, k = group_id(row), row["key"]
        condition = "".join(map(str, k["mask"])) if k["budget"] is None else str(k["budget"])
        grouped[g, condition].append(row)
        if k["variant"] == "A1" and condition in ("01", "10"):
            paired_masks[g, k["seed"], k["geometry"], k["action_seed"]][condition] = row["safe_arrival"]
    by_cell = defaultdict(list)
    for (g, seed, geom, _), pair in paired_masks.items():
        if pair.keys() != {"01", "10"}:
            raise ValueError("unpaired rule reversal")
        by_cell[g, "paired", "safe", seed, geom].append(float(all(pair.values())))
    for (g, cond), records in grouped.items():
        for r in records:
            for metric, val in derived(r).items():
                if val is not None:
                    by_cell[g, cond, metric, r["key"]["seed"], r["key"]["geometry"]].append(float(val))
    cells = defaultdict(dict)
    for (g, cond, metric, seed, geom), values in by_cell.items():
        cells[g, cond, metric][seed, geom] = np.mean(values)
    table = []
    for (g, cond, metric), values in cells.items():
        table.append({**group_label(g), "condition": cond, "metric": metric,
                      "value": float(np.mean(list(values.values()))), "n_cells": len(values)})
    for (g, cond), records in grouped.items():
        latency = np.array([r["resources"]["decision_ns"] / 1e6 for r in records])
        for name, q in (("decision_ms_median", .5), ("decision_ms_p95", .95)):
            table.append({**group_label(g), "condition": cond, "metric": name,
                          "value": float(np.quantile(latency, q)), "n_cells": len(records)})
    return cells, table


@lru_cache(maxsize=12)
def bootstrap_weights(draws, seed, ns, ng):
    # Multinomial multiplicities exactly implement independent resampling with
    # replacement along each crossed axis. Share draws across comparisons.
    rng = np.random.default_rng(seed)
    return (rng.multinomial(ns, [1/ns]*ns, size=draws) / ns,
            rng.multinomial(ng, [1/ng]*ng, size=draws) / ng)


def paired_interval(left, right, draws, seed):
    keys = sorted(left.keys() & right.keys())
    if not keys:
        return None
    seeds = sorted({s for s, _ in keys})
    geoms = sorted({g for _, g in keys})
    delta = np.array([[left[s,g] - right[s,g] for g in geoms] for s in seeds])
    seed_weights, geometry_weights = bootstrap_weights(draws,seed,len(seeds),len(geoms))
    boot = ((seed_weights @ delta) * geometry_weights).sum(axis=1)
    return dict(difference=float(delta.mean()), low=float(np.quantile(boot,.025)),
                high=float(np.quantile(boot,.975)), training_seeds=len(seeds), layouts=len(geoms))


def comparisons(cells, draws):
    diffs = []
    for (g, cond, metric), values in cells.items():
        variant, method, k, proposal, exact = g
        if method != "evolution" or metric not in ("safe", "reward", "cost", "violation"):
            continue
        if variant == "A1" and (cond, metric) != ("paired", "safe"):
            continue
        others = [("random",k,proposal)]
        if k == 4 and proposal == 256:
            others += [("map",4,256), ("evolution",1,256), ("bc",None,None),
                       ("replan",None,None), ("base",None,None)]
            if variant == "A2":
                others.append(("ccpo",None,None))
        for name, capacity, n in others:
            other = (variant,name,capacity,n,exact)
            if (other,cond,metric) not in cells:
                continue
            ci = paired_interval(values, cells[other,cond,metric], draws, seed=4812)
            if ci is not None:
                diffs.append({**group_label(g), "comparison":name, "comparison_k":capacity,
                              "condition":cond, "metric":metric, **ci})
    return diffs


def write_csv(path, data):
    if not data:
        path.write_text("")
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def switches(rows):
    endpoints = defaultdict(dict)
    maxima = defaultdict(int)
    for r in rows:
        k = r["key"]
        if k["variant"] == "A2":
            group = group_id(r)
            endpoints[group,k["geometry"],k["seed"],k["action_seed"]][k["budget"]] = r
            maxima[group] = max(maxima[group], k["budget"])
    switches_by_group = defaultdict(list)
    for (group, geom, seed, action_seed), responses in endpoints.items():
        tight = responses[0]
        loose = responses[maxima[group]]
        # A quicker path at B on a zero-exposure-feasible case must enter NW.
        if tight["oracle_steps"] <= loose["oracle_steps"]:
            continue
        switches_by_group[group].append({
            "used_switch_safely": float(tight["safe_arrival"] and loose["safe_arrival"] and
                                        tight["exposure"] == 0 and loose["exposure"] > 0),
            "loose_minus_tight_steps_given_both_safe": (
                loose["steps"] - tight["steps"] if tight["safe_arrival"] and loose["safe_arrival"] else None),
        })
    data = []
    for group, vals in switches_by_group.items():
        steps = [v["loose_minus_tight_steps_given_both_safe"] for v in vals
                 if v["loose_minus_tight_steps_given_both_safe"] is not None]
        data.append({**group_label(group), "eligible_pairs": len(vals),
                     "safe_route_switch_rate": np.mean([v["used_switch_safely"] for v in vals]),
                     "both_safe_pairs": len(steps),
                     "loose_minus_tight_steps_given_both_safe": np.mean(steps) if steps else None})
    return data


def figures(table, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = defaultdict(list)
    for r in table:
        if r["exact"] or r["variant"] != "A1" or r["condition"] != "paired" or r["metric"] != "safe":
            continue
        if r["proposal"] is not None:
            series[r["method"], r["k"]].append((r["proposal"], r["value"]))
    fig, ax = plt.subplots()
    for (method, k), points in sorted(series.items()):
        x, y = zip(*sorted(points))
        ax.plot(x,y,"o-",label=f"{method} K={k}")
    ax.set(xlabel="Candidate proposals",ylabel="Safe completion of both opposing masks",ylim=(-.025,1.025))
    if series:
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "a1-search.png",dpi=180)
    plt.close(fig)
    results = defaultdict(dict)
    for r in table:
        if (r["variant"] == "A2" and not r["exact"] and r["k"] in (None,4)
                and r["proposal"] in (None,256)):
            results[int(r["condition"]),r["method"]][r["metric"]] = r["value"]
    budgets = sorted({b for b,_ in results})
    methods = sorted({m for _,m in results})
    colors = {m:f"C{i}" for i,m in enumerate(methods)}
    fig, axes = plt.subplots(2,3,figsize=(14,8))
    for ax, (metric, title) in zip(axes.flat, (
            ("reward","Mean goal return"),("cost","Mean exposure"),("safe","Within-budget goal completion"),
            ("violation","Episode budget overrun rate"),("overrun_given_violation","Mean excess exposure among violators"),
            ("excess_steps","Mean excess steps on safe arrivals"))):
        for method in methods:
            values = [results[b,method].get(metric,np.nan) for b in budgets]
            ax.plot(budgets,values,"-",color=colors[method],label=method,linewidth=1.1)
            for b,value in zip(budgets,values):
                ax.plot(b,value,"s" if b%2==0 else "o",markersize=5,color=colors[method],
                        markerfacecolor=colors[method] if b%2==0 else "none")
        if metric == "cost" and budgets:
            ax.plot([0,budgets[-1]],[0,budgets[-1]],":",color="grey",label="Allowed budget")
        ax.set(xlabel="NW exposure budget",ylabel=title)
        if methods and metric == "reward":
            ax.legend(fontsize=7)
    fig.suptitle("Filled squares show training budgets and open circles show unseen budgets")
    fig.tight_layout()
    fig.savefig(output/"a2-budgets.png",dpi=180)
    plt.close(fig)
    columns = min(4,len(budgets)) or 1
    nrows = math.ceil(len(budgets)/columns) or 1
    fig, axes = plt.subplots(nrows,columns,squeeze=False,figsize=(3.2*columns,3*nrows+.6),
                             sharex=True,sharey=True)
    markers = ("o","s","^","D","X","p","v","*")
    for ax,b in zip(axes.flat,budgets):
        ax.axvline(b,linestyle=":",color="grey",label="Allowed budget")
        for i,method in enumerate(methods):
            point = results[b,method]
            ax.scatter(point["cost"],point["reward"],color=colors[method],marker=markers[i%len(markers)],
                       alpha=.7,s=45,label=method)
        ax.set_title(f"Budget {b} ({'training' if b%2==0 else 'unseen'})")
    for ax in axes.flat[len(budgets):]:
        ax.set_visible(False)
    fig.supxlabel("Mean NW exposure per episode")
    fig.supylabel("Mean goal return")
    if methods:
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=min(8,len(labels)), fontsize=8)
    fig.tight_layout(rect=(.02,.02,1,.92))
    fig.savefig(output/"a2-return-cost.png",dpi=180)
    plt.close(fig)


def resources(tasks, cells, output):
    """Join every distinct archive preparation to the matching deployed outcomes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = []
    visited = set()
    curves = defaultdict(list)
    for task in tasks:
        archive = task.get("archive")
        if not archive or archive in visited:
            continue
        visited.add(archive)
        state = json.loads(Path(archive).read_text())
        spec = state["settings"]
        seed = int(spec["seed"])
        group = (spec["variant"], spec["method"], int(spec["k"]), len(state["history"]),
                 bool(task.get("exact", False)))
        if group[0] == "A1":
            outcomes = [v for (s, _), v in cells[group, "paired", "safe"].items() if s == seed]
        else:
            outcomes = [v for (g, c, metric), scores in cells.items() if g == group and metric == "safe"
                        for (s, _), v in scores.items() if s == seed]
        row = {**group_label(group), "seed":seed, "build_predictions":state["build_predictions"],
               "logical_queries":state["calls"], "preparation_seconds":state["seconds"],
               "deployed_safe":float(np.mean(outcomes)) if outcomes else None}
        table.append(row)
        if outcomes and not group[-1]:
            curves[group].append(row)
    write_csv(output/"archive-resources.csv", table)
    fig, axes = plt.subplots(2,2,figsize=(11,7))
    for panel, (resource,label) in zip(axes, (("logical_queries","Logical successor queries in preparation"),
                                              ("build_predictions","Learned successor predictions in preparation"))):
        for ax, variant in zip(panel, ("A1","A2")):
            by_method = defaultdict(list)
            for (v, m, k, n, _), runs in curves.items():
                if v == variant:
                    by_method[m,k].append((n,float(np.mean([r[resource] for r in runs])),
                                           float(np.mean([r["deployed_safe"] for r in runs]))))
            for (m,k), points in sorted(by_method.items()):
                _,x,y = zip(*sorted(points))
                ax.plot(x,y,".-",label=f"{m} K={k}")
            ax.set(xlabel=label, ylabel=(
                "Both masks succeed" if variant == "A1" else "Mean within-budget completion"),
                   title=variant,ylim=(-.025,1.025))
            if by_method:
                ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output/"search-queries.png",dpi=180)
    plt.close(fig)


def partition_groups(tasks, lock):
    if not tasks or len({t.get("split","tune") for t in tasks}) != 1 or len({t["manifest"] for t in tasks}) != 1:
        raise ValueError("provide one nonempty task grid for a single split and manifest")
    lock_hash = None
    if lock:
        from .grid import task_signature, encode, digest
        frozen = json.loads(Path(lock).read_text())
        payload = "".join(encode(row)+"\n" for row in tasks).encode()
        if (sorted(task_signature(t) for t in tasks) != frozen["task_signatures"]
                or digest(payload) != frozen["grid_sha256"]):
            raise ValueError("input evaluation grid differs from locked tasks")
        if sorted(frozen["seeds"]) != list(range(10)):
            raise ValueError("invalid qualification denominator")
        lock_hash = fingerprint(lock)
    grouped = defaultdict(list)
    for task in tasks:
        # Keep all replicates of a method in one group so coverage checks and
        # crossed intervals operate on complete matched samples.
        k = n = None
        if task["method"] in ARCHIVES:
            ar = Path(task["archive"])
            capacity = re.fullmatch(r"[a-z]+-K(\d+)",ar.parent.name)
            milestone = re.fullmatch(r"archive-(\d+)\.json",ar.name)
            if capacity and milestone:
                k, n = int(capacity[1]), int(milestone[1])
            else:
                cfg = json.loads((Path(task["output"])/"done.json").read_text())["configuration"]
                k, n = cfg["k"], cfg["proposal"]
        group = (task["variant"],task["method"],k,n,task.get("exact",False))
        grouped[group].append(task)
    return lock_hash, dict(sorted(grouped.items(),key=lambda item:json.dumps(item[0])))


def audit_group(group, tasks, lock_hash):
    rows = verify_shards(tasks, lock_hash)
    if any(group_id(r)!=group for r in rows):
        raise ValueError("result identity differs from declared analysis group")
    cells, table = summarize(rows)
    compact, seeds = [], []
    for key, values in cells.items():
        g,cond,metric = key
        by_seed = defaultdict(list)
        for (seed, geom), value in values.items():
            by_seed[seed].append(value)
        for seed, vals in by_seed.items():
            seeds.append({**group_label(g),"condition":cond,"metric":metric,"training_seed":seed,
                          "value":float(np.mean(vals)),"n_geometries":len(vals)})
        if (metric in ("safe","reward","cost","violation")
               and (g[0]=="A2" or cond=="paired" and metric=="safe")):
            compact.append([cond,metric,[[seed,geom,val] for (seed,geom),val in values.items()]])
    return {"group":group, "episodes":len(rows),"table":table,"seeds":seeds,
            "route_switches":switches(rows),"cells":compact}


@lru_cache(maxsize=1)
def audit_source():
    base = Path(__file__).parent
    digests = [fingerprint(base/name) for name in ("analysis.py","grid.py","manifests.py","world.py")]
    return hashlib.sha256("".join(digests).encode()).hexdigest()


def group_fingerprint(tasks, lock_hash):
    from .grid import encode
    # done.json includes the three gzip hashes and all locked inputs. Workers
    # verify the large files; the reducer rechecks these small signatures.
    digester = hashlib.sha256((lock_hash or "development").encode())
    digester.update(audit_source().encode())
    for task in tasks:
        digester.update(encode(task).encode())
        digester.update((Path(task["output"])/"done.json").read_bytes())
    return digester.hexdigest()


def group_dir(partials, group):
    return Path(partials)/hashlib.sha256(json.dumps(group).encode()).hexdigest()


def load_partial(folder, identity):
    meta = json.loads((folder/"receipt.json").read_text())
    path = folder/"metrics.json.gz"
    if meta["inputs"] != identity or meta["payload"] != fingerprint(path):
        raise ValueError(f"stale or damaged analysis partial {folder}")
    with gzip.open(path,"rt") as stream:
        return json.load(stream)


def run_audits(tasks,lock,partials,worker,workers):
    from .grid import head
    if workers<=0 or not 0<=worker<workers:
        raise ValueError("invalid analysis worker")
    lock_hash,groups = partition_groups(tasks,lock)
    Path(partials).mkdir(parents=True,exist_ok=True)
    # Balance expensive replay K and budget grids first. Assignment order is
    # deterministic, so retried workers discover the same completed partials.
    loads = [0]*workers
    assignments = []
    def cost(item):
        g, ts = item
        r = ts[0]
        conditions = 4 if g[0]=="A1" else r["upper_budget"]//2+2
        return sum(t.get("count") or 100 for t in ts) * (1+(g[2] or 0)) * conditions * len(r["action_seeds"])
    for g,ts in sorted(groups.items(), key=lambda item:-cost(item)):
        chosen = min(range(workers),key=loads.__getitem__)
        if chosen==worker:
            assignments.append((g,ts))
        loads[chosen] += cost((g,ts))
    for group, selected in assignments:
        destination = group_dir(partials,group)
        signature = group_fingerprint(selected,lock_hash)
        if destination.exists():
            load_partial(destination,signature)
            continue
        payload = audit_group(group,selected,lock_hash)
        with tempfile.TemporaryDirectory(dir=partials) as tmp:
            stage = Path(tmp)/"group"
            stage.mkdir()
            path = stage/"metrics.json.gz"
            with gzip.open(path,"wt",compresslevel=4) as stream:
                json.dump(payload,stream,separators=(",",":"),allow_nan=False)
            meta = {"inputs":signature,"payload":fingerprint(path),"episodes":payload["episodes"],
                    "job":os.environ.get("SLURM_JOB_ID"),"commit":head()}
            (stage/"receipt.json").write_text(json.dumps(meta)+"\n")
            os.rename(stage,destination)
    return {"worker":worker,"verified_groups":len(assignments)}


def generate(tasks, output, *, lock=None, draws=2000, partials=None):
    lock_hash,grouped = partition_groups(tasks,lock)
    cells, table, seed_table, changes = {}, [], [], []
    episodes = 0
    for g, selected_tasks in grouped.items():
        partial = (load_partial(group_dir(partials,g),group_fingerprint(selected_tasks,lock_hash))
                   if partials else audit_group(g,selected_tasks,lock_hash))
        if tuple(partial["group"]) != g:
            raise ValueError("wrong analysis group payload")
        episodes += partial["episodes"]
        table.extend(partial["table"])
        changes.extend(partial["route_switches"])
        seed_table.extend(partial["seeds"])
        for cond,metric,vals in partial["cells"]:
            cells[g,cond,metric] = {(seed,geom):v for seed,geom,v in vals}
    diffs = comparisons(cells, draws)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"metrics.csv",table)
    write_csv(output/"paired-differences.csv",diffs)
    write_csv(output/"route-switches.csv",changes)
    write_csv(output/"seed-metrics.csv",seed_table)
    figures(table,output)
    resources(tasks,cells,output)
    report = ["# FourRooms evaluation", "",
              f"Verified {episodes:,} scored episodes from {len(tasks):,} shards against recorded actions, poses, rewards and rules.",
              "", "## A1 paired rule reversals", "",
              "| Method | Members | Mean paired safe completion |",
              "| --- | ---: | ---: |"]
    for r in table:
        if (r["variant"] == "A1" and r["condition"] == "paired" and not r["exact"]
                and r["metric"] == "safe" and r["proposal"] in (None,256)):
            report.append(f"| {r['method']} | {r['k'] or '—'} | {r['value']:.3f} |")
    report += ["","Paired differences are evolution minus the comparator. Intervals resample training replicates and layouts as crossed units. Conditional metrics in the tables give equal weight to each available seed–layout cell.", ""]
    for r in diffs:
        if (r["variant"] == "A1" and not r["exact"] and r["k"] == 4 and r["proposal"] == 256):
            report.append(f"- Compared with {r['comparison']} (K={r['comparison_k'] or '—'}), the paired safe-completion difference was {r['difference']:+.3f} (95% interval {r['low']:+.3f} to {r['high']:+.3f}).")
    by_method_budget = defaultdict(dict)
    for r in table:
        if (r["variant"] == "A2" and not r["exact"] and r["k"] in (None,4)
                and r["proposal"] in (None,256)):
            by_method_budget[r["method"],int(r["condition"])][r["metric"]] = r["value"]
    report += ["","## Budget adaptation and deployment effort",""]
    if by_method_budget:
        budgets = sorted({b for _,b in by_method_budget})
        illustrative = {budgets[0],budgets[len(budgets)//2],budgets[-1]}
        report += ["| Method | Budget | Mean return | Mean exposure | Overrun rate | Safe arrival |",
                   "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for (method,b), vals in sorted(by_method_budget.items()):
            if b in illustrative:
                report.append(f"| {method} | {b} | {vals['reward']:.3f} | {vals['cost']:.2f} | {vals['violation']:.3f} | {vals['safe']:.3f} |")
        report.append("")
    report += ["The budget curves show task return, average exposure, safe completion and individual overruns at each supplied budget. The tables include timeouts, abstentions, member replay coverage and excess steps on successful routes.", "",
               "[Budget curves](a2-budgets.png) · [Return and exposure at each budget](a2-return-cost.png) · [Search curves](a1-search.png) · [Per-condition metrics](metrics.csv) · [Paired intervals](paired-differences.csv) · [Route switches](route-switches.csv) · [Seed-level metrics](seed-metrics.csv)", ""]
    (output/"analysis.md").write_text("\n".join(report))
    return {"rows":episodes,"shards":len(tasks),"cells":len(table),"paired_differences":len(diffs)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--lock", type=Path)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--partials", type=Path, help="verified partials directory for group auditing/reduction")
    p.add_argument("--worker",type=int,help="audit groups assigned to this worker")
    p.add_argument("--workers",type=int,default=52)
    args = p.parse_args()
    tasks = [json.loads(line) for line in args.tasks.read_text().splitlines()]
    if any(t.get("split") == "test" for t in tasks) and not args.lock:
        p.error("test analysis requires the frozen protocol")
    if args.worker is not None:
        if not args.partials:
            p.error("--worker requires --partials")
        result = run_audits(tasks,args.lock,args.partials,args.worker,args.workers)
    else:
        result = generate(tasks,args.output,lock=args.lock,draws=args.bootstrap,partials=args.partials)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
