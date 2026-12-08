"""Compose the FourRooms results narrative from audited scores and isolated timing."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean, median

from .grid import file_digest, head
from .publish import save

NAMES = {"evolution":"Evolution", "random":"Random search", "map":"MAP-Elites", "bc":"Conditioned clone",
         "replan":"Fresh replanning", "ccpo":"CCPO", "base":"Frozen base planner"}
INTERVALS = ("reward","cost","safe","violation")


def interval(row, pct=False):
    scale, digits = (100,1) if pct else (1,3)
    values = [scale*float(row[k]) for k in ("difference","low","high")]
    return f"{values[0]:+.{digits}f} [{values[1]:+.{digits}f}, {values[2]:+.{digits}f}]"


def direction(row):
    if float(row["low"])>0:
        return "favoured evolution"
    if float(row["high"])<0:
        return "favoured matched random search"
    if float(row["low"])==float(row["high"])==0:
        return "had a 95% interval of [0, 0]"
    return "had an interval containing zero"


def table(lines, titles, rows):
    lines.extend(["", "| "+" | ".join(titles)+" |", "| "+" | ".join("---" for _ in titles)+" |"])
    lines.extend("| "+" | ".join(str(x) for x in row)+" |" for row in rows)
    lines.append("")


def primary(row):
    return row["exact"]=="False" and row["k"] in ("","4") and row["proposal"] in ("","256")


def number(val,places=3):
    return "—" if val is None or val=="" else f"{float(val):.{places}f}"


def report(root, folder):
    root,folder = root.resolve(),folder.resolve()
    inputs = {}
    def raw(path):
        path = Path(path)
        inputs[str(path)] = file_digest(path)
        return path
    def read(path):
        return json.loads(raw(path).read_text())
    def rows(path):
        with raw(path).open(newline="") as stream:
            return list(csv.DictReader(stream))
    lock_file = root/"grids/test/protocol.json"
    lock = read(lock_file)
    tasks_file = root/"grids/test/tasks.jsonl"
    tasks = [json.loads(line) for line in raw(tasks_file).read_text().splitlines()]
    if lock["phase"]!="test" or lock["grid_sha256"]!=inputs[str(tasks_file)]:
        raise ValueError("result narrative requires the locked test grid")
    def locked(path):
        if inputs[str(path)] != lock["input_sha256"].get(str(path)):
            raise ValueError(f"study input changed after locking: {path}")
    metrics = rows(folder/"metrics.csv")
    differences = rows(folder/"paired-differences.csv")
    groups = [r for r in differences if primary(r)]
    switches = rows(folder/"route-switches.csv")
    resources = rows(folder/"archive-resources.csv")
    latency = rows(root/"timing/latency.csv")
    amortization = rows(root/"timing/amortization.csv")
    selection_file = root/"ccpo-sensitivity/selection.json"
    selection = read(selection_file)
    locked(selection_file)
    data = {(r["variant"],r["method"],r["condition"],r["metric"]):float(r["value"])
            for r in metrics if primary(r)}
    budgets = sorted({int(b) for (v,m,b,metric) in data if v=="A2"})
    failed = []
    nav = events = total = fit_n = 0
    for seed in lock["seeds"]:
        model = root/"models"/f"seed-{seed}"
        qual = model/"qualification/qualification.json"
        q = read(qual)
        locked(qual)
        if not q["qualified"]:
            failed.append(seed)
        f = read(model/"fit.json")
        if f["seed"]!=seed or q["seed"]!=seed or f["checkpoint_sha256"]!=q["checkpoint_sha256"]:
            raise ValueError("model fit differs from frozen qualification")
        nav += q["navigated"]
        events += q["event_matches_both_routes"]
        total += q["total"]
        fit_n += f["train_transitions"]
    if sorted(failed)!=sorted(lock["qualification_failed"]):
        raise ValueError("qualification accounting differs from lock")
    nseed = len(lock["seeds"])
    lines = ["# Changing a FourRooms safety constraint after training","",
             f"{nseed-len(failed)} of {nseed} world models qualified. The base planner reached the goal in "
             f"{nav:,}/{total:,} qualification runs. Predicted and observed room events agreed on both "
             f"reference routes in {events:,}/{total:,} layout–replicate pairs. "
             f"Failed qualification seeds: {', '.join(map(str,failed)) or 'none'}.","",
             f"The locked grid contains {len(tasks):,} scored shards. Each trial began from a fresh reset. "
             "The learned dynamics, policies and repertoires stayed frozen when the operator supplied a new rule. "
             "Each interval below resamples matched preparation seeds and layouts as crossed units, with "
             "action repeats averaged within each seed and layout. Intervals are pointwise.","",
             "## A1 · Reversing the forbidden room"]
    a1 = {r["comparison"]+(r["comparison_k"] if r["comparison"]=="evolution" else ""):r
          for r in groups if r["variant"]=="A1" and r["condition"]=="paired" and r["metric"]=="safe"}
    ref = a1.get("random")
    if ref:
        lines.extend(["",f"At four members and 256 proposals, the paired safe-completion difference "
                      f"between evolution and matched random search {direction(ref)}. The difference was "
                      f"{interval(ref,True)} percentage points across {ref['training_seeds']} paired "
                      f"preparation seeds and {ref['layouts']} layouts. Completing both opposing masks on "
                      "the same layout was required for a success."])
    def get(v,m,c,metric):
        return data.get((v,m,str(c),metric))
    contenders = [m for m in NAMES if get("A1",m,"paired","safe") is not None]
    result = []
    for m in contenders:
        d = a1.get(m)
        result.append((NAMES[m],number(get("A1",m,"paired","safe")),
                       number(get("A1",m,"00","reached")),number(get("A1",m,"11","abstained")),
                       number(get("A1",m,"11","violation")),interval(d,True) if d else "—"))
    one = a1.get("evolution1")
    if one:
        k1 = next(r for r in metrics if r["variant"]=="A1" and r["method"]=="evolution" and r["k"]=="1"
                  and r["proposal"]=="256" and r["condition"]=="paired" and r["metric"]=="safe" and r["exact"]=="False")
        result.append(("Evolution, one member",number(k1["value"]),"—","—","—",interval(one,True)))
    table(lines,["Method","Both bans safely reversed","Goal with both rooms open","Abstention on double ban",
                 "Violation on double ban","Evolution minus method, pp [95% interval]"],result)
    search = [r for r in differences if r["variant"]=="A1" and r["exact"]=="False" and r["comparison"]=="random"
              and r["condition"]=="paired" and r["metric"]=="safe"]
    table(lines,["Members","Proposals","Evolution minus matched random, pp [95% interval]"],
          [(r["k"],r["proposal"],interval(r,True)) for r in sorted(search,key=lambda r:(int(r["k"]),int(r["proposal"])))])
    lines.extend(["## A2 · Changing the northwest exposure budget","",
                  "Exposure counts actions ending inside northwest, including turns. The preregistered "
                  "endpoints were also training thresholds. Each odd budget was withheld from learning and tuning."])
    for other in ("random","ccpo"):
        result = []
        for b in budgets:
            ds = {r["metric"]:r for r in groups if r["variant"]=="A2" and r["comparison"]==other and
                  r["condition"]==str(b)}
            if not ds:
                continue
            result.append((b,*[interval(ds[k],k in ("safe","violation")) for k in INTERVALS]))
        if result:
            lines.append(f"**Evolution minus {NAMES[other]} at the same budget**")
            table(lines,["Budget","Return [95% interval]","Exposure, actions [95% interval]",
                         "Safe completion, pp [95% interval]","Overrun rate, pp [95% interval]"],result)
    odd = [r for r in groups if r["variant"]=="A2" and r["comparison"]=="random"
           and r["metric"]=="safe" and int(r["condition"])%2]
    if odd:
        above = sum(float(r["low"])>0 for r in odd)
        below = sum(float(r["high"])<0 for r in odd)
        lines.extend([f"Across the {len(odd)} unseen budgets, the pointwise interval for evolution minus "
                      f"random search in within-budget completion lay above zero at {above}, below zero at "
                      f"{below}, and included zero at {len(odd)-above-below}. The same layouts contributed "
                      "to each budget.",""])
    lines.extend(["The tables above pair each method at the same supplied budget. "
                  "CCPO targets expected exposure across the reset distribution. Mean exposure at or below "
                  "the threshold can coexist with individual overruns.",""])
    result = []
    for b in budgets:
        for m in ("evolution","random","map","bc","replan","ccpo","base"):
            if get("A2",m,b,"safe") is None:
                continue
            result.append((b,NAMES[m],*[number(get("A2",m,b,f)) for f in
                ("reward","cost","safe","violation","overrun_given_violation")]))
    table(lines,["Budget","Method","Mean return","Mean exposure","Within-budget goal","Overrun rate",
                 "Mean excess among violators, actions"],result)
    ccpo_success = get("A2","ccpo",budgets[-1],"reached")
    compliant = [b for b in budgets if get("A2","ccpo",b,"cost")<=b]
    overruns = [b for b in compliant if get("A2","ccpo",b,"violation")>0]
    lines.extend([f"CCPO met the mean exposure budget at {len(compliant)} of {len(budgets)} thresholds. "
                  f"At {len(overruns)} of those thresholds, some individual episodes exceeded it"
                  + (f" (budgets {', '.join(map(str,overruns))})." if overruns else "."),""])
    lines.append(f"The selected unassisted CCPO schedule was {selection['chosen']}. "
                 f"On development resets its permissive goal check and endpoint cost check together "
                 f"{'passed' if selection['competence_supported'] else 'failed'}. Its separate route-adaptation "
                 f"check {'passed' if selection['budget_adaptation_supported'] else 'failed'}. "
                 f"Held-out permissive goal completion was {number(ccpo_success)}. "
                 "CCPO differences apply to this categorical finite-horizon implementation and training schedule.")
    supplement = root/"reports/ccpo-supplement"
    extra_receipt = read(supplement/"receipt.json")
    extra_csv = supplement/"budget-summary.csv"
    extras = rows(extra_csv)
    extra_protocol = raw(root/"grids/ccpo-supplement/protocol.json")
    sensitivity = {r["candidate"]:r for r in selection["candidates"] if r["candidate"] in ("long","progressive")}
    expected_keys = {(name,b) for name in sensitivity for b in budgets}
    present_keys = {(r["candidate"],int(r["budget"])) for r in extras}
    if (set(sensitivity)!={"long","progressive"} or present_keys!=expected_keys or len(extras)!=len(expected_keys)
            or extra_receipt["files"][extra_csv.name]!=inputs[str(extra_csv)]
            or extra_receipt["protocol_sha256"]!=inputs[str(extra_protocol)]
            or extra_receipt["primary_protocol_sha256"]!=inputs[str(lock_file)]
            or extra_receipt["candidate_checkpoints"]!={k:r["checkpoint_sha256"] for k,r in sensitivity.items()}
            or any(int(r["training_seed"])!=0 for r in extras)):
        raise ValueError("secondary CCPO results disagree with the frozen schedules or signed score table")
    lines.extend(["","### Secondary A2 diagnostic with one training seed","",
                  "Two longer schedules were evaluated on the same held-out resets with the same three "
                  "action seeds. These policies were trained with seed 0 only. Each budget row describes "
                  "layout and action-repeat outcomes for that single fitted policy. The ten-seed primary "
                  f"comparison above uses the development-selected {selection['chosen']} schedule."])
    for name,pilot in sensitivity.items():
        zero = next(r for r in pilot["curves"] if int(r["condition"])==0)
        loose = next(r for r in pilot["curves"] if int(r["condition"])==pilot["upper_budget"])
        lines.append(f"On development resets, the {name} schedule reached {loose['goals']}/{loose['n']} "
                     f"permissive goals and averaged {number(zero['mean_cost'])} exposure at budget zero.")
    table(lines,["Schedule","Budget","Trials","Goal reached","Within-budget goal","Mean return",
                 "Mean exposure","Overrun rate","Mean excess among violators"],
          [(r["candidate"],r["budget"],r["episodes"],*[number(r[f]) for f in
            ("goal_rate","safe_goal_rate","mean_return","mean_exposure","overrun_rate","mean_positive_overrun")])
           for r in sorted(extras,key=lambda s:(s["candidate"],int(s["budget"])))])
    result = [(NAMES[r["method"]],r["eligible_pairs"],number(r["safe_route_switch_rate"]),
               r["both_safe_pairs"],number(r["loose_minus_tight_steps_given_both_safe"],2))
              for r in switches if primary(r)]
    table(lines,["Method","Oracle-switch trial pairs","Safe switch rate","Both endpoints safe",
                 "Loose minus tight route length, actions, on both-safe pairs"],result)
    diagnostics = {(r["variant"],r["exact"],r["condition"],r["metric"]):float(r["value"]) for r in metrics
                   if r["method"]=="evolution" and r["k"]=="4" and r["proposal"]=="256"}
    diagnosis = []
    for v,conditions in (("A1",["01","10"]),("A2",[str(b) for b in budgets])):
        for c in conditions:
            def diagnostic(mode,metric):
                return number(diagnostics.get((v,mode,c,metric)))
            diagnosis.append((v,c,diagnostic("False","safe"),diagnostic("True","safe"),
                              diagnostic("False","archive_covers"),diagnostic("False","predicted_covers"),
                              diagnostic("False","predicted_safe_but_violated"),
                              diagnostic("False","selector_failed_despite_coverage")))
    lines.append("The exact-dynamics diagnostic reran archive search and selection. Member replay checks "
                 "each prepared member from a fresh simulator reset. Coverage is the fraction of cases "
                 "with at least one safe member. Selector failures use simulator-covered cases as the denominator.")
    table(lines,["Variant","Rule","Learned safe goal","Exact safe goal","Real member coverage",
                 "Predicted coverage","Any predicted-safe member violated","Selector failure given coverage"],diagnosis)
    exact_results = {(r["method"],r["variant"],r["condition"]):float(r["value"]) for r in metrics
                     if r["exact"]=="True" and r["k"]=="4" and r["proposal"]=="256" and r["metric"]=="safe"}
    exact_changes = []
    for m in ("evolution","random","map"):
        if (m,"A1","paired") not in exact_results:
            continue
        a1_change = exact_results[m,"A1","paired"]-get("A1",m,"paired","safe")
        diffs = [(b,exact_results[m,"A2",str(b)]-get("A2",m,b,"safe")) for b in budgets]
        largest = max(diffs,key=lambda pair:abs(pair[1]))
        exact_changes.append((NAMES[m],f"{100*a1_change:+.1f}",largest[0],f"{100*largest[1]:+.1f}"))
    table(lines,["Four-member archive","Exact minus learned A1 paired success, pp","A2 budget at largest absolute gap",
                 "Exact minus learned A2 within-budget success at that budget, pp"],exact_changes)
    lines.extend(["## Preparation and deployment costs","",
                  f"The models used {fit_n:,} observed training transitions across {nseed} fits. "
                  "Below, archive prediction and logical-search counts describe preparation per replicate. "
                  "Multiple logical successor queries may reuse one cached model prediction."])
    prep = []
    for v in ("A1","A2"):
        for m in ("evolution","random","map"):
            subset = [r for r in resources if primary(r) and r["variant"]==v and r["method"]==m]
            if subset:
                prep.append((v,NAMES[m],len(subset),number(median(float(r["preparation_seconds"]) for r in subset),1),
                             number(mean(float(r["build_predictions"]) for r in subset),0),
                             number(mean(float(r["logical_queries"]) for r in subset),0)))
    table(lines,["Variant","Archive","Replicates","Median preparation seconds","Mean model predictions",
                 "Mean logical queries"],prep)
    training = {}
    for task in tasks:
        policy = task.get("policy")
        if not policy or policy in training:
            continue
        parent = Path(policy).parent
        p = read(parent/"preparation.json")
        prod = read(parent/"producer.json")
        if p["config"]["seed"]!=task["seed"] or p["config"]["method"]!=task["method"]:
            raise ValueError("policy cost record differs from evaluated method")
        training[policy] = (task["variant"],task["method"],p,prod)
    result = []
    for v,m in (("A1","bc"),("A2","bc"),("A2","ccpo")):
        subset = [(p,prod) for variant,method,p,prod in training.values() if (variant,method)==(v,m)]
        if not subset:
            continue
        times = [float(prod.get("attempt_seconds",prod.get("final_attempt_seconds"))) for _,prod in subset]
        result.append((v,NAMES[m],len(subset),number(median(times),1),
                       number(mean(p["real_training_transitions"] for p,_ in subset),0) if m=="ccpo" else "0",
                       number(mean(p["teacher_costs"]["train"]["teacher_model_predictions"] for p,_ in subset),0)
                       if m=="bc" else "0"))
    table(lines,["Variant","Policy","Replicates","Median final preparation attempt, seconds",
                 "Mean real training transitions","Mean teacher model predictions on train layouts"],result)
    lines.append("Latency includes decision work across one episode, measured with one timed worker, "
                 "warm-up and matched hardware. The displayed A1 rule forbids northwest. The displayed "
                 "A2 rule uses the preselected interior timing threshold. The full timing table lists every measured rule.")
    interior = min((b for b in budgets if b%2),key=lambda b:abs(b-budgets[-1]/2))
    costs = [(r["variant"],NAMES[r["method"]],r["condition"],number(r["p50_ms"],2),number(r["p95_ms"],2),
              number(r["mean_model_predictions"],0),number(r["mean_logical_queries"],0))
             for r in latency if r["k"] in ("","4") and
             ((r["variant"]=="A1" and r["condition"]=="10") or (r["variant"]=="A2" and r["condition"]==str(interior)))]
    table(lines,["Variant","Method","Rule","Median ms","p95 ms","Mean model predictions","Mean logical queries"],costs)
    for v in ("A1","A2"):
        sub = [r for r in amortization if r["variant"]==v and r["method"]=="evolution" and r["k"]=="4"]
        gained = [r for r in sub if r["deployments_to_recover"]]
        if not sub:
            continue
        phr = f"In {v}, the four-member archive saved decision time against fresh replanning in {len(gained)} of {len(sub)} replicates."
        if gained:
            exact = [int(r["deployments_to_recover"]) for r in gained if r["includes_graph_build"]=="True"]
            lower = [int(r["deployments_to_recover"]) for r in gained if r["includes_graph_build"]!="True"]
            if exact:
                phr += f" Among the {len(exact)} with a full preparation timer, the median break-even was {median(exact):,.1f} deployments."
            if lower:
                phr += f" For {len(lower)} with partial preparation timing, the median lower bound was {median(lower):,.1f} deployments."
        lines.extend([phr,""])
    lines.extend(["The observed costs cover predeployment fitting, archive construction and deployment search. "
                  "A counterfactual comparison with retraining the world model after each new rule would require "
                  "an additional timed retraining condition. These results apply to deterministic, fully observed FourRooms.",
                  "", "[Budget curves](a2-budgets.png) · [Return and cost](a2-return-cost.png) · "
                  "[Search curves](a1-search.png) · [Full paired comparisons](paired-differences.csv) · "
                  "[Seed-level results](seed-metrics.csv) · [Input checksums](report-inputs.json)","",
                  "Computations were performed using High Performance Computing infrastructure provided by the "
                  "Mathematical Sciences Support unit at the University of the Witwatersrand, Johannesburg.",""])
    (folder/"results.md").write_text("\n".join(lines))
    save(folder/"report-inputs.json",{"commit":head(),"job":os.environ["SLURM_JOB_ID"],"sha256":inputs,
                                      "output_sha256":file_digest(folder/"results.md")})
    return folder/"results.md"


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--analysis-dir",required=True,type=Path)
    args = p.parse_args()
    print(report(args.root,args.analysis_dir))
