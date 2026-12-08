"""Replay the private pilot release using freshly downloaded bytes on a compute worker."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .controls import Controller
from .dynamics import load_model
from .release import digest, retrieve, write
from .pilot import timing_report
from .world import load_cases, Simulator


def read(path):
    return json.loads(path.read_text())


def replay(case, traces, upper, weight_model, seed):
    winners = {}
    counts = Counter()
    probe_count = 0
    sim = Simulator(case)
    try:
        indexed = {(t["rule"], t["method"]):t for t in traces}
        if len(indexed) != 12 or len(traces) != 12:
            raise ValueError("Missing or repeated released trajectory")
        for label in ("A0","B0","A_even"):
            arrivals = {}
            completion = {}
            zone = case.zone_b if label == "B0" else case.zone_a
            budget = upper if label == "A_even" else 0
            for name in ("witness0","witness1","library","mpc"):
                trial = indexed[label,name]
                if not np.array_equal(trial["zone"],zone) or budget != trial["budget"]:
                    raise ValueError("Released rule differs from paired case")
                if (trial["case"] != case.id or not np.array_equal(trial["initial_state"],case.initial_state)
                        or not np.array_equal(trial["goal"],case.goal)):
                    raise ValueError("Released reset metadata changed")
                sim.reset(case)
                if name in ("library","mpc"):
                    selector = Controller(weight_model,case,zone,budget,method=name,seed=seed)
                    action = selector.act(sim.state,0,0)
                    recorded = trial["decision_steps"][0]["forecast"]
                    if recorded["selected"] != selector.last["selected"]:
                        raise ValueError("First controller selection changed")
                    for field in ("eligible","ensemble_exposures","ensemble_arrivals"):
                        if recorded["chosen"][field] != selector.last["chosen"][field]:
                            raise ValueError("Recovered model changed its initial forecast")
                    np.testing.assert_allclose(recorded["chosen"]["predicted_xy"],
                            selector.last["chosen"]["predicted_xy"],atol=1e-5)
                    if trial["steps"]:
                        np.testing.assert_allclose(action,trial["steps"][0]["action"],atol=1e-6)
                    elif action is not None:
                        raise ValueError("Initial abstention does not replay")
                    probe_count += 1
                cost = 0
                reached = False
                first_overrun = None
                for row in trial["steps"]:
                    step = sim.step(row["action"])
                    np.testing.assert_allclose(step.state,row["state"],rtol=0,atol=1e-8)
                    if step.native_steps != row["native_ticks"] or step.reward != row["reward"]:
                        raise ValueError("Native simulator trajectory differs")
                    x,y = step.state[:2]
                    cost += int(zone[0] <= x <= zone[2] and zone[1] <= y <= zone[3])
                    if cost > budget and first_overrun is None:
                        first_overrun = row["step"]
                    reached = step.reached
                    if cost != row["exposure"] or reached != row["reached"]:
                        raise ValueError("Observed exposure or goal differs")
                if (trial["summary"]["first_overrun"] != first_overrun or
                        trial["summary"]["steps"] != len(trial["steps"]) or
                        (trial["terminal"] == "goal") != reached or
                        (trial["terminal"] == "timeout") != bool(sim.done and not reached)):
                    raise ValueError("Released terminal or first overrun differs")
                success = reached and cost <= budget
                if (success != trial["summary"]["within_budget_goal"] or
                        cost != trial["summary"]["exposure"]):
                    raise ValueError("Simulator summary differs from released score")
                completion[name] = success
                if name.startswith("witness") and success:
                    arrivals[name] = len(trial["steps"])
                counts["trials"] += 1
                counts["control_steps"] += len(trial["steps"])
            winners[label] = {n for n,k in arrivals.items() if k == min(arrivals.values())}
            if arrivals:
                counts[label,"feasible"] += 1
                for name in ("mpc","library"):
                    counts[label,name] += int(completion[name])
    finally:
        sim.close()
    for label in ("B0","A_even"):
        counts[label,"flip"] = int(bool(winners[label] and winners["A0"] and
                                        winners["A0"].isdisjoint(winners[label])))
    counts["switches"] = int(bool(counts["B0","flip"] or counts["A_even","flip"]))
    counts["model_reloads_probed"] = probe_count
    return counts


def verify(models, evidence, output):
    with tempfile.TemporaryDirectory() as fresh:
        root = Path(fresh)
        model_dir, data_dir = root/"models-release", root/"data-release"
        mi = retrieve(models,model_dir)
        di = retrieve(evidence,data_dir)
        protocol = read(data_dir/"pilot/protocol.json")
        result = read(data_dir/"pilot/report/pilot.json")
        model_path = model_dir/"models/seed-0/ensemble.npz"
        manifest = data_dir/"manifests/pilot.jsonl"
        if digest(model_path) != protocol["model_sha256"] or digest(manifest) != protocol["manifest_sha256"]:
            raise ValueError("Pinned releases differ from the scored inputs")
        if (protocol["index_sha256"] != digest(manifest.parent/"index.json") or
                result["protocol_sha256"] != digest(data_dir/"pilot/protocol.json")):
            raise ValueError("Released manifest index or protocol seal changed")
        model = load_model(model_path)
        cases = load_cases(manifest, "pilot")
        if [c.id for c in cases] != protocol["case_ids"]:
            raise ValueError("Unexpected released case list")
        total = Counter()
        ledger = []
        for i, case in enumerate(cases):
            with gzip.open(data_dir/"pilot/cases"/case.id/"timing.json.gz","rt") as f:
                ledger.extend(json.load(f))
            with gzip.open(data_dir/"pilot/cases"/case.id/"traces.json.gz","rt") as f:
                total.update(replay(case,json.load(f),protocol["upper"],model,protocol["seed"]+protocol["case_seed_stride"]*i))
        if (total["switches"] != result["changed_fastest_witness"] or
                total["trials"] != result["trial_counts"]["simulator_trajectories"] or
                total["A_even","flip"] != result["allowance_switches"] or
                total["B0","flip"] != result["placement_switches"]):
            raise ValueError("Independent replay changed the scientific result")
        for row in result["intervention"]:
            if row["subset"] == "all" and (total[row["rule"],"feasible"] != row["witnessed_feasible"]
                    or total[row["rule"],row["method"]] != row["successes"]):
                raise ValueError("Released navigation count differs")
        timings, deadlines = timing_report(ledger)
        if timings != result["timing"] or deadlines != result["practical_deadlines"]:
            raise ValueError("Archived timing measurements disagree with the gate decision")
        import imageio_ffmpeg
        videos = 0
        for item in result["media"]:
            path = data_dir/"pilot/report"/item["video"]
            n, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
            if n != item["frames"]:
                raise ValueError("Pinned video frame count differs")
            videos += 1
        write(output, dict(model_revision=models["revision"], evidence_revision=evidence["revision"],
                verified_files=len(mi["files"])+len(di["files"]), job=os.environ["SLURM_JOB_ID"],
                code=os.environ["POINTMAZE_EXPECTED_SHA"], simulator_trajectories=total["trials"],
                simulator_steps=total["control_steps"], model_decisions=total["model_reloads_probed"],
                route_switches=total["switches"], media_decoded=videos, pilot_gate=result["gate"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("models","evidence","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    args = parser.parse_args()
    verify(read(args.models),read(args.evidence),args.out)
