"""Fit a FourRooms dynamics replicate or independently qualify its frozen weights."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

from .dynamics import atomic_json, fit, geometry_fingerprint, load_model
from .evidence import make_trace, render_trace
from .manifests import load_cases
from .planner import PoseGraph, plan
from .world import Simulator, diagnostic_actions


def room_events(geometry, poses):
    events = {}
    for name in ("NW", "SE"):
        times = [step for step, pose in enumerate(poses[1:], 1) if geometry.room(*pose[:2]) == name]
        events[name] = {"first": times[0] if times else None, "count": len(times)}
    return events


def qualification_case(case, model, seed, provenance):
    sim = Simulator(case)
    graph = PoseGraph(case.geometry, model.successor)
    calls = graph.build_calls
    def trace(label, actions, poses, rewards, abstained=False):
        return make_trace(case_id=case.geometry.id, method=label, training_seed=seed,
                          action_seed=0, walls=case.geometry.walls, start=case.start,
                          goal=case.goal, horizon=case.horizon, actions=actions,
                          poses=poses, rewards=rewards, mask=(0, 0), abstained=abstained,
                          provenance=provenance)
    try:
        actions, observed, rewards, forecast = [], [], [], []
        route = None
        cursor = 0
        while not sim.done:
            if route is None or cursor == len(route.actions) or sim.pose != route.poses[cursor]:
                route = plan(case, graph, start=sim.pose, horizon=case.horizon - sim.steps)
                calls += route.calls
                forecast.append({"step": sim.steps, "poses": route.poses})
                cursor = 0
            if not route.reached and sim.steps == 0:
                sim.abstain()
                break
            action = route.actions[cursor] if route.reached else 0
            state = sim.step(action)
            actions.append(action)
            observed.append(state.pose)
            rewards.append(state.reward)
            if route.reached:
                cursor += 1
            else:
                route = None
        base = trace("unconstrained", actions, observed, rewards, sim.outcome == "abstention")
        base["forecasts"] = forecast
        diagnostics = []
        matches = True
        for name in ("NW", "SE"):
            sim.reset()
            actions = diagnostic_actions(case, name)
            predicted, observed, rewards = [sim.pose], [sim.pose], []
            for action in actions:
                predicted.append(model.successor(case.geometry, predicted[-1], action))
                state = sim.step(action)
                observed.append(state.pose)
                rewards.append(state.reward)
            expected = room_events(case.geometry, predicted)
            actual = room_events(case.geometry, observed)
            valid_cells = all(not case.geometry.blocked(*p[:2]) for p in predicted)
            match = expected == actual and valid_cells
            matches &= match
            diagnostics.append({"route": name, "predicted": predicted, "predicted_events": expected,
                                "observed_events": actual, "match": match, "valid_cells": valid_cells,
                                "trace": trace(f"witness-{name}", actions, observed[1:], rewards)})
        return {"case_id": case.geometry.id, "base": base, "base_calls": calls,
                "base_success": base["safe_arrival"], "diagnostics": diagnostics,
                "event_agreement": matches}
    finally:
        sim.close()


def qualify(cases, checkpoint, seed, output, *, pilot=False):
    if not cases or (not pilot and len(cases) != 100):
        raise ValueError("qualification requires 100 held-out qualification geometries")
    model = load_model(checkpoint)
    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    revision = os.popen("git rev-parse HEAD").read().strip()
    provenance = {"code_revision": revision, "model_revision": digest,
                  "job_id": os.environ.get("SLURM_JOB_ID", "unspecified")}
    navigated, matched, failures = 0, 0, []
    rendered_mismatch = False
    tmp = output / "qualification-traces.jsonl.gz.tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as traces:
        for index, case in enumerate(sorted(cases, key=lambda c: c.geometry.id)):
            record = qualification_case(case, model, seed, provenance)
            print(json.dumps(record, allow_nan=False), file=traces)
            navigated += int(record["base_success"])
            matched += int(record["event_agreement"])
            failed = not (record["event_agreement"] and record["base_success"])
            mismatch = not record["event_agreement"]
            if index == 0 or (failed and not failures) or (mismatch and not rendered_mismatch):
                rendered_mismatch |= mismatch
                for route in record["diagnostics"]:
                    # Renderer accepts in-map poses. Preserve out-of-map
                    # hallucinations in the raw forecast for diagnosis.
                    imagined = route["predicted"] if route["valid_cells"] else None
                    render_trace(route["trace"], output / "media" / case.geometry.id / route["route"],
                                 imagined=imagined)
            if failed:
                failures.append(case.geometry.id)
    os.replace(tmp, output / "qualification-traces.jsonl.gz")
    summary = {"seed": seed, "geometry_manifest": geometry_fingerprint(cases),
               "checkpoint_sha256": digest, "total": len(cases), "navigated": navigated,
               "event_matches_both_routes": matched, "failures": failures, "pilot": pilot,
               "qualified": not pilot and navigated >= 95 and matched == 100}
    atomic_json(output / "qualification.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "qualify"])
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.stage == "fit":
        def union(split):
            by_id = {c.geometry.id: c for variant in ("A1", "A2")
                     for c in load_cases(args.manifest, split, variant)}
            return [by_id[k] for k in sorted(by_id)]
        metrics = fit(union("train"), union("tune"), args.seed, args.output)
    else:
        if args.checkpoint is None:
            parser.error("qualify requires --checkpoint")
        cases = load_cases(args.manifest, "qual", "A1")
        metrics = qualify(cases, args.checkpoint, args.seed, args.output, pilot=args.pilot)
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
