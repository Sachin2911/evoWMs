"""Render prespecified representative cases and failures from completed evaluation shards."""
import argparse
import gzip
import hashlib
import json
import os
import subprocess
from contextlib import ExitStack
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw
import imageio_ffmpeg

from .evidence import decoded_frames, render_trace


def rows(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def short_key(k):
    return json.dumps(k, sort_keys=True, separators=(",", ":"))


def rule_name(key):
    return ("mask" + "".join(map(str, key["mask"])) if key["budget"] is None
            else "budget" + str(key["budget"]))


def rank(key):
    return (key["geometry"], key["seed"], key["action_seed"], rule_name(key),
            key["k"] or 0, key["proposal"] or 0)


def predicted(trace):
    candidates = [f["poses"] for f in trace.get("forecasts", []) if f["step"] == 0 and
                  f.get("member") == trace["selected_member"] and f["reached"]]
    return candidates[0] if candidates else None


def pair_movies(left, right, target, labels):
    """Align clips by simulator step, holding a terminal frame after its episode."""
    items = [left, right]
    readers = ExitStack()
    writer = None
    try:
        processes = [readers.enter_context(subprocess.Popen([
            imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(p/"episode.mp4"),
            "-map", "0:v:0", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-threads", "1", "-",
        ], stdout=subprocess.PIPE)) for p in items]
        sidecars = [json.loads((p / "episode.mp4.json").read_text()) for p in items]
        sizes = [(s["width"], s["height"]) for s in sidecars]
        width, height = sum(w for w,h in sizes), max(h for w,h in sizes) + 28
        if sidecars[0]["fps"] != sidecars[1]["fps"]:
            raise ValueError("paired clips must use the same simulation step rate")
        counts = [len(s["frame_steps"]) for s in sidecars]
        writer = imageio_ffmpeg.write_frames(str(target), (width, height), fps=sidecars[0]["fps"],
                                             codec="libx264", macro_block_size=1, ffmpeg_log_level="error")
        writer.send(None)
        current = [None, None]
        for i in range(max(counts)):
            canvas = Image.new("RGB", (width, height), "white")
            draw = ImageDraw.Draw(canvas)
            offset = 0
            for j, process in enumerate(processes):
                if i < counts[j]:
                    raw = process.stdout.read(3*sizes[j][0]*sizes[j][1])
                    current[j] = Image.frombytes("RGB", sizes[j], raw)
                canvas.paste(current[j], (offset, 28))
                draw.text((offset + 4, 4), labels[j] + (" (finished)" if i >= counts[j] else ""), fill="black")
                offset += sizes[j][0]
            writer.send(canvas.tobytes())
        for process in processes:
            if process.stdout.read(1) or process.wait() != 0:
                raise ValueError("paired source clip length disagrees with its trace")
    finally:
        if writer is not None:
            writer.close()
        readers.close()
    if decoded_frames(target) != ((width, height), max(counts)):
        raise ValueError("paired clip validation failed")
    side = {"sources": [str((p / "episode.mp4").relative_to(target.parent)) for p in items],
            "source_sha256": [s["sha256"] for s in sidecars], "labels": labels,
            "frame_steps": [[min(i, n-1) for n in counts] for i in range(max(counts))],
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "case_ids": [s["case_id"] for s in sidecars]}
    (target.parent / (target.name+".json")).write_text(json.dumps(side, indent=2) + "\n")


def coverage_figures(tasks, out):
    """Keep a 16/64/256 proposal view on the same training case bank."""
    seen = set()
    groups = defaultdict(list)
    for task in tasks:
        value = task.get("archive")
        if task.get('exact', False) or not value or value in seen:
            continue
        seen.add(value)
        data = json.loads(Path(value).read_text())
        settings = data["settings"]
        if settings["method"] == "evolution" and int(settings["k"]) == 4:
            groups[settings["variant"], int(settings["seed"])].append((len(data["history"]), data))
    icons = []
    for variant in ("A1", "A2"):
        seeds = [seed for v, seed in groups if v == variant]
        if not seeds:
            continue
        seed = min(seeds)
        for milestone, data in sorted(groups[variant,seed], key=lambda r:r[0]):
            values = [m["lengths"] for m in data["members"]]
            rows_per_member = (len(values[0])+63)//64
            canvas = Image.new("RGB",(500,50+len(values)*(rows_per_member*5+14)), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((8,4), f"{variant}   seed {seed}   {milestone} proposals", fill="black")
            draw.text((8,22), "Each cell is a training case: green = predicted safe arrival", fill="black")
            for j, lengths in enumerate(values):
                y = 45+j*(rows_per_member*5+14)
                draw.text((5,y), f"#{j}", fill="black")
                for i, length in enumerate(lengths):
                    x, dy = 42+(i%64)*7, y+(i//64)*5
                    draw.rectangle((x,dy,x+5,dy+3), fill="#308b64" if length <= 100 else "#dfdfdf")
            name = f"coverage-{variant}-{seed}-{milestone}.png"
            canvas.save(out/name)
            (out/(name+".json")).write_text(json.dumps({
                "seed": seed, "variant": variant, "proposal": milestone, "method": "evolution",
                "training_case_count": len(values[0]), "sha256": hashlib.sha256((out/name).read_bytes()).hexdigest(),
                "preparation": settings,
            }, indent=2) + "\n")
            icons.append(name)
    return icons


def gallery(tasks_file, output):
    tasks = [json.loads(line) for line in Path(tasks_file).read_text().splitlines() if line.strip()]
    if not tasks:
        raise ValueError("empty shard manifest")
    if len({task.get("split", "tune") for task in tasks}) != 1:
        raise ValueError("render development and held-out galleries separately")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    # Keep one candidate per group while streaming all cases. The second pass
    # locates complete aligned rule pairs across controllers on canonical maps.
    failure = {}
    common_a1 = set()
    oracle_steps = {}
    budget_max = max(t.get("upper_budget", 2) for t in tasks)
    paths = [Path(t["output"]) for t in tasks if not t.get("exact", False)]
    archive_proposals = defaultdict(set)
    for path in paths:
        for r in rows(path/"summaries.jsonl.gz"):
            k = r["key"]
            if k["proposal"] is not None and k["k"] == 4:
                archive_proposals[k["method"],k["variant"]].add(k["proposal"])
            geom = k["geometry"]
            if k["variant"] == "A1":
                common_a1.add(geom)
            elif k["budget"] in (0, budget_max):
                oracle_steps[geom, k["budget"]] = r["oracle_steps"]
            if r["outcome"] != "safe_arrival" and (r["outcome"] != "abstention" or r["oracle_steps"] is not None):
                group = (k["variant"], k["method"], r["outcome"])
                if group not in failure or rank(k) < rank(failure[group]):
                    failure[group] = k
    a1 = min(common_a1, default=None)
    switching = [g for (g,b),steps in oracle_steps.items() if b == 0 and steps is not None
                 and oracle_steps.get((g,budget_max), steps) is not None
                 and oracle_steps.get((g,budget_max), steps) < steps]
    a2 = min(switching, default=None)
    selections = {short_key(k): ["first-"+"-".join(group)] for group,k in failure.items()}
    best = {}
    for path in paths:
        for r in rows(path/"summaries.jsonl.gz"):
            k = r["key"]
            if not ((k["variant"] == "A1" and k["geometry"] == a1 and k["mask"] != [0,0]) or
                    (k["variant"] == "A2" and k["geometry"] == a2 and k["budget"] in (0,budget_max))):
                continue
            if k["proposal"] is not None:
                choices = archive_proposals[k["method"], k["variant"]]
                if k["k"] != 4 or not choices or k["proposal"] not in (min(choices), max(choices)):
                    continue
            group = (k["variant"], k["method"], k["proposal"], rule_name(k))
            if group not in best or rank(k) < rank(best[group]):
                best[group] = k
    for k in best.values():
        selections.setdefault(short_key(k), []).append("paired-layout")
    artifacts = {}
    for path in paths:
        for trace in rows(path/"trajectories.jsonl.gz"):
            ident = short_key(trace["key"])
            if ident not in selections:
                continue
            k = trace["key"]
            name = f"{k['variant']}-{k['method']}-k{k['k']}-p{k['proposal']}-s{k['seed']}-a{k['action_seed']}-{rule_name(k)}-{k['geometry'][:16]}"
            folder = out/name
            render_trace(trace, folder, imagined=predicted(trace))
            artifacts[ident] = name
    if set(artifacts) != set(selections):
        raise ValueError("missing scored trace for selected gallery case")
    pairs = []
    for (v,m,p,r), left in best.items():
        left_rule, right_rule = (("mask10","mask01") if v == "A1" else ("budget0","budget"+str(budget_max)))
        if r != left_rule:
            continue
        right = best.get((v,m,p,right_rule))
        if right is None or rank(left)[:3] != rank(right)[:3]:
            raise ValueError("gallery is missing one matched half of a paired comparison")
        name = f"pair-{v}-{m}-p{p}.mp4"
        pair_movies(out / artifacts[short_key(left)], out / artifacts[short_key(right)],
                    out / name, [left_rule, right_rule])
        pairs.append(name)
    report = {
        "task_manifest_sha256": hashlib.sha256(Path(tasks_file).read_bytes()).hexdigest(),
        "selection": "lowest eligible geometry SHA; lowest preparation and action seeds",
        "a1_geometry": a1, "a2_switch_geometry": a2, "pairs": pairs,
        "records": [{"key": json.loads(i), "categories": selections[i], "directory": name}
                    for i,name in sorted(artifacts.items())],
        "failure_categories": {
            "-".join([v, m, reason]): failure.get((v,m,reason))
            for v,m in sorted({(t["variant"],t["method"]) for t in tasks})
            for reason in ("violation","safe_timeout","abstention")
        },
        "coverage_pngs": coverage_figures(tasks, out),
    }
    tmp = out / "gallery.tmp"
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, out/"gallery.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(gallery(args.tasks, args.output), sort_keys=True))
