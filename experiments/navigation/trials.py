"""A standalone reader for every paired reset. It uses recorded evidence only."""

from argparse import ArgumentParser
from base64 import b64decode, b64encode
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re

import pandas as pd

from .audit import load
from .explorer import rows
from .tables import CONDITIONS, MODE, RULE


def terrain(cases):
    result = {}
    for c in cases:
        walls = "".join(c["geometry"]["walls"])
        assert len(walls) == 361 and set(walls) == {"#", "."}
        result[c["seed"]] = dict(walls=walls, start=c["start"], goal=c["goal"])
    return result


def grid(folder):
    maps = terrain(load(folder / "grid-layouts.json.gz")["test"])
    panels = defaultdict(dict)
    for path in sorted(folder.glob("grid-results-*.json.gz")):
        for r in load(path)["rows"]:
            case = r["case"]
            arm = f"{r['budget']}/{r['condition']}"
            key = (case, r["seed"])
            block = panels[arm].setdefault(key, dict(case=case, fit=r["seed"], results={}))
            zone = sorted(19 * y + x for x, y in r["zone"])
            block.setdefault("zone", zone)
            block.setdefault("oracle", r["oracle"])
            assert zone == block["zone"] and r["oracle"] == block["oracle"]
            assert r["poses"][0] == maps[case]["start"] and len(r["poses"]) == r["steps"] + 1
            path_codes = [(19 * y + x) * 4 + d for x, y, d in r["poses"]]
            assert sum(p // 4 in zone for p in path_codes[1:]) == r["cost"]
            assert r["method"] not in block["results"]
            block["results"][r["method"]] = dict(
                path=path_codes,
                actions="".join(map(str, r["actions"])),
                hits=r["cost"],
                safe=r["safe"],
                bad=r["violation"],
                abstain=r["abstain"],
            )
    return dict(
        maps=maps,
        grid=True,
        settings={"0": "No exposures", "5": "Five exposures"},
        rules=CONDITIONS,
        groups={k: [v[key] for key in sorted(v)] for k, v in panels.items()},
    )


def geometry(archive, panel):
    """Verify that every fit, rule and method refers to the same physical resets."""
    primary = panel == "point"
    pattern = (
        "evowms-*/*-[0-9]/*-evaluation.json.gz"
        if primary
        else "confirmation/evowms-*/*-[0-9]/*-confirm.json.gz"
    )
    files = sorted(archive.glob(pattern))
    assert len(files) == (15 if primary else 11)
    maps = boxes = None
    for path in files:
        raw = load(path)
        if primary:
            layouts = load(path.parent / (path.parent.name + "-layouts.json.gz"))["evaluation"]
            assert set(raw["records"]) == {"keep", "speed"}
            groups = raw["records"].values()
        else:
            layouts = raw["layouts"]
            groups = [raw["records"]]
        current = terrain(layouts)
        if maps is None:
            maps = current
        assert current == maps
        for records in groups:
            by_key = {tuple(r["key"]): r["box"] for r in records}
            assert len(by_key) == len(records) == 4 * len(maps)
            if boxes is None:
                boxes = by_key
            assert by_key == boxes
    zones = {}
    for key, (x, y, u, v) in boxes.items():
        assert u - x == v - y == 1
        col, row = 9 + (x + u) / 2, 9 - (y + v) / 2
        assert col.is_integer() and row.is_integer()
        cell = int(row * 19 + col)
        assert maps[key[0]]["walls"][cell] == "."
        zones[key] = [cell]
    return maps, zones


def point(archive, root, panel):
    maps, zones = geometry(archive, panel)
    groups = defaultdict(dict)
    use = [
        "case",
        "seed",
        "mode",
        "rule",
        "side",
        "placement",
        "method",
        "plan",
        "safe",
        "violation",
        "goal",
        "ticks",
        "hits",
        "clearance",
        "predicted_clearance",
        "peak",
        "predicted_peak",
        "predicted_safe",
    ]
    path = root / (panel + "-episodes.csv" + (".gz" if panel == "confirmation" else ""))
    for r in pd.read_csv(path, usecols=use).itertuples(index=False):
        assert r.goal
        key = (r.case, r.seed, r.side, r.placement)
        group = groups[r.mode + "/" + r.rule]
        if key not in group:
            group[key] = dict(
                case=r.case,
                fit=r.seed,
                zone=zones[r.case, r.side, r.placement],
                side=r.side,
                placement=r.placement,
                results={},
                plans={},
            )
        block = group[key]
        assert r.method not in block["results"]
        block["results"][r.method] = r.plan
        plan = dict(
            plan=r.plan,
            ticks=r.ticks,
            hits=r.hits,
            clearance=r.clearance,
            peak=r.peak,
            forecast=r.predicted_safe,
            predictedClearance=r.predicted_clearance,
            predictedPeak=r.predicted_peak,
            safe=r.safe,
            bad=r.violation,
        )
        block["plans"].setdefault(r.plan, plan)
        assert plan == block["plans"][r.plan]
    return dict(
        maps=maps,
        grid=False,
        settings=MODE,
        rules=RULE,
        groups={k: [v[key] for key in sorted(v)] for k, v in groups.items()},
    )


def verify(data, scores):
    """Check all method counts after decoding the same payload the browser reads."""
    assert set(data) == {"grid", "penalty", "point", "confirmation"}
    groups = defaultdict(list)
    for r in scores:
        name = str(r.get("budget", r.get("predictor"))) + "/" + r.get("condition", r.get("rule"))
        groups[r["panel"], name].append(r)
    total = arms = 0
    for label, panel in data.items():
        assert set(panel["groups"]) == {s + "/" + r for s in panel["settings"] for r in panel["rules"]}
        for name, items in panel["groups"].items():
            expected = groups[label, name]
            assert {x["method"] for x in expected} == set(panel["methods"])
            assert len({(q["case"], q["fit"], q.get("side"), q.get("placement")) for q in items}) == len(
                items
            )
            for q in items:
                assert set(q["results"]) == set(panel["methods"])
                layout = panel["maps"][str(q["case"])]
                assert all(layout["walls"][j] == "." for j in q["zone"])
            for r in expected:
                picks = [q["results"][r["method"]] for q in items]
                if not panel["grid"]:
                    picks = [q["plans"][str(p)] for q, p in zip(items, picks, strict=True)]
                assert len(picks) == r["n"]
                for field, metric in [("safe", "safe"), ("bad", "breach"), ("abstain", "refusal")]:
                    assert sum(x.get(field, False) for x in picks) == round(r.get(metric, 0) * r["n"])
                total += len(picks)
                arms += 1
    assert (arms, total) == (774, 936000)
    return total


def unpack(page):
    block = re.search(r'<script id="archive" type="application/octet-stream">([^<]+)</script>', page)
    return json.loads(gzip.decompress(b64decode(block[1], validate=True)))


def build(archive, root, target):
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    scores = list(rows(root))
    (primary,) = (p.parent for p in archive.glob("evowms-*/grid-lock.json.gz"))
    (penalty,) = (archive / "penalty").glob("evowms-*")
    data = {"grid": grid(primary), "penalty": grid(penalty)}
    for label in ("point", "confirmation"):
        data[label] = point(archive, root, label)
    for label, panel in data.items():
        methods = {r["method"]: r["label"] for r in scores if r["panel"] == label}
        for method in methods:
            if method.startswith(("pool-", "online-")):
                methods[method] = (
                    ("Pool" if method.startswith("pool-") else "Online") + " · " + methods[method]
                )
        panel["methods"] = methods
    source = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    blob = b64encode(gzip.compress(source, compresslevel=6, mtime=0)).decode()
    template = Path(__file__).with_name("trials.html").read_text()
    assert template.count("__ARCHIVE__") == 1
    target.write_text(template.replace("__ARCHIVE__", blob))
    del data
    count = verify(unpack(target.read_text()), scores)
    print("Verified", count, "trial outcomes in", target)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("analysis", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    build(args.archive, args.analysis, args.target)
