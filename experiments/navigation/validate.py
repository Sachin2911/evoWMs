"""Read-only release checks for a rebuilt study or extracted portable results archive."""

from argparse import ArgumentParser
from base64 import b64decode
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import json
import re
import subprocess

import numpy as np
import pandas as pd

from . import trials
from .explorer import rows
from .ledger import receipts
from .preservation import summary
from .tables import CONDITIONS


def compare_records(df, panel):
    """Check trial identities and individual values even if a swap preserves the totals."""
    lookup = {}
    grid = panel["grid"]
    for name, items in panel["groups"].items():
        setting, rule = name.split("/")
        for q in items:
            key = (int(setting) if grid else setting, rule, q["case"], q["fit"])
            if not grid:
                key += (q["side"], q["placement"])
            assert key not in lookup
            lookup[key] = q
    assert len(df) == sum(len(q["results"]) for q in lookup.values())
    if grid:
        fields = [
            "budget",
            "condition",
            "case",
            "seed",
            "method",
            "safe",
            "violation",
            "abstain",
            "oracle",
            "cost",
            "steps",
        ]
    else:
        fields = [
            "mode",
            "rule",
            "case",
            "seed",
            "side",
            "placement",
            "method",
            "safe",
            "violation",
            "plan",
            "ticks",
            "hits",
            "clearance",
            "peak",
            "predicted_safe",
            "predicted_clearance",
            "predicted_peak",
        ]
    for r in df[fields].itertuples(index=False):
        if grid:
            q = lookup[r.budget, r.condition, r.case, r.seed]
            item = q["results"][r.method]
            assert q["oracle"] == (None if pd.isna(r.oracle) else r.oracle)
            assert item["abstain"] == r.abstain and item["hits"] == r.cost
            assert len(item["actions"]) == len(item["path"]) - 1 == r.steps
        else:
            q = lookup[r.mode, r.rule, r.case, r.seed, r.side, r.placement]
            assert q["results"][r.method] == r.plan
            item = q["plans"][str(r.plan)]
            assert (item["plan"], item["ticks"], item["hits"]) == (r.plan, r.ticks, r.hits)
            assert (item["clearance"], item["peak"]) == (r.clearance, r.peak)
            assert item["forecast"] == r.predicted_safe
            assert item["predictedClearance"] == r.predicted_clearance
            assert item["predictedPeak"] == r.predicted_peak
        assert (item["safe"], item["bad"]) == (r.safe, r.violation)


def table(root, key, n, seeds, cases, trials, panel, grid=False):
    path = root / (key + "-episodes.csv" + (".gz" if key == "confirmation" else ""))
    df = pd.read_csv(path)
    index = ["budget", "condition", "method"] if grid else ["mode", "rule", "method"]
    unit = ["case", "seed"] if grid else ["case", "seed", "side", "placement"]
    assert len(df) == n * trials and not df.duplicated(index + unit).any()
    assert panel["grid"] == grid
    compare_records(df, panel)
    assert df.seed.nunique() == seeds and df.case.nunique() == cases
    assert (df.safe == (df.goal & ~df.violation)).all()
    assert (df.timeout == (~df.goal & ~df.abstain)).all() if grid else (df.timeout == ~df.goal).all()
    assert (df.cost >= 0).all()
    summary = pd.read_csv(root / (key + "-summary.csv")).set_index(index).sort_index()
    assert len(summary) == n and (summary.observations == trials).all()
    assert (summary.seeds == seeds).all() and (summary.layouts == cases).all()
    metrics = ["safe", "goal", "timeout", "violation", "repair", "regression", "cost", "severity"]
    metrics += ["reward", "abstain"] if grid else ["false_safe", "predicted_safe", "ticks"]
    grouped = df.groupby(index)
    means = grouped[metrics].mean().sort_index()
    assert (grouped.size() == trials).all() and means.index.equals(summary.index)
    np.testing.assert_allclose(means.values, summary[metrics].values, rtol=1.0e-6, atol=1.0e-9)
    reference = summary.xs("base", level="method")["safe"]
    baseline = reference.reindex(means.index.droplevel("method")).to_numpy()
    delta = means.repair - means.regression
    if not grid:
        delta += grouped.recovered_timeout.mean().sort_index()
        bounds = pd.read_csv(root / (key + "-bounds.csv")).set_index(index).sort_index()
        assert bounds.index.equals(summary.index)
        assert (bounds.meets == ((bounds.goal_lower >= 0.9) & (bounds.violation_upper <= 0.1))).all()
        assert (df.false_safe == (df.predicted_safe & df.violation)).all()
        risks = pd.read_csv(root / (key + "-breaches.csv")).set_index(index).sort_index()
        assert risks.index.equals(summary.index)
        assert (risks.breaches == grouped.violation.sum()).all()
        assert (risks.false_safe <= risks.breaches).all()
        assert (risks.affected_layouts <= cases).all()
        check_bands(root, key)
    np.testing.assert_allclose(means.safe.to_numpy() - baseline, delta.to_numpy(), atol=1.0e-10)
    print(key, n, "conditions", len(df), "paired outcomes", flush=True)
    return set(df.case)


def check_bands(root, key):
    paired = pd.read_csv(root / (key + "-paired.csv"))
    paired = paired[
        paired.method.str.startswith(("pool-", "online-")) & (paired.method != paired.comparator)
    ]
    zero = pd.read_csv(root / (key + "-vs-zero.csv")).assign(comparator="cma-6-256")
    index = ["mode", "rule", "method", "comparator"]
    expected = pd.concat([paired, zero], ignore_index=True).set_index(index).sort_index()
    assert expected.index.is_unique and len(paired) == 144 and len(zero) == 180
    bands = pd.read_csv(root / (key + "-simultaneous.csv")).set_index(index).sort_index()
    assert bands.index.equals(expected.index)
    for field in ["safe", "safe_lo", "safe_hi"]:
        np.testing.assert_allclose(bands[field], expected[field], atol=1.0e-9)
    assert (bands.groupby("family").radius.nunique() == 1).all()
    assert (bands.radius >= 0).all()
    np.testing.assert_allclose(bands.simultaneous_hi - bands.safe, bands.radius, atol=1e-9)
    np.testing.assert_allclose(bands.safe - bands.simultaneous_lo, bands.radius, atol=1e-9)
    overlap = pd.read_csv(root / (key + "-search-overlap.csv"))
    assert len(overlap) == 48
    assert not overlap.duplicated(["mode", "rule", "dimensions", "proposals"]).any()
    assert (
        overlap[["cma_only_safe", "random_only_safe", "both_breached", "both_safe"]].sum(axis=1)
        == overlap.trials
    ).all()
    shared = overlap[overlap.proposals == 16]
    assert len(shared) == 12 and (shared.same_plan == shared.trials).all()
    search = pd.read_csv(root / (key + "-paired.csv")).set_index(index)
    means = pd.read_csv(root / (key + "-summary.csv")).set_index(index[:3])
    for r in overlap.itertuples():
        names = [f"{kind}-{r.dimensions}-{r.proposals}" for kind in ("cma", "random")]
        assert r.discordant_layouts <= r.cma_only_safe + r.random_only_safe
        for name, unique in zip(names, (r.cma_only_safe, r.random_only_safe), strict=True):
            counts = means.loc[r.mode, r.rule, name]
            assert counts.observations == r.trials
            assert round(counts.safe * r.trials) == r.both_safe + unique
        if r.dimensions == 6:
            prior = search.loc[(r.mode, r.rule, *names)]
            np.testing.assert_allclose(
                [r.safe, r.safe_lo, r.safe_hi],
                prior[["safe", "safe_lo", "safe_hi"]].to_numpy(float),
                atol=1e-9,
            )


def check_margin_ablation(root):
    records = pd.read_csv(root / "margin-episodes.csv.gz")
    assert (
        len(records) == 24000
        and not records.duplicated(["mode", "seed", "case", "side", "placement", "method"]).any()
    )
    assert (records.violation == (records.forecast_crossing | records.missed_entry)).all()
    assert not (records.missed_entry & records.forecast_crossing).any()
    assert (records.safe == (records.goal & ~records.violation)).all()
    keys = ["mode", "method"]
    counts = pd.read_csv(root / "margin-ablation.csv").set_index(keys).sort_index()
    assert len(counts) == 12 and (counts.trials == 2000).all()
    grouped = records.groupby(keys)
    for name in ["missed_entry", "forecast_crossing", "severe", "fallback", "violation"]:
        assert (grouped[name].sum() == counts[name if name != "violation" else "breaches"]).all()
    ref = pd.read_csv(root / "confirmation-breaches.csv")
    ref = ref[(ref.rule == "speed") & ref.method.isin(["guarded", "constrained"])].set_index(keys)
    assert (counts.loc[ref.index].breaches == ref.breaches).all()


def charges(root):
    workers = receipts(root)
    print(workers.provider_usd.count(), "of", len(workers), "charges reported")


def recordings(folder):
    import imageio_ffmpeg
    from PIL import Image
    from .overview import chapter_name

    clips = json.loads((folder / "index.json").read_text())
    chapters = json.loads((folder / "chapters.json").read_text())
    narration = json.loads((folder / "narration.json").read_text())
    header = subprocess.check_output(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-i",
            str(folder / "overview.mp4"),
            "-f",
            "ffmetadata",
            "-",
        ],
        text=True,
    )
    markers = header.split("[CHAPTER]\n")[1:]
    total = 0
    for row, script, marker in zip(chapters["chapters"], narration["chapters"], markers, strict=True):
        marker = dict(line.split("=", 1) for line in marker.splitlines())
        assert marker["title"] == chapter_name(row["title"])
        assert marker["TIMEBASE"] == "1/1000"
        assert all(row[k] == script[k] for k in ("title", "note"))
        assert row["source"] == ("figure" if script["source"] in narration["cards"] else script["source"])
        assert total == row["start_frame"] and row["frames"] > 0
        assert abs(int(marker["START"]) - 1000 * total / chapters["fps"]) <= 0.5
        total += row["frames"]
        assert abs(int(marker["END"]) - 1000 * total / chapters["fps"]) <= 0.5
    assert len({c["name"] for c in clips}) == len(clips)
    assert all(c["frames"] == len(c["source_indices"]) for c in clips)
    assert set(c["name"] for c in clips) | {"overview"} == {f.stem for f in folder.glob("*.mp4")}
    assert all(
        c["source"] == "figure" or (folder / (c["source"] + ".mp4")).exists()
        for c in chapters["chapters"]
    )
    for camera, width in (("minigrid", 760), ("pointmaze", 608)):
        with Image.open(folder / f"native-{camera}.png") as picture:
            assert picture.size == (width, width) and np.asarray(picture.convert("RGB")).std() > 2
    for clip in clips + [dict(name="overview", frames=total, fps=chapters["fps"])]:
        name = clip["name"]
        movie = imageio_ffmpeg.read_frames(str(folder / (name + ".mp4")))
        header = next(movie)
        assert header["fps"] == clip["fps"]
        assert sum(1 for _ in movie) == clip["frames"], name
        with Image.open(folder / (name + ".png")) as picture:
            assert picture.size == header["size"]
            picture.verify()
    print(len(clips), "paired or magnified recordings and", total, "overview frames")


def validate(output):
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    checks = output / "SHA256SUMS"
    if checks.is_file():
        for line in checks.read_text().splitlines():
            digest, name = line.split("  ", 1)
            p = (output / name).resolve()
            assert p.is_relative_to(output.resolve()) and sha256(p.read_bytes()).hexdigest() == digest
    root = output / "analysis"
    records = trials.unpack((output / "trials.html").read_text())
    grid = table(root, "grid", 60, 5, 100, 500, records["grid"], True)
    point = table(root, "point", 300, 5, 40, 800, records["point"])
    follow = table(root, "confirmation", 306, 5, 100, 2000, records["confirmation"])
    penalty = table(root, "penalty", 108, 5, 100, 500, records["penalty"], True)
    assert point < grid and len(grid | follow | penalty) == 300
    pd.testing.assert_frame_equal(
        summary(root),
        pd.read_csv(
            root / "preservation.csv",
            dtype={"setting": str, "changed_plan": "Int64", "rerouted": "Int64"},
        ),
    )
    check_margin_ablation(root)
    charges(root)
    text = (output / "index.html").read_text()
    block = re.search(r'<script type="application/json" id="source">(.*?)</script>', text, re.S)
    data = json.loads(block.group(1))
    assert len(data["scores"]) == 774 and data["scores"] == list(rows(root))
    assert data["conditions"] == CONDITIONS
    assert data["trials"]
    assert trials.verify(records, data["scores"]) == 936000
    chapters = json.loads((output / "media" / "chapters.json").read_text())
    for item, stored in zip(data["film"]["chapters"], chapters["chapters"], strict=True):
        assert item["note"] == stored["note"]
        assert item["start"] == stored["start_frame"] / chapters["fps"]
    for part, f in [("movie", "overview.mp4"), ("poster", "overview.png")]:
        assert b64decode(data["film"][part], validate=True) == (output / "media" / f).read_bytes()
    recordings(output / "media")
    with ZipFile(output / "report" / "navigation_source.zip") as z:
        assert z.testzip() is None
        assert all(Path(name).name == name for name in z.namelist())
        assert "report.tex" in z.namelist()
    assert (output / "report" / "report.pdf").read_bytes().startswith(b"%PDF")
    print("Verified the report, sources, job receipts, split separation and viewer payload.")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("directory", type=Path)
    validate(p.parse_args().directory)
