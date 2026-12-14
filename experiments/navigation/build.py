"""Replay the evidence audit and rebuild the deliverables without simulator access."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from . import (
    appendix,
    audit,
    bundle,
    capture_audit,
    comparisons,
    explorer,
    extended,
    ledger,
    margin_audit,
    penalty_audit,
    preservation,
    replication,
    risk,
    signals,
    trials,
)
from .overview import make as overview


def verify_inventory(root):
    """Verify only the paths explicitly listed in a downloaded release."""
    index = root / "sha256.json"
    if index.is_file():
        for name, checksum in json.loads(index.read_text()).items():
            path = (root / name).resolve()
            if not path.is_relative_to(root) or sha256(path.read_bytes()).hexdigest() != checksum:
                raise ValueError("mismatched release member " + name)


def groups(root):
    grid, points = [], []
    for p in sorted(root.glob("evowms-*")):
        (grid if (p / "grid-lock.json.gz").exists() else points).append(p)
    if len(grid) != 1 or not points:
        raise ValueError("Select the study directory containing the collected worker folders")
    extra = [sorted((root / sub).glob("evowms-*")) for sub in ("pilots", "supplement", "confirmation")]
    return grid[0], points, *extra


def module(name, *args):
    subprocess.run([sys.executable, "-m", "experiments.navigation." + name, *map(str, args)], check=True)


def make_report(archive, output, tex):
    """Compile in an isolated build directory, bundling only local source files."""
    tex.mkdir(exist_ok=True, parents=True)
    out = output / "report"
    out.mkdir(exist_ok=True, parents=True)
    module("tables", output / "analysis", tex)
    appendix.make(output / "analysis", tex)
    # Numerical chapters are part of the private report source archive. The
    # public branch contains the implementation and table templates.
    sources = archive / "report" / "navigation_source.zip"
    if not (tex / "findings.tex").exists() and sources.is_file():
        with ZipFile(sources) as origin:
            for name in origin.namelist():
                if Path(name).name != name or not name.endswith(".tex"):
                    continue
                if not (tex / name).exists():
                    (tex / name).write_bytes(origin.read(name))
    if not (tex / "findings.tex").is_file():
        raise ValueError("Report requires the archived study chapters or the local report sources")
    for name in (
        "grid-repair",
        "grid-preserved",
        "grid-budget",
        "grid-refusal",
        "grid-rescale",
        "broad-0-speed-repair",
        "broad-0-speed-corner",
        "broad-0-margin-clearance",
        "native-grid-detour",
        "native-point-braking",
    ):
        shutil.copyfile(output / "media" / (name + ".png"), tex / (name + ".png"))
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for k in range(2):
            run = subprocess.run(
                [
                    "pdflatex",
                    "-halt-on-error",
                    "-no-shell-escape",
                    "-interaction=nonstopmode",
                    "-recorder",
                    "-output-directory=" + tmp,
                    "report.tex",
                ],
                cwd=tex,
                capture_output=True,
                text=True,
                errors="replace",
            )
            if run.returncode:
                raise ValueError(run.stdout[-2400:])
        failures = [
            line for line in run.stdout.splitlines() if "Overfull" in line or "LaTeX Warning:" in line
        ]
        if failures:
            raise ValueError(failures)
        files = set()
        for entry in (work / "report.fls").read_text().splitlines():
            if not entry.startswith("INPUT "):
                continue
            path = (tex / entry[6:]).resolve()
            if path.parent == tex.resolve() and path.suffix in (".tex", ".png", ".pdf"):
                files.add(path)
        assert tex.resolve() / "report.tex" in files
        with ZipFile(out / "navigation_source.zip", "w", compression=ZIP_DEFLATED) as z:
            for path in sorted(files):
                z.write(path, path.name)
        shutil.copyfile(work / "report.pdf", tex / "report.pdf")
        shutil.copyfile(work / "report.pdf", out / "report.pdf")
        print("Compiled", out / "report.pdf", "from", len(files), "local source files")


def build(archive, output, tex, skip_media=False):
    if not __debug__:
        raise ValueError("Assertions are required for the evidence audit")
    if output.is_relative_to(archive) or tex.is_relative_to(archive):
        raise ValueError("Use a separate output directory to preserve the source release")
    verify_inventory(archive)
    grid, primary, pilots, extra, follow = groups(archive)
    if not extra or not follow:
        raise ValueError("Use the complete study release for the independent-panel audit")
    fits = sorted(p for group in primary for p in group.glob("*-[0-9]"))
    analysis = output / "analysis"
    tex.mkdir(exist_ok=True, parents=True)
    audit.export(grid, fits, analysis)
    extended.main(analysis, primary, extra)
    signals.main(extra, analysis)
    (penalty,) = (archive / "penalty").glob("evowms-*")
    (capture,) = (p.parent for p in (archive / "rendering").glob("evowms-*/captures.json.gz"))
    (scenes,) = (p.parent for p in (archive / "rendering").glob("evowms-*/scenes.json.gz"))
    ledger.main(grid, primary, extra, pilots, analysis, follow, [penalty], [capture, scenes])
    (first_fit,) = (archive / "confirmation").glob("evowms-*/broad-0")
    penalty_audit.run(grid, penalty, first_fit, analysis)
    statement = archive / "analysis" / "provider.csv"
    if statement.is_file():
        shutil.copyfile(statement, analysis / "provider.csv")
    replication.collect(grid, primary, follow, analysis, False)
    margin_audit.run(follow, analysis)
    capture_audit.run(grid, first_fit, capture, analysis)
    capture_audit.scenes(grid, next(p for p in fits if p.name == "broad-0"), scenes, analysis)
    for prefix in ("point", "confirmation"):
        comparisons.run(analysis, prefix)
        risk.run(analysis, prefix)
    preservation.run(analysis)
    module("plots", analysis, tex, *fits, "--grid", grid, "--capture", capture)
    if skip_media:
        shutil.copytree(archive / "media", output / "media", dirs_exist_ok=True)
    else:
        module(
            "media",
            output / "media",
            grid,
            *[next(p for p in fits if p.name == m + "-0") for m in ("broad", "gap", "sim")],
            capture,
            penalty,
            scenes,
        )
        shutil.copyfile(archive / "media" / "narration.json", output / "media" / "narration.json")
        overview(output / "media", analysis, tex)
    trials.build(archive, analysis, output / "trials.html")
    explorer.build(analysis, output / "index.html")
    make_report(archive, output, tex)
    bundle.make(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--tex", type=Path)
    cli.add_argument("--reuse-media", action="store_true")
    args = cli.parse_args()
    build(
        args.archive.resolve(),
        args.output.resolve(),
        (args.tex or args.output / "tex").resolve(),
        args.reuse_media,
    )
