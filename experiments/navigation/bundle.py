"""Build a portable download of the paper, tables, recordings and offline viewer."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from tempfile import TemporaryDirectory

INTRO = """# FourRooms and PointMaze

Open index.html in a browser to explore the results and play the captioned film offline.
Select a row to inspect the exact number of repairs, violations and regressions.
Open trials.html to compare methods on any paired reset, replay FourRooms and inspect
the recorded PointMaze boundary measurements. Keep both HTML files together for links.
The primary and follow-up panels have independent sets of layouts.

- report/report.pdf covers the design, results, limitations and full comparison tables.
- report/navigation_source.zip contains all local inputs for two passes of pdfLaTeX.
- media/README.md is the recording gallery with links to the MP4 and PNG files.
- analysis/runpod.csv maps the original jobs to commands, commits and worker IDs.
- analysis/grid-episodes.csv and analysis/point-episodes.csv contain all primary evaluations.
- analysis/confirmation-episodes.csv.gz contains the separate evaluation on 100 new layouts.
- analysis/margin-ablation.csv shows the post hoc effect of removing each margin.
- analysis/penalty-episodes.csv contains the separate FourRooms penalty study.
- analysis/preservation.csv reports exact changes to initially safe trips.
- analysis/provider.csv gives the last reported per-worker charges and shutdown states.
- analysis/*-bounds.csv and analysis/*-targets.csv give the conservative evidence screens.
- analysis/*-breaches.csv and analysis/*-by-layout.csv locate failures and quantify severity.
- Use SHA256SUMS to check for accidental changes after extraction.

The full private dataset adds worker manifests, model weights, candidate pools,
raw measurements, action tapes and test logs. The project branch includes the
analysis code and instructions for replaying the audit.

[Experiment code](https://github.com/Sachin2911/evoWMs/tree/experiments/frozen-navigation/experiments/navigation)
"""


def make(root: Path):
    """Package only complete results, leaving large raw bundles in the private release."""
    required = [
        "index.html",
        "trials.html",
        "report/report.pdf",
        "report/navigation_source.zip",
        "media/overview.mp4",
        "media/overview.png",
        "media/README.md",
        "media/index.json",
        "media/chapters.json",
        "media/narration.json",
        "analysis/grid-episodes.csv",
        "analysis/point-episodes.csv",
        "analysis/confirmation-episodes.csv.gz",
        "analysis/margin-ablation.csv",
        "analysis/penalty-episodes.csv",
        "analysis/preservation.csv",
        "analysis/runpod.csv",
    ]
    if any(not (root / f).is_file() for f in required):
        raise ValueError("Expected a completed navigation study")
    names = [Path("index.html"), Path("trials.html")]
    for part, formats in [
        ("media", {".md", ".mp4", ".png", ".json"}),
        ("analysis", {".csv", ".gz"}),
        ("report", {".zip", ".pdf"}),
    ]:
        for path in sorted((root / part).iterdir()):
            if path.is_symlink() or not path.is_file() or path.suffix not in formats:
                raise ValueError(f"Unexpected file in {part} directory")
            names.append(path.relative_to(root))
    dest = root / "navigation_results.zip"
    with TemporaryDirectory(dir=root) as tmp:
        temp = Path(tmp) / dest.name
        checks = {"README.md": sha256(INTRO.encode()).hexdigest()}
        with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            archive.writestr("README.md", INTRO)
            for name in names:
                key = name.as_posix()
                path = root / name
                checks[key] = sha256(path.read_bytes()).hexdigest()
                archive.write(path, key)
            archive.writestr(
                "SHA256SUMS", "".join(f"{digest}  {key}\n" for key, digest in checks.items())
            )
        with ZipFile(temp) as check:
            assert check.testzip() is None
            for key, digest in checks.items():
                if sha256(check.read(key)).hexdigest() != digest:
                    raise ValueError("Archive verification failed for " + key)
        temp.replace(dest)
    print(
        "Verified portable archive",
        dest,
        len(checks),
        "members plus checksum list",
        dest.stat().st_size,
        "bytes",
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    make(parser.parse_args().root)
