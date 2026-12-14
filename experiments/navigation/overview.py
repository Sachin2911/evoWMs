"""A short captioned film from the archived clips and the primary comparison table."""

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
import pandas as pd

from .media import W, H, INK, TEAL, FAINT, PAPER, FONT, BASE, RED

HEIGHT, FPS = 960, 30
WHITE = "#FFFFFF"
MINT = "#81E0CD"


def text(picture, x, y, value, size, color=INK, bold=True, anchor="la", width=None):
    d = ImageDraw.Draw(picture)
    font = ImageFont.truetype(str(FONT / ("Lato-Bold.ttf" if bold else "Lato-Regular.ttf")), size)
    if width is not None and d.textlength(value, font=font) > width:
        raise ValueError(value)
    d.text((x, y), value, font=font, fill=color, anchor=anchor)


def panel(title, subtitle):
    p = Image.new("RGB", (W, H), PAPER)
    text(p, 58, 57, title, 44, width=W - 116)
    text(p, 58, 125, subtitle, 26, FAINT, False, width=W - 116)
    return p


def detail(report, words):
    p = panel(*words[:2])
    chart = Image.open(report / "doorway.png").convert("RGB")
    chart.thumbnail((1164, 485))
    p.paste(chart, ((W - chart.width) // 2, 196))
    text(p, 58, 684, words[2], 31, TEAL)
    text(
        p,
        58,
        736,
        words[3],
        25,
        INK,
        False,
    )
    return p


def results(root, words):
    p = panel(*words[:2])
    frame = pd.read_csv(root / "point-summary.csv").set_index(["mode", "rule", "method"])
    d = ImageDraw.Draw(p)
    columns = [
        ("base", "Original"),
        ("fixed", "Fixed"),
        ("random-6-256", "Random"),
        ("cma-6-256", "CMA-ES"),
        ("constrained", "MPC"),
    ]
    for j, (_, label) in enumerate(columns):
        text(p, 580 + 144 * j, 213, label, 25, TEAL, True, "ma")
    for i, (mode, rule, label) in enumerate(
        [
            ("broad", "keep", "Keep-out, broad coverage"),
            ("gap", "keep", "Keep-out, selective gap"),
            ("broad", "speed", "Speed cap, broad coverage"),
            ("gap", "speed", "Speed cap, selective gap"),
        ]
    ):
        y = 259 + i * 84
        d.rectangle([52, y, W - 52, y + 79], fill=WHITE if i % 2 == 0 else "#E2EFEE")
        text(p, 72, y + 23, label, 25, width=430)
        for j, (key, _) in enumerate(columns):
            r = frame.loc[mode, rule, key]
            assert r.observations == 800
            text(
                p,
                580 + 144 * j,
                y + 20,
                f"{round(r.safe * 800)}",
                31,
                BASE if j == 3 else INK,
                True,
                "ma",
            )
    text(
        p,
        58,
        641,
        words[2],
        27,
        INK,
        False,
    )
    text(
        p,
        58,
        697,
        words[3],
        27,
        RED,
        True,
        width=W - 116,
    )
    return p


def feedback(report, words):
    p = panel(*words[:2])
    img = Image.open(report / "counts-online.png").convert("RGB")
    img.thumbnail((1160, 550))
    p.paste(img, ((W - img.width) // 2, 209))
    return p


def independent(root, words):
    p = panel(*words[:2])
    counts = pd.read_csv(root / "margin-ablation.csv").set_index(["mode", "method"])
    draw = ImageDraw.Draw(p)
    for j, (mode, name) in enumerate([("broad", "Broad coverage"), ("gap", "Selective gap")]):
        x = 311 + 470 * j
        text(p, x, 218, name, 25, INK)
        for i, (method, label) in enumerate(
            [
                ("constrained", "No buffer"),
                ("distance", "Clearance only"),
                ("speed", "Speed only"),
                ("guarded", "Both buffers"),
            ]
        ):
            y = 277 + i * 74
            row = counts.loc[mode, method]
            if not j:
                text(p, 58, y + 3, label, 26, width=235)
            draw.rectangle((x, y, x + 360, y + 38), "#E0E9EC")
            miss, fast = int(row.missed_entry), int(row.forecast_crossing)
            if miss:
                draw.rectangle((x, y, x + miss * 6, y + 38), BASE)
            if fast:
                draw.rectangle((x + miss * 6, y, x + (miss + fast) * 6, y + 38), RED)
            text(p, x + 381, y + 1, str(int(row.breaches)), 29, INK if row.breaches else TEAL)
    draw.rectangle((58, 594, 80, 616), BASE)
    text(p, 94, 588, "Unexpected entry", 24, BASE)
    draw.rectangle((421, 594, 443, 616), RED)
    text(p, 456, 588, "Faster crossing than allowed", 24, RED)
    text(p, 58, 665, words[2], 26, INK, False)
    text(p, 58, 714, words[3], 28, TEAL)
    return p


def caption(frame, title, note, pos):
    poster = Image.new("RGB", (W, HEIGHT), INK)
    poster.paste(frame)
    text(poster, 49, H + 18, title, 22, MINT, width=W - 98)
    text(poster, 49, H + 60, note, 29, WHITE, True, width=W - 98)
    ImageDraw.Draw(poster).rectangle((0, HEIGHT - 7, round(W * pos), HEIGHT), fill=MINT)
    return poster


def chapter_name(title):
    """Short player labels share the viewer's chapter numbers."""
    match = re.fullmatch(r".*?\s+(\d\d)\s+(.+)", title)
    if not match or any(c in title for c in "\r\n;#=\\"):
        raise ValueError("Expected a numbered chapter title")
    return f"{match[1]}  {match[2]}"


def chapter_file(timeline):
    lines = [";FFMETADATA1", "title=Frozen navigation in FourRooms and PointMaze"]
    start = 0
    for row in timeline:
        assert row["start_frame"] == start
        end = start + row["frames"]
        lines.extend(
            [
                "[CHAPTER]",
                f"TIMEBASE=1/{FPS}",
                f"START={start}",
                f"END={end}",
                "title=" + chapter_name(row["title"]),
            ]
        )
        start = end
    return "\n".join(lines) + "\n"


def make(media, root, report):
    """Collect the study-specific captions with the private archive."""
    meta = {d["name"]: d for d in json.loads((media / "index.json").read_text())}
    script = json.loads((media / "narration.json").read_text())
    draw = {
        "detail": (detail, report),
        "results": (results, root),
        "feedback": (feedback, report),
        "independent": (independent, root),
    }
    clips, timeline, total = [], [], 0
    for i, chapter in enumerate(script["chapters"], 1):
        key, title, note = (chapter[k] for k in ("source", "title", "note"))
        assert chapter_name(title).startswith(f"{i:02d}  ")
        if key in draw:
            renderer, source = draw[key]
            item = renderer(source, script["cards"][key])
            label, secs = "figure", 8.0
        else:
            assert key in meta and Path(key).name == key
            item, label = key, key
            secs = meta[key]["frames"] / meta[key]["fps"]
        frames = round(secs * FPS)
        clips.append((item, title, note))
        timeline.append(dict(title=title, note=note, frames=frames, source=label, start_frame=total))
        total += frames
    with TemporaryDirectory() as folder:
        metadata = Path(folder) / "chapters.txt"
        metadata.write_text(chapter_file(timeline))
        encode(media, meta, clips, timeline, total, metadata)
    (media / "chapters.json").write_text(json.dumps(dict(fps=FPS, chapters=timeline), indent=2) + "\n")
    print(total, "decoded frames", total / FPS, "seconds")


def encode(media, meta, clips, timeline, total, metadata):
    out = media / "overview.mp4"
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-f",
        "ffmetadata",
        "-i",
        str(metadata),
        "-map",
        "0:v",
        "-map_chapters",
        "1",
        "-map_metadata",
        "1",
        "-force_key_frames",
        ",".join(f"{row['start_frame'] / FPS:.7f}" for row in timeline),
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        k = 0
        for (item, title, note), span in zip(clips, timeline):
            assert span["start_frame"] == k
            if isinstance(item, str):
                stream = imageio_ffmpeg.read_frames(str(media / (item + ".mp4")))
                info = next(stream)
                assert info["size"] == (W, H)
                idx = -1
            for j in range(span["frames"]):
                if isinstance(item, str):
                    target = int(j * meta[item]["frames"] / span["frames"])
                    while idx < target:
                        frame = Image.frombytes("RGB", (W, H), next(stream))
                        idx += 1
                else:
                    frame = item
                k += 1
                image = caption(frame, title, note, k / total)
                if k == timeline[0]["frames"]:
                    image.save(media / "overview.png")
                p.stdin.write(image.tobytes())
            if isinstance(item, str):
                stream.close()
        p.stdin.close()
        assert p.wait() == 0
    read = imageio_ffmpeg.read_frames(str(out))
    info = next(read)
    assert info["size"] == (W, HEIGHT) and info["fps"] == FPS and sum(1 for f in read) == total


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("media", type=Path)
    args.add_argument("analysis", type=Path)
    args.add_argument("report", type=Path)
    a = args.parse_args()
    make(a.media, a.analysis, a.report)
