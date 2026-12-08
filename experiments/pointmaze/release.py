"""Publish explicit PointMaze file inventories and retrieve revision-pinned copies."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

PROJECT = "evowms-pointmaze-b"
MARKER = "pointmaze-project.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encoded(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(encoded(data))
    os.replace(f.name, path)


def relative(name):
    p = PurePosixPath(name)
    if (p.is_absolute() or not p.parts or str(p) != name or
            any(i.startswith(".") for i in p.parts) or "\\" in name):
        raise ValueError(f"Invalid archive path {name!r}")
    return p


def pack(root, paths, archive):
    rows = []
    with tarfile.open(archive, "w") as tar:
        for name in sorted(paths):
            p = root / relative(name)
            if not p.is_file() or not p.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Missing or external release source {name}")
            size = p.stat().st_size
            info = tarfile.TarInfo(name)
            info.size = size
            with p.open("rb") as f:
                tar.addfile(info, f)
            rows.append(dict(path=name, bytes=size, sha256=digest(p)))
    # Cross-check the bytes actually archived before uploading a snapshot.
    with tarfile.open(archive, "r:") as tar:
        for row in rows:
            with tar.extractfile(row["path"]) as archived:
                if hashlib.file_digest(archived, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError(f"Source changed while packing {row['path']}")
    return rows


def unpack(archive, rows, folder):
    if folder.is_symlink() or (folder.exists() and any(folder.iterdir())):
        raise ValueError("Extraction requires an empty destination")
    folder.mkdir(parents=True, exist_ok=True)
    expected = {r["path"]: r for r in rows}
    if not expected or len(expected) != len(rows):
        raise ValueError("Invalid file inventory")
    with tarfile.open(archive, "r:") as tar:
        for item in tar:
            dest = folder / relative(item.name)
            row = expected.pop(item.name)
            if not item.isfile() or item.size != row["bytes"]:
                raise ValueError(f"Invalid archive entry {item.name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(item) as src, dest.open("xb") as f:
                shutil.copyfileobj(src, f)
            if digest(dest) != row["sha256"]:
                raise ValueError(f"Unpacked hash mismatch {item.name}")
    if expected:
        raise ValueError("Incomplete archive")


def publish(args):
    from huggingface_hub.errors import RepositoryNotFoundError
    api = HfApi()
    kind = args.kind
    repo = f"{api.whoami()['name']}/{PROJECT}-{'models' if kind == 'model' else 'evidence'}"
    marker = {"project":PROJECT, "repository":"Sachin2911/evoWMs", "experiment":"B", "kind":kind}
    try:
        info = api.repo_info(repo, repo_type=kind)
    except RepositoryNotFoundError:
        api.create_repo(repo, repo_type=kind, private=True)
        api.create_commit(repo, repo_type=kind, commit_message="Identify PointMaze experiment",
                          operations=[CommitOperationAdd(MARKER, encoded(marker))])
        info = api.repo_info(repo, repo_type=kind)
    if not info.private:
        raise ValueError("Experiment requires private release storage")
    path = hf_hub_download(repo, MARKER, repo_type=kind, revision=info.sha)
    if json.loads(Path(path).read_text()) != marker:
        raise ValueError("Repository marker mismatch")

    names = args.inventory.read_text().splitlines()
    if not names or len(set(names)) != len(names) or not all(names):
        raise ValueError("Empty or duplicated inventory entry")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp)/"files.tar"
        rows = pack(args.root, names, archive)
        index = dict(schema=1, project=PROJECT, files=rows, archive_sha256=digest(archive))
        signature = hashlib.sha256(encoded(index)).hexdigest()
        prefix = f"releases/{args.stage}-{signature[:16]}"
        existing = set(api.list_repo_files(repo, repo_type=kind, revision=info.sha))
        if f"{prefix}/index.json" in existing:
            rev = info.sha
        else:
            ops = [CommitOperationAdd(f"{prefix}/files.tar", archive),
                   CommitOperationAdd(f"{prefix}/index.json", encoded(index))]
            rev = api.create_commit(repo, repo_type=kind, parent_commit=info.sha, operations=ops,
                                    commit_message=f"Release {args.stage} ({len(rows)} files)").oid
    base = "https://huggingface.co/" + ("datasets/" if kind == "dataset" else "")
    write(args.receipt, dict(repo=repo, kind=kind, revision=rev, prefix=prefix,
          index_sha256=signature, url=f"{base}{repo}/tree/{rev}/{prefix}",
          producer_job=os.environ["SLURM_JOB_ID"], commit=subprocess.check_output(
              ["git","rev-parse","HEAD"],text=True).strip()))


def retrieve(receipt, folder):
    if not re.fullmatch(r"[0-9a-f]{40}", receipt["revision"]):
        raise ValueError("Verification requires a full Hub revision")
    info = HfApi().repo_info(receipt["repo"], repo_type=receipt["kind"], revision=receipt["revision"])
    if not info.private or info.sha != receipt["revision"]:
        raise ValueError("Pinned private release unavailable")
    with tempfile.TemporaryDirectory() as empty_cache:
        def download(name):
            return Path(hf_hub_download(receipt["repo"], f"{receipt['prefix']}/{name}",
                    repo_type=receipt["kind"], revision=receipt["revision"], cache_dir=empty_cache))
        index_file = download("index.json")
        if digest(index_file) != receipt["index_sha256"]:
            raise ValueError("Release inventory hash mismatch")
        index = json.loads(index_file.read_text())
        archive = download("files.tar")
        if digest(archive) != index["archive_sha256"]:
            raise ValueError("Release archive hash mismatch")
        unpack(archive, index["files"], folder)
    return index


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["model","dataset"], required=True)
    p.add_argument("--stage", choices=["pilot","study"], required=True)
    for name in ("root","inventory","receipt"):
        p.add_argument("--"+name, type=Path, required=True)
    publish(p.parse_args())


if __name__ == "__main__":
    main()
