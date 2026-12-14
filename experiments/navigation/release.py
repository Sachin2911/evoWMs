"""Publish an immutable evidence bundle from the control machine to a private Hub dataset."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = "frozen-navigation-1abc-20261214"
MARKER = "frozen-navigation.json"
MARK = dict(project=PROJECT, origin="Sachin2911/evoWMs", study="frozen-navigation")
SUFFIXES = {
    ".md",
    ".csv",
    ".json",
    ".gz",
    ".pt",
    ".npz",
    ".txt",
    ".pdf",
    ".tex",
    ".png",
    ".mp4",
    ".zip",
    ".log",
}


def inventory(root):
    files = {}
    for f in sorted(root.rglob("*")):
        if f.is_symlink():
            raise ValueError(f"bad link {f.name}")
        if f.is_file():
            key = f.relative_to(root).as_posix()
            if (f.suffix not in SUFFIXES and key not in {"index.html", "trials.html"}) or any(
                p.startswith(".") for p in f.relative_to(root).parts
            ):
                raise ValueError(f"unexpected file {key}")
            files[key] = sha256(f.read_bytes()).hexdigest()
    if not files:
        raise ValueError("empty release")
    return files


def publish(root, kind, receipt):
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    from huggingface_hub.errors import RepositoryNotFoundError

    api = HfApi(endpoint="https://huggingface.co")
    name = api.whoami()["name"]
    repo = f"{name}/{PROJECT}"
    files = inventory(root)
    index = json.dumps(files, sort_keys=True, indent=2).encode()
    fingerprint = sha256(index).hexdigest()
    prefix = f"{kind}/{fingerprint[:16]}"
    args = dict(repo_id=repo, repo_type="dataset")
    try:
        info = api.repo_info(**args)
    except RepositoryNotFoundError:
        api.create_repo(**args, private=True)
        api.create_commit(
            **args,
            operations=[CommitOperationAdd(MARKER, json.dumps(MARK).encode())],
            commit_message="Identify the navigation study",
        )
        info = api.repo_info(**args)
    if (
        not info.private
        or json.loads(Path(hf_hub_download(**args, revision=info.sha, filename=MARKER)).read_text())
        != MARK
    ):
        raise ValueError("unexpected destination")
    listing = set(api.list_repo_files(**args, revision=info.sha))
    if any(key.startswith(prefix + "/") for key in listing):
        rev = info.sha
    else:
        ops = [CommitOperationAdd(f"{prefix}/{f}", root / f) for f in files]
        ops.append(CommitOperationAdd(f"{prefix}/sha256.json", index))
        if (root / "README.md").exists():
            ops.append(CommitOperationAdd("README.md", root / "README.md"))
        rev = api.create_commit(
            **args,
            operations=ops,
            parent_commit=info.sha,
            commit_message=f"Archive {kind} {fingerprint[:16]}",
        ).oid
    if not api.repo_info(**args, revision=rev).private:
        raise ValueError("private release required")
    print("Verifying", len(files), "files at", rev, flush=True)
    with TemporaryDirectory() as cache:
        from concurrent.futures import ThreadPoolExecutor

        def verify(key):
            path = hf_hub_download(**args, revision=rev, filename=f"{prefix}/{key}", cache_dir=cache)
            actual = sha256(Path(path).read_bytes()).hexdigest()
            if actual != files.get(key, fingerprint):
                raise ValueError("digest mismatch " + key)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(verify, [*files, "sha256.json"]))
    result = dict(
        repo=repo,
        private=True,
        revision=rev,
        files=len(files),
        sha256=fingerprint,
        url=f"https://huggingface.co/datasets/{repo}/tree/{rev}/{prefix}",
    )
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("kind", choices=["fourrooms", "pointmaze", "study"])
    p.add_argument("receipt", type=Path)
    a = p.parse_args()
    publish(a.root, a.kind, a.receipt)
