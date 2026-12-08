"""Package, fetch and verify the model files the deployed API serves. Weights never enter Git.

    python -m scripts.deploy_artifacts package --run RUN [--url URL]  # local: dist/<run>.tar.gz + lock
    python -m scripts.deploy_artifacts fetch                  # Render build: download + verify both models
    python -m scripts.deploy_artifacts verify                 # offline: check both models are present + intact

What is served
  * Fine-tuned: the run in results/experiments/distilbert/selection_distilbert.json ->
    deployment_intent.predict (the validation-selected DistilBERT winner; the brief requires
    distilbert-base-uncased). results/experiments/selection.json (BERT-Mini) is historical
    evidence only and is never read here. Its committed artifacts/<run>/manifest.json lists every
    file with sha256 + size.
  * Zero-shot: deployment_intent.predict_zero_shot. Its committed manifest pins a Hugging Face
    repo and a full 40-character commit hash; files come from the Hugging Face cache (HF_HOME).

Lock file: deploy/artifact_lock.json (committed, no secrets). Written by ``package``; records
the bundle's file name, sha256 and size, the sha256 of the committed manifest, the zero-shot
repo + revision, and the bundle URL (``--url``). When the packaged run changes, the previous
fine-tuned entry is kept, unchanged, under ``history`` (the BERT-Mini ``model-v1`` release stays
recorded there and its asset is never deleted by this script).

Integrity rules for ``fetch``
  * The bundle is accepted only if its sha256 and size equal the lock file's.
  * Extraction accepts only regular files whose names are exactly the manifest's files plus
    manifest.json: no directories, links, absolute paths or "..".
  * The bundled manifest.json must be byte-identical (sha256) to the committed one; the
    committed copy is never overwritten.
  * Download and extraction stream to a temporary directory inside artifacts/<run>/ (the
    DistilBERT bundle is ~250 MB, so nothing is held in memory). Every extracted file must
    match the manifest's sha256 and size BEFORE it is moved into place, and all files are
    checked again on disk afterwards (shared.inference). On any failure the temporary
    directory is removed and no weight file is placed.
  * The lock file's file list must equal the committed manifest's files plus manifest.json.
  * The zero-shot revision must be a full commit hash, and the downloaded snapshot must be
    that exact revision.
  Any failure exits non-zero, so a Render build fails instead of serving unverified files.

Network: ``fetch`` downloads only from FINE_TUNED_BUNDLE_URL (env) or the lock's url, plus
huggingface.co for the pinned zero-shot revision. An optional ARTIFACT_TOKEN env var is sent
as a Bearer token to the first host only, never across a redirect (for a private host; leave it
unset for a public GitHub Release). No value of either is ever printed.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from shared.contracts import ModelManifest
from shared.inference import load_manifest, sha256_file, verify_manifest_files

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
# The ACTIVE selection. results/experiments/selection.json (BERT-Mini) is historical only.
SELECTION = REPO_ROOT / "results" / "experiments" / "distilbert" / "selection_distilbert.json"
LOCK_PATH = REPO_ROOT / "deploy" / "artifact_lock.json"
# Which serving variant each slot uses (training/compress_eval.py; validation only).
COMPRESSION_SELECTION = REPO_ROOT / "results" / "experiments" / "compression" / "selection_compression.json"
DIST_DIR = REPO_ROOT / "dist"
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
CHUNK = 1 << 20
ZS_ALLOW_PATTERNS = ["config.json", "tokenizer*", "vocab.txt", "special_tokens_map.json",
                     "*.safetensors", "pytorch_model.bin"]


class ArtifactError(Exception):
    pass


# --------------------------------------------------------------------------- helpers
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def deployment_runs() -> Dict[str, str]:
    if not SELECTION.is_file():
        raise ArtifactError(f"{SELECTION.relative_to(REPO_ROOT)} is missing")
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    intent = sel.get("deployment_intent") or {}
    ft, zs = intent.get("predict"), intent.get("predict_zero_shot")
    if ft != sel.get("selected_fine_tuned_run") or zs != sel.get("zero_shot_baseline_run"):
        raise ArtifactError(f"{SELECTION.name}: deployment_intent does not match the selected run "
                            "and the primary zero-shot baseline")
    return {"fine_tuned": ft, "zero_shot": zs}


def served_manifest_paths() -> Dict[str, Path]:
    """The manifests the API serves: per slot, the validated int8 variant chosen in
    selection_compression.json, else the evaluated run's own manifest."""
    runs = deployment_runs()
    chosen = {}
    if COMPRESSION_SELECTION.is_file():
        chosen = json.loads(COMPRESSION_SELECTION.read_text(encoding="utf-8")).get("chosen") or {}
    out = {}
    for slot, parent in runs.items():
        c = chosen.get(slot) or {}
        if c and c.get("parent_run") != parent:
            raise ArtifactError(f"{COMPRESSION_SELECTION.name}: {slot} parent is not {parent}")
        out[slot] = ARTIFACTS_DIR / (c.get("served_run") or parent) / "manifest.json"
    return out


def _manifest(run: str, kind: str) -> ModelManifest:
    path = ARTIFACTS_DIR / run / "manifest.json"
    if not path.is_file():
        raise ArtifactError(f"committed manifest missing: artifacts/{run}/manifest.json")
    m = load_manifest(path)
    if m.run_name != run or m.kind != kind:
        raise ArtifactError(f"artifacts/{run}/manifest.json does not describe a {kind} run named {run}")
    if not REVISION_RE.match(m.base_model_revision):
        raise ArtifactError(f"{run}: base_model_revision is not a full 40-character commit hash")
    return m


def _expected_names(m: ModelManifest) -> List[str]:
    names = [f.path for f in m.files]
    if not names or any("/" in n or n in ("", ".", "..") for n in names):
        raise ArtifactError(f"{m.run_name}: manifest file list is empty or has nested paths")
    return sorted(names)


def read_lock() -> dict:
    if not LOCK_PATH.is_file():
        raise ArtifactError("deploy/artifact_lock.json is missing (run the 'package' step first)")
    return json.loads(LOCK_PATH.read_text(encoding="utf-8"))


def ft_is_intact(m: ModelManifest) -> bool:
    try:
        verify_manifest_files(m, ARTIFACTS_DIR / m.run_name)
        return True
    except (FileNotFoundError, ValueError):
        return False


# --------------------------------------------------------------------------- package
def build_bundle(m: ModelManifest) -> bytes:
    """Deterministic tar.gz: sorted names, mtime 0, uid/gid 0, mode 0644, no directories."""
    art = ARTIFACTS_DIR / m.run_name
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in _expected_names(m) + ["manifest.json"]:
            data = (art / name).read_bytes()
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(data))
    out = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0, compresslevel=9) as gz:
        gz.write(raw.getvalue())
    return out.getvalue()


def cmd_package(url: Optional[str], expect_run: str) -> None:
    runs = deployment_runs()
    if expect_run != runs["fine_tuned"]:
        raise ArtifactError(f"--run {expect_run} is not the run selected in {SELECTION.name} "
                            f"({runs['fine_tuned']}); only the selected run can be packaged")
    ft = _manifest(runs["fine_tuned"], "fine_tuned")
    zs = _manifest(runs["zero_shot"], "zero_shot")
    if not ft_is_intact(ft):
        raise ArtifactError(f"local files for {ft.run_name} do not match its manifest; not packaging")
    bundle = build_bundle(ft)
    DIST_DIR.mkdir(exist_ok=True)
    name = f"{ft.run_name}.tar.gz"
    (DIST_DIR / name).write_bytes(bundle)
    digest = _sha256_bytes(bundle)
    (DIST_DIR / f"{name}.sha256").write_text(f"{digest}  {name}\n", encoding="utf-8")

    previous = json.loads(LOCK_PATH.read_text(encoding="utf-8")) if LOCK_PATH.is_file() else {}
    prev_ft = previous.get("fine_tuned", {})
    keep_url = prev_ft.get("url") if prev_ft.get("bundle_sha256") == digest else None
    history = list(previous.get("history", []))
    if prev_ft and prev_ft.get("run_name") != ft.run_name and \
            all(h.get("bundle_sha256") != prev_ft.get("bundle_sha256") for h in history):
        history.append({**prev_ft, "status": "superseded (historical; not served)"})
    lock = {
        "schema_version": 1,
        "note": "Committed. No secrets. Weights are NOT in Git; the bundle is hosted separately.",
        "fine_tuned": {
            "run_name": ft.run_name,
            "manifest_path": f"artifacts/{ft.run_name}/manifest.json",
            "manifest_sha256": sha256_file(ARTIFACTS_DIR / ft.run_name / "manifest.json"),
            "base_model": ft.base_model,
            "base_model_revision": ft.base_model_revision,
            "bundle_file": name,
            "bundle_sha256": digest,
            "bundle_bytes": len(bundle),
            "files": _expected_names(ft) + ["manifest.json"],
            "url": url or keep_url,
        },
        "zero_shot": {
            "run_name": zs.run_name,
            "manifest_path": f"artifacts/{zs.run_name}/manifest.json",
            "manifest_sha256": sha256_file(ARTIFACTS_DIR / zs.run_name / "manifest.json"),
            "hf_repo": zs.base_model,
            "hf_revision": zs.base_model_revision,
            "allow_patterns": ZS_ALLOW_PATTERNS,
        },
        "history": history,
    }
    LOCK_PATH.parent.mkdir(exist_ok=True)
    LOCK_PATH.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(f"bundle   dist/{name}  {len(bundle):,} bytes  sha256 {digest}")
    print(f"lock     deploy/artifact_lock.json  (url: {'set' if lock['fine_tuned']['url'] else 'not set yet'})")
    print(f"zero-shot pinned to {zs.base_model}@{zs.base_model_revision}")


# --------------------------------------------------------------------------- fetch
def _download_to(url: str, dest: Path, max_bytes: int) -> None:
    """Stream the bundle to ``dest``; never more than ``max_bytes`` (+1 to detect excess)."""
    if not url.startswith("https://"):
        raise ArtifactError("bundle URL must be https")
    req = urllib.request.Request(url, headers={"User-Agent": "finetunefleet-artifact-fetch"})
    token = os.environ.get("ARTIFACT_TOKEN")
    if token:
        # Unredirected: hosts such as GitHub Releases redirect to a separate download host,
        # which must not receive the token.
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    written = 0
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:  # noqa: S310
            while True:
                block = resp.read(min(CHUNK, max_bytes + 1 - written))
                if not block:
                    break
                written += len(block)
                out.write(block)
                if written > max_bytes:
                    break
    except Exception as exc:  # message may contain the URL; keep only the type
        raise ArtifactError(f"bundle download failed ({type(exc).__name__})") from None
    if written > max_bytes:
        raise ArtifactError("bundle is larger than the lock file says")


def safe_extract(bundle_path: Path, expected: List[str], staging: Path) -> Dict[str, Tuple[str, int]]:
    """Stream exactly the expected regular files into ``staging``; return {name: (sha256, bytes)}.

    Every entry is checked BEFORE anything is written for it: only regular files whose name is
    one of ``expected`` (so no directories, links, absolute paths, "..", nesting or duplicates).
    """
    got: Dict[str, Tuple[str, int]] = {}
    with tarfile.open(bundle_path, mode="r:gz") as tar:
        for member in tar:
            if not member.isfile() or member.name not in expected or member.name in got:
                raise ArtifactError(f"unexpected entry in bundle: {member.name!r}")
            fh = tar.extractfile(member)
            h, n = hashlib.sha256(), 0
            with open(staging / member.name, "wb") as out:
                for block in iter(lambda: fh.read(CHUNK), b""):
                    h.update(block)
                    n += len(block)
                    out.write(block)
            got[member.name] = (h.hexdigest(), n)
    missing = sorted(set(expected) - set(got))
    if missing:
        raise ArtifactError(f"bundle is missing: {', '.join(missing)}")
    return got


def fetch_fine_tuned(lock: dict) -> None:
    ft_lock = lock["fine_tuned"]
    m = _manifest(ft_lock["run_name"], "fine_tuned")
    committed = ARTIFACTS_DIR / m.run_name / "manifest.json"
    if sha256_file(committed) != ft_lock["manifest_sha256"]:
        raise ArtifactError("committed manifest differs from the lock file; re-run 'package'")
    if ft_is_intact(m):
        print(f"fine-tuned {m.run_name}: files already present and verified; no download")
        return
    url = os.environ.get("FINE_TUNED_BUNDLE_URL") or ft_lock.get("url")
    if not url:
        raise ArtifactError("no bundle URL: set FINE_TUNED_BUNDLE_URL or the lock file's url")
    expected = _expected_names(m) + ["manifest.json"]
    if sorted(ft_lock["files"]) != sorted(expected):
        raise ArtifactError("lock file's file list differs from the committed manifest")
    art = ARTIFACTS_DIR / m.run_name
    with tempfile.TemporaryDirectory(dir=art) as tmp:
        tmp_dir = Path(tmp)
        bundle_path = tmp_dir / "bundle.tar.gz"
        _download_to(url, bundle_path, int(ft_lock["bundle_bytes"]))
        if bundle_path.stat().st_size != int(ft_lock["bundle_bytes"]) or \
                sha256_file(bundle_path) != ft_lock["bundle_sha256"]:
            raise ArtifactError("downloaded bundle sha256/size does not match the lock file")
        staging = tmp_dir / "files"
        staging.mkdir()
        files = safe_extract(bundle_path, expected, staging)
        bundle_path.unlink()
        if files["manifest.json"][0] != ft_lock["manifest_sha256"]:
            raise ArtifactError("bundled manifest.json differs from the committed manifest")
        # Check every file in staging before anything is moved into place.
        for f in m.files:
            if files[f.path] != (f.sha256, f.bytes):
                raise ArtifactError(f"bundled {f.path} does not match the committed manifest")
        for f in m.files:
            os.replace(staging / f.path, art / f.path)
    verify_manifest_files(m, art)
    print(f"fine-tuned {m.run_name}: downloaded, bundle sha256 and all "
          f"{len(m.files)} file hashes verified")


def _zs_snapshot(zs_lock: dict, local_only: bool) -> Path:
    from huggingface_hub import snapshot_download

    repo, rev = zs_lock["hf_repo"], zs_lock["hf_revision"]
    if not REVISION_RE.match(rev):
        raise ArtifactError("zero-shot revision is not a full commit hash")
    try:
        path = Path(snapshot_download(repo, revision=rev, allow_patterns=zs_lock["allow_patterns"],
                                      local_files_only=local_only))
    except Exception as exc:
        raise ArtifactError(f"zero-shot snapshot {'not cached' if local_only else 'download failed'} "
                            f"({type(exc).__name__})") from None
    if path.name != rev:
        raise ArtifactError("zero-shot snapshot is not the pinned revision")
    if not (path / "config.json").is_file():
        raise ArtifactError("zero-shot snapshot has no config.json")
    if not any((path / w).is_file() for w in ("model.safetensors", "pytorch_model.bin")):
        raise ArtifactError("zero-shot snapshot has no weights file")
    return path


def check_zero_shot(lock: dict, local_only: bool) -> None:
    zs_lock = lock["zero_shot"]
    m = _manifest(zs_lock["run_name"], "zero_shot")
    if sha256_file(ARTIFACTS_DIR / m.run_name / "manifest.json") != zs_lock["manifest_sha256"]:
        raise ArtifactError("committed zero-shot manifest differs from the lock file")
    if (m.base_model, m.base_model_revision) != (zs_lock["hf_repo"], zs_lock["hf_revision"]):
        raise ArtifactError("zero-shot manifest and lock file pin different models")
    path = _zs_snapshot(zs_lock, local_only)
    print(f"zero-shot {m.run_name}: {m.base_model}@{m.base_model_revision} "
          f"{'present in cache' if local_only else 'downloaded'} ({path.name[:7]})")


def cmd_fetch() -> None:
    lock = read_lock()
    runs = deployment_runs()
    if (lock["fine_tuned"]["run_name"], lock["zero_shot"]["run_name"]) != (runs["fine_tuned"], runs["zero_shot"]):
        raise ArtifactError(f"lock file and {SELECTION.name} name different runs; re-run 'package'")
    fetch_fine_tuned(lock)
    check_zero_shot(lock, local_only=False)


def cmd_verify() -> None:
    lock = read_lock()
    m = _manifest(lock["fine_tuned"]["run_name"], "fine_tuned")
    if not ft_is_intact(m):
        raise ArtifactError(f"fine-tuned {m.run_name}: files missing or hashes differ")
    print(f"fine-tuned {m.run_name}: all {len(m.files)} file hashes verified")
    check_zero_shot(lock, local_only=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("package", help="build dist/<run>.tar.gz and deploy/artifact_lock.json")
    p.add_argument("--run", required=True,
                   help="the run to package; must equal deployment_intent.predict in the active selection")
    p.add_argument("--url", help="https URL of the release asset (recorded in the lock)")
    sub.add_parser("fetch", help="download (if needed) and verify both models")
    sub.add_parser("verify", help="verify both models offline")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "package":
            if a.url and not a.url.startswith("https://"):
                raise ArtifactError("--url must be https")
            cmd_package(a.url, a.run)
        elif a.cmd == "fetch":
            cmd_fetch()
        else:
            cmd_verify()
        return 0
    except ArtifactError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
