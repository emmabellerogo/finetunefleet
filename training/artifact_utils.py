"""Helpers to describe artifact files in a ModelManifest."""
from __future__ import annotations

from pathlib import Path
from typing import List

from shared.contracts import ManifestFile
from shared.inference import sha256_file


def manifest_files(artifact_dir: Path) -> List[ManifestFile]:
    """Every regular file in ``artifact_dir`` (non-recursive) except manifest.json."""
    out = []
    for p in sorted(Path(artifact_dir).iterdir()):
        if p.is_file() and p.name != "manifest.json":
            out.append(ManifestFile(path=p.name, sha256=sha256_file(p), bytes=p.stat().st_size))
    return out


def weights_sha256(files: List[ManifestFile]) -> str | None:
    for f in files:
        if f.path == "model.safetensors":
            return f.sha256
    return None
