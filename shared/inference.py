"""Model loading and live scoring shared by evaluation (workstream B) and the API (C).

``load_scorer(manifest_path)`` reads an ``artifacts/<run_name>/manifest.json``
(a :class:`shared.contracts.ModelManifest`) and returns an object implementing the
``SpamScorer`` interface from ``shared/contracts.py``::

    scorer.run_name, scorer.model_id, scorer.kind
    scorer.spam_probabilities(list[str]) -> list[float]   # P(spam), one per text

The label is ``spam`` iff probability >= ``scorer.decision_threshold``
(copied from the manifest). The SAME code path is used for offline evaluation and
for live prediction, so reported metrics describe exactly what the API serves.

Compressed serving (see shared/compression.py and docs/COMPRESSION.md): a DERIVED manifest,
``artifacts/<run>__int8/manifest.json``, is a copy of the evaluated run's manifest with a new
run_name and ``hyperparams["runtime_compression"]``. Loading it reads the evaluated run's
UNCHANGED files (verified against their sha256), builds the int8-weight model, and refuses to
serve unless its state fingerprint equals the one recorded at validation. The scoring methods
(tokenisation, batching, softmax, threshold) are the same code as for the original model.

Privacy: nothing in this module logs, prints or embeds input text in exceptions.
Torch threads are NOT changed here; the caller (API / scripts) decides, e.g. via
:func:`configure_torch_threads`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List, Optional, Sequence, Union

from shared.contracts import POSITIVE_ID, ModelManifest

PathLike = Union[str, Path]

# Texts per forward pass. Small to bound activation memory on a 512 MB host.
DEFAULT_BATCH_SIZE = 16


def configure_torch_threads(n: int = 1) -> None:
    """Pin torch intra/inter-op threads (Render Free has 0.1 CPU)."""
    import torch

    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(n)
    except RuntimeError:  # already set / parallel work started
        pass


def load_manifest(manifest_path: PathLike) -> ModelManifest:
    path = Path(manifest_path)
    with path.open("r", encoding="utf-8") as fh:
        return ModelManifest.model_validate(json.load(fh))


def sha256_file(path: PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def weights_dir(manifest_path: PathLike) -> Path:
    """Directory holding the files a manifest lists: its own folder, or, for a derived
    (compressed) manifest, the evaluated parent run's folder."""
    manifest_path = Path(manifest_path)
    spec = load_manifest(manifest_path).hyperparams.get(COMPRESSION_KEY)
    if isinstance(spec, dict) and spec.get("parent_run"):
        return manifest_path.parent.parent / str(spec["parent_run"])
    return manifest_path.parent


def verify_manifest_files(manifest: ModelManifest, artifact_dir: Path) -> None:
    """Raise if any file listed in the manifest is missing or has a different hash."""
    for f in manifest.files:
        p = artifact_dir / f.path
        if not p.is_file():
            raise FileNotFoundError(f"artifact file missing: {f.path} (run {manifest.run_name})")
        if p.stat().st_size != f.bytes or sha256_file(p) != f.sha256:
            raise ValueError(f"artifact file hash/size mismatch: {f.path} (run {manifest.run_name})")


class FineTunedScorer:
    """Sequence-classification model fine-tuned on (ham=0, spam=1)."""

    kind = "fine_tuned"

    def __init__(self, manifest: ModelManifest, artifact_dir: Path, *, verify: bool = True,
                 batch_size: int = DEFAULT_BATCH_SIZE, compression: Optional[str] = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if manifest.kind != "fine_tuned":
            raise ValueError("FineTunedScorer needs a fine_tuned manifest")
        if verify:
            verify_manifest_files(manifest, artifact_dir)
        self.manifest = manifest
        self.run_name = manifest.run_name
        self.model_id = manifest.base_model
        self.base_model_revision = manifest.base_model_revision
        self.decision_threshold = manifest.decision_threshold
        self.max_length = manifest.max_length
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(str(artifact_dir), local_files_only=True)
        self.compression = compression
        if compression:
            # Never materialises the fp32 model: tensors are read and compressed one by one.
            from shared.compression import load_compressed_from_safetensors

            self.model = load_compressed_from_safetensors(artifact_dir, compression)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(artifact_dir), local_files_only=True, low_cpu_mem_usage=True,
                torch_dtype=torch.float32,
            )
        self.model.eval()
        if self.model.config.num_labels != 2:
            raise ValueError("fine-tuned model must have exactly 2 labels (ham, spam)")
        self._torch = torch

    def spam_probabilities(self, texts: Sequence[str]) -> List[float]:
        torch = self._torch
        out: List[float] = []
        texts = list(texts)
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i:i + self.batch_size]
                enc = self.tokenizer(batch, padding=True, truncation=True,
                                     max_length=self.max_length, return_tensors="pt")
                logits = self.model(**enc).logits
                probs = torch.softmax(logits.float(), dim=-1)[:, POSITIVE_ID]
                out.extend(float(p) for p in probs)
        return out

    def predict_labels(self, texts: Sequence[str]) -> List[int]:
        return [int(p >= self.decision_threshold) for p in self.spam_probabilities(texts)]


COMPRESSION_KEY = "runtime_compression"


def load_scorer(manifest_path: PathLike, *, verify: bool = True,
                batch_size: Optional[int] = None, compression: Optional[str] = None):
    """Return a SpamScorer for ``manifest_path`` (fine_tuned or zero_shot).

    Fine-tuned weights are read from the manifest's directory. Zero-shot weights
    come from the Hugging Face cache at the pinned ``base_model_revision``
    (offline first; see :mod:`shared.zero_shot`).

    ``compression`` (a scope from shared.compression.SCOPES) builds the int8-weight variant of
    an ORIGINAL manifest; it is used by training/compress_eval.py. A DERIVED manifest (one
    with ``hyperparams["runtime_compression"]``) is loaded through its parent, and its state
    fingerprint must equal the recorded one.
    """
    manifest_path = Path(manifest_path)
    manifest = load_manifest(manifest_path)
    bs = batch_size or DEFAULT_BATCH_SIZE
    spec = manifest.hyperparams.get(COMPRESSION_KEY)
    if spec is not None:
        if compression is not None:
            raise ValueError("a derived (compressed) manifest cannot be compressed again")
        return _load_derived(manifest_path, manifest, spec, verify=verify, batch_size=bs)
    return _load(manifest_path, manifest, verify=verify, batch_size=bs, compression=compression)


def _load(manifest_path: Path, manifest: ModelManifest, *, verify: bool, batch_size: int,
          compression: Optional[str], artifact_dir: Optional[Path] = None):
    if manifest.kind == "fine_tuned":
        return FineTunedScorer(manifest, artifact_dir or manifest_path.parent, verify=verify,
                               batch_size=batch_size, compression=compression)
    if manifest.kind == "zero_shot":
        from shared.zero_shot import ZeroShotNLIScorer

        scorer = ZeroShotNLIScorer(manifest, batch_size=batch_size)
        scorer.compression = compression
        if compression:
            # The zero-shot model (~100 MB fp32) is loaded, then converted module by module;
            # the API loads it FIRST, while little else is resident.
            from shared.compression import compress_inplace

            compress_inplace(scorer.model, compression)
            import gc

            gc.collect()
        return scorer
    raise ValueError(f"unknown manifest kind: {manifest.kind}")


def _load_derived(manifest_path: Path, manifest: ModelManifest, spec, *, verify: bool,
                  batch_size: int):
    from shared.compression import METHOD, state_fingerprint

    if not isinstance(spec, dict) or spec.get("method") != METHOD:
        raise ValueError("unsupported runtime_compression method")
    parent_dir = manifest_path.parent.parent / str(spec["parent_run"])
    parent_path = parent_dir / "manifest.json"
    if sha256_file(parent_path) != spec.get("parent_manifest_sha256"):
        raise ValueError("parent manifest differs from the one the compressed run was validated on")
    parent = load_manifest(parent_path)
    for f in ("kind", "base_model", "base_model_revision", "max_length", "decision_threshold",
              "prompt_template", "verbalizers", "zero_shot_method", "files"):
        if getattr(parent, f) != getattr(manifest, f):
            raise ValueError(f"derived manifest {f} differs from its parent")
    scorer = _load(parent_path, manifest, verify=verify, batch_size=batch_size,
                   compression=str(spec["scope"]), artifact_dir=parent_dir)
    got = state_fingerprint(scorer.model)
    if got != spec.get("state_fingerprint_sha256"):
        raise ValueError("compressed model state differs from the validated one (fingerprint)")
    scorer.state_fingerprint = got
    scorer.parent_run = parent.run_name
    return scorer
