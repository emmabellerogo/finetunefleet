"""Model loading and live scoring shared by evaluation (workstream B) and the API (C).

``load_scorer(manifest_path)`` reads an ``artifacts/<run_name>/manifest.json``
(a :class:`shared.contracts.ModelManifest`) and returns an object implementing the
``SpamScorer`` interface from ``shared/contracts.py``::

    scorer.run_name, scorer.model_id, scorer.kind
    scorer.spam_probabilities(list[str]) -> list[float]   # P(spam), one per text

The label is ``spam`` iff probability >= ``scorer.decision_threshold``
(copied from the manifest). The SAME code path is used for offline evaluation and
for live prediction, so reported metrics describe exactly what the API serves.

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
                 batch_size: int = DEFAULT_BATCH_SIZE):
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


def load_scorer(manifest_path: PathLike, *, verify: bool = True,
                batch_size: Optional[int] = None):
    """Return a SpamScorer for ``manifest_path`` (fine_tuned or zero_shot).

    Fine-tuned weights are read from the manifest's directory. Zero-shot weights
    come from the Hugging Face cache at the pinned ``base_model_revision``
    (offline first; see :mod:`shared.zero_shot`).
    """
    manifest_path = Path(manifest_path)
    manifest = load_manifest(manifest_path)
    bs = batch_size or DEFAULT_BATCH_SIZE
    if manifest.kind == "fine_tuned":
        return FineTunedScorer(manifest, manifest_path.parent, verify=verify, batch_size=bs)
    if manifest.kind == "zero_shot":
        from shared.zero_shot import ZeroShotNLIScorer

        return ZeroShotNLIScorer(manifest, batch_size=bs)
    raise ValueError(f"unknown manifest kind: {manifest.kind}")
