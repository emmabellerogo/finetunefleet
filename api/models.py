"""Model registry: the two live scorers behind /predict and /predict_zero_shot.

Loading
    ``ModelRegistry.from_manifests(ft_path, zs_path)`` creates two slots. The
    app's lifespan calls :meth:`ModelRegistry.load_all` in a background thread
    so the port binds (and /healthz answers ``degraded``) while weights load.
    Each slot calls ``shared.inference.load_scorer(manifest_path)`` (imported
    lazily so this module stays torch-free) and reads the manifest's
    ``decision_threshold``. Label is ``spam`` iff probability >= threshold.

Experiment linkage
    Each slot's ``experiment_id`` is resolved by looking up
    ``experiments.run_name == scorer.run_name`` in the store, at startup and
    lazily again on request if the first lookup failed. A slot with no
    loaded scorer, or no matching experiment row of the right kind, is
    unavailable and its endpoint answers 503 ``model_unavailable``; the other
    endpoint is unaffected.

Inference
    Every call runs the model on the submitted text (no cached or
    precomputed outputs). One process-wide lock serializes inference: Render
    Free has 0.1 CPU and one worker, and torch is pinned to one thread.

Error strings stored on slots contain exception TYPE names only, never
exception messages, so no input text or secret can leak through /healthz.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Protocol, Tuple

from shared.contracts import LABELS

log = logging.getLogger("ftf.api.models")

ENDPOINT_KIND = {"predict": "fine_tuned", "predict_zero_shot": "zero_shot"}


class SpamScorer(Protocol):
    run_name: str
    model_id: str
    kind: str

    def spam_probabilities(self, texts: List[str]) -> List[float]: ...


class ModelUnavailable(RuntimeError):
    """Raised when a slot cannot serve. Message is safe to return to clients."""


@dataclass
class ModelSlot:
    endpoint: str
    kind: str
    manifest_path: Optional[str] = None
    scorer: Optional[SpamScorer] = None
    threshold: float = 0.5
    experiment_id: Optional[int] = None
    load_seconds: Optional[float] = None
    error: Optional[str] = "not loaded"
    _resolve_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def run_name(self) -> Optional[str]:
        return self.scorer.run_name if self.scorer else None

    @property
    def model_id(self) -> Optional[str]:
        return self.scorer.model_id if self.scorer else None

    @property
    def loaded(self) -> bool:
        return self.scorer is not None

    def label_for(self, prob: float) -> Tuple[str, int]:
        label_id = 1 if prob >= self.threshold else 0
        return LABELS[label_id], label_id


def _read_threshold(manifest_path: str) -> float:
    from shared.contracts import ModelManifest

    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return float(ModelManifest.model_validate(data).decision_threshold)


def _limit_torch_threads() -> None:
    try:
        from shared.inference import configure_torch_threads

        configure_torch_threads(1)
        return
    except ImportError:
        pass
    try:
        import torch  # lazy on purpose

        torch.set_num_threads(1)
    except ImportError:
        pass


class ModelRegistry:
    def __init__(self, fine_tuned: ModelSlot, zero_shot: ModelSlot):
        self.slots = {"predict": fine_tuned, "predict_zero_shot": zero_shot}
        self.inference_lock = threading.Lock()
        self.loading = False

    # ---------------------------------------------------------------- builders
    @classmethod
    def from_manifests(cls, fine_tuned_manifest: Optional[str], zero_shot_manifest: Optional[str]) -> "ModelRegistry":
        ft = ModelSlot("predict", "fine_tuned", manifest_path=fine_tuned_manifest)
        zs = ModelSlot("predict_zero_shot", "zero_shot", manifest_path=zero_shot_manifest)
        for s in (ft, zs):
            s.error = "not loaded" if s.manifest_path else "manifest path not configured"
        return cls(ft, zs)

    @classmethod
    def from_scorers(
        cls,
        fine_tuned: Optional[SpamScorer],
        zero_shot: Optional[SpamScorer],
        thresholds: Tuple[float, float] = (0.5, 0.5),
    ) -> "ModelRegistry":
        """Pre-loaded registry (tests, fake mode)."""
        slots = []
        for endpoint, scorer, thr in (("predict", fine_tuned, thresholds[0]),
                                      ("predict_zero_shot", zero_shot, thresholds[1])):
            slot = ModelSlot(endpoint, ENDPOINT_KIND[endpoint], scorer=scorer, threshold=thr,
                             load_seconds=0.0 if scorer else None,
                             error=None if scorer else "model not loaded")
            if scorer is not None and scorer.kind != slot.kind:
                slot.scorer, slot.error = None, f"scorer kind {scorer.kind!r} != {slot.kind!r}"
            slots.append(slot)
        return cls(*slots)

    # ---------------------------------------------------------------- loading
    def load_all(self) -> None:
        self.loading = True
        try:
            # Zero-shot first: with compressed serving it is briefly fp32 while it is
            # converted, so that transient peak happens before the fine-tuned model is
            # resident (shared/compression.py). Order does not change any prediction.
            for endpoint in ("predict_zero_shot", "predict"):
                slot = self.slots[endpoint]
                if slot.scorer is None and slot.manifest_path:
                    self._load_slot(slot)
        finally:
            self.loading = False

    def _load_slot(self, slot: ModelSlot) -> None:
        t0 = time.perf_counter()
        slot.error = "loading"
        try:
            _limit_torch_threads()
            from shared.inference import load_scorer  # lazy: pulls in torch

            threshold = _read_threshold(slot.manifest_path)
            scorer = load_scorer(slot.manifest_path)
            if scorer.kind != slot.kind:
                raise ValueError("manifest kind does not match endpoint")
            slot.threshold = float(getattr(scorer, "decision_threshold", threshold))
            slot.scorer = scorer
            slot.error = None
            slot.load_seconds = round(time.perf_counter() - t0, 3)
            log.info("model loaded endpoint=%s run_name=%s load_s=%.1f",
                     slot.endpoint, scorer.run_name, slot.load_seconds)
        except Exception as exc:  # keep the other slot alive
            slot.scorer = None
            slot.error = f"load failed: {type(exc).__name__}"
            log.error("model load failed endpoint=%s error_type=%s", slot.endpoint, type(exc).__name__)

    def start_background_load(self, on_done=None) -> threading.Thread:
        self.loading = True

        def _target():
            self.load_all()
            if on_done is not None:
                on_done()

        t = threading.Thread(target=_target, name="ftf-model-loader", daemon=True)
        t.start()
        return t

    # ------------------------------------------------------- experiment ids
    def resolve_experiments(self, store) -> None:
        for slot in self.slots.values():
            self._resolve(slot, store)

    def _resolve(self, slot: ModelSlot, store) -> None:
        if slot.scorer is None or slot.experiment_id is not None:
            return
        with slot._resolve_lock:
            if slot.experiment_id is not None:
                return
            try:
                row = store.get_experiment(slot.scorer.run_name)
            except Exception as exc:
                slot.error = f"experiment lookup failed: {type(exc).__name__}"
                return
            if row is None:
                slot.error = "serving run_name has no experiments row"
            elif row.get("kind") != slot.kind:
                slot.error = "experiments row kind does not match endpoint"
            else:
                slot.experiment_id = int(row["id"])
                slot.error = None

    # ---------------------------------------------------------------- serving
    def require(self, endpoint: str, store) -> ModelSlot:
        slot = self.slots[endpoint]
        if slot.scorer is None:
            raise ModelUnavailable("model loading" if self.loading else "model not loaded")
        self._resolve(slot, store)
        if slot.experiment_id is None:
            raise ModelUnavailable("serving experiment is not registered in the experiment store")
        return slot

    def score_one(self, slot: ModelSlot, text: str) -> Tuple[float, float]:
        """Live inference on one text. Returns (spam_probability, latency_ms)."""
        with self.inference_lock:
            t0 = time.perf_counter()
            probs = slot.scorer.spam_probabilities([text])
            latency_ms = (time.perf_counter() - t0) * 1000.0
        if len(probs) != 1:
            raise RuntimeError("scorer returned wrong number of probabilities")
        prob = float(probs[0])
        if not 0.0 <= prob <= 1.0:
            raise RuntimeError("scorer returned a probability outside [0, 1]")
        return prob, latency_ms


# ---------------------------------------------------------------------------
# FAKE scorer -- TEST / LOCAL DEMO ONLY. Never used unless FTF_FAKE_MODELS=1
# or injected by tests. Its run_name/model_id are stamped "FAKE-".
# ---------------------------------------------------------------------------
_SPAMMY = ("free", "win", "prize", "claim", "urgent", "txt", "call now", "cash", "£", "$")


class FakeScorer:
    """Keyword heuristic that still computes on the submitted text."""

    def __init__(self, kind: str, run_name: Optional[str] = None, model_id: str = "FAKE-keyword-heuristic"):
        self.kind = kind
        self.run_name = run_name or f"FAKE-{kind}"
        self.model_id = model_id
        self.calls = 0

    def spam_probabilities(self, texts: List[str]) -> List[float]:
        self.calls += 1
        out = []
        for t in texts:
            low = t.lower()
            hits = sum(k in low for k in _SPAMMY)
            base = 0.15 if self.kind == "fine_tuned" else 0.3
            out.append(min(0.99, base + 0.3 * hits))
        return out
