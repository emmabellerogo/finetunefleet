"""Zero-shot spam baseline via an MNLI-trained NLI cross-encoder.

Method (fixed a priori, never tuned on test; see docs/ZERO_SHOT_PROVENANCE.md):

* premise    = the SMS text, unchanged
* hypotheses = ``prompt_template.format(verbalizer)`` for each label, e.g.
  "This is an advertisement." / "This is a conversation between friends."
* score      = entailment logit of each (premise, hypothesis) pair
* P(spam)    = softmax over the two entailment logits, spam entry
  (the single-label scheme of the Hugging Face zero-shot-classification pipeline)
* label      = spam iff P(spam) >= manifest.decision_threshold (0.5, not calibrated)

The model is loaded from the Hugging Face cache at the manifest's pinned commit
(``base_model_revision``). It tries offline first, so the API works without network
once the files are cached. No input text is ever logged or put in an exception.
"""
from __future__ import annotations

import os
from typing import List, Sequence

from shared.contracts import ModelManifest

ZERO_SHOT_METHOD = "nli_entailment_softmax_over_label_hypotheses"


def _entailment_index(config) -> int:
    for idx, name in config.id2label.items():
        if str(name).lower().startswith("entail"):
            return int(idx)
    raise ValueError("NLI model config has no 'entailment' label")


def _from_pretrained(cls, model_id: str, revision: str, **kw):
    """Load from the local HF cache; download only if allowed and not cached."""
    try:
        return cls.from_pretrained(model_id, revision=revision, local_files_only=True, **kw)
    except OSError:
        if os.environ.get("HF_HUB_OFFLINE", "0") not in ("", "0", "false", "False"):
            raise
        return cls.from_pretrained(model_id, revision=revision, **kw)


class ZeroShotNLIScorer:
    kind = "zero_shot"

    def __init__(self, manifest: ModelManifest, *, batch_size: int = 16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if manifest.kind != "zero_shot":
            raise ValueError("ZeroShotNLIScorer needs a zero_shot manifest")
        if manifest.zero_shot_method != ZERO_SHOT_METHOD:
            raise ValueError(f"unsupported zero_shot_method: {manifest.zero_shot_method}")
        if not manifest.prompt_template or not manifest.verbalizers:
            raise ValueError("zero-shot manifest needs prompt_template and verbalizers")
        if set(manifest.verbalizers) != {"spam", "ham"}:
            raise ValueError("verbalizers must have exactly the keys 'spam' and 'ham'")
        self.manifest = manifest
        self.run_name = manifest.run_name
        self.model_id = manifest.base_model
        self.base_model_revision = manifest.base_model_revision
        self.decision_threshold = manifest.decision_threshold
        self.max_length = manifest.max_length
        self.batch_size = batch_size
        self.hypotheses = {
            label: manifest.prompt_template.format(word)
            for label, word in manifest.verbalizers.items()
        }
        self.tokenizer = _from_pretrained(AutoTokenizer, manifest.base_model,
                                          manifest.base_model_revision)
        self.model = _from_pretrained(AutoModelForSequenceClassification, manifest.base_model,
                                      manifest.base_model_revision, low_cpu_mem_usage=True,
                                      torch_dtype=torch.float32)
        self.model.eval()
        self.entail_idx = _entailment_index(self.model.config)
        self._torch = torch

    def spam_probabilities(self, texts: Sequence[str]) -> List[float]:
        torch = self._torch
        texts = list(texts)
        h_spam, h_ham = self.hypotheses["spam"], self.hypotheses["ham"]
        out: List[float] = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i:i + self.batch_size]
                premises = [t for t in batch for _ in (0, 1)]
                hyps = [h for _ in batch for h in (h_spam, h_ham)]
                enc = self.tokenizer(premises, hyps, padding=True, truncation="only_first",
                                     max_length=self.max_length, return_tensors="pt")
                logits = self.model(**enc).logits.float()[:, self.entail_idx]
                pair = logits.view(-1, 2)            # [:, 0] spam hyp, [:, 1] ham hyp
                probs = torch.softmax(pair, dim=-1)[:, 0]
                out.extend(float(p) for p in probs)
        return out

    def predict_labels(self, texts: Sequence[str]) -> List[int]:
        return [int(p >= self.decision_threshold) for p in self.spam_probabilities(texts)]
