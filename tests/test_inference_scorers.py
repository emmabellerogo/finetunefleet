"""Fast checks for shared/inference.py and shared/zero_shot.py.

Uses tiny randomly initialised BERT models written to a temp dir (no network), plus
optional checks against the real pinned models that skip when they are not cached.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from shared.contracts import ModelManifest  # noqa: E402
from shared.inference import load_scorer  # noqa: E402
from shared.zero_shot import ZERO_SHOT_METHOD  # noqa: E402
from training.artifact_utils import manifest_files  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "this", "is", "an", "advertisement",
         "a", "conversation", "between", "friends", "win", "prize", "call", "now", "hi", "lunch",
         ".", "!"]


def _tiny(dirpath: Path, num_labels: int, id2label=None) -> None:
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / "vocab.txt").write_text("\n".join(VOCAB) + "\n")
    tok = BertTokenizerFast(vocab_file=str(dirpath / "vocab.txt"), do_lower_case=True)
    tok.save_pretrained(str(dirpath))
    cfg = BertConfig(vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=32, max_position_embeddings=64,
                     num_labels=num_labels)
    if id2label:
        cfg.id2label = id2label
        cfg.label2id = {v: k for k, v in id2label.items()}
    torch.manual_seed(0)
    BertForSequenceClassification(cfg).save_pretrained(str(dirpath), safe_serialization=True)


def _manifest(**kw) -> ModelManifest:
    base = dict(torch_version=torch.__version__, transformers_version=transformers.__version__,
                created_at=datetime.now(timezone.utc), base_model_revision="0" * 40,
                max_length=32)
    base.update(kw)
    return ModelManifest(**base)


@pytest.fixture
def ft_manifest(tmp_path):
    d = tmp_path / "ft_tiny"
    _tiny(d, 2, {0: "ham", 1: "spam"})
    m = _manifest(run_name="ft_tiny", kind="fine_tuned", base_model="tiny-bert",
                  files=manifest_files(d))
    p = d / "manifest.json"
    p.write_text(json.dumps(m.model_dump(mode="json")))
    return p


def test_fine_tuned_scorer_interface(ft_manifest):
    s = load_scorer(ft_manifest)
    assert (s.run_name, s.model_id, s.kind) == ("ft_tiny", "tiny-bert", "fine_tuned")
    texts = ["win a prize now !", "hi lunch ?", "", "x" * 1000]
    p = s.spam_probabilities(texts)
    assert len(p) == 4 and all(0.0 <= v <= 1.0 for v in p)
    # batching does not change scores
    single = [s.spam_probabilities([t])[0] for t in texts]
    assert p == pytest.approx(single, abs=1e-5)
    assert s.spam_probabilities([]) == []


def test_fine_tuned_hash_mismatch_rejected(ft_manifest):
    with open(ft_manifest.parent / "model.safetensors", "ab") as fh:
        fh.write(b"\0")
    with pytest.raises(ValueError, match="mismatch"):
        load_scorer(ft_manifest)


def test_zero_shot_scorer_with_tiny_nli(tmp_path):
    d = tmp_path / "nli_tiny"
    _tiny(d, 3, {0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"})
    m = _manifest(run_name="zs_tiny", kind="zero_shot", base_model=str(d),
                  prompt_template="This is {}.",
                  verbalizers={"spam": "an advertisement", "ham": "a conversation between friends"},
                  zero_shot_method=ZERO_SHOT_METHOD)
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(m.model_dump(mode="json")))
    s = load_scorer(p)
    assert s.kind == "zero_shot" and s.run_name == "zs_tiny"
    assert s.hypotheses["spam"] == "This is an advertisement."
    texts = ["win a prize now", "hi lunch", "call now " * 50]
    probs = s.spam_probabilities(texts)
    assert len(probs) == 3 and all(0 <= v <= 1 for v in probs)
    assert probs == pytest.approx([s.spam_probabilities([t])[0] for t in texts], abs=1e-5)


def test_zero_shot_manifest_rejects_bad_method(tmp_path):
    m = _manifest(run_name="zs_bad", kind="zero_shot", base_model="x", prompt_template="{}",
                  verbalizers={"spam": "a"}, zero_shot_method="something_else")
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(m.model_dump(mode="json")))
    with pytest.raises(ValueError):
        load_scorer(p)


def _cached(repo: str, rev: str) -> bool:
    snap = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub" / \
        ("models--" + repo.replace("/", "--")) / "snapshots" / rev
    return snap.is_dir()


ZS_MANIFEST = REPO / "artifacts" / "zero_shot_mobilebert_mnli" / "manifest.json"


@pytest.mark.skipif(not ZS_MANIFEST.exists(), reason="zero-shot manifest not generated")
def test_real_zero_shot_manifest_offline(monkeypatch):
    m = json.loads(ZS_MANIFEST.read_text())
    if not _cached(m["base_model"], m["base_model_revision"]):
        pytest.skip("pinned zero-shot weights not in the local HF cache (download once)")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    s = load_scorer(ZS_MANIFEST)
    assert s.model_id == "typeform/mobilebert-uncased-mnli"
    p = s.spam_probabilities(["Call now to claim your prize", "See you at lunch"])
    assert len(p) == 2 and all(0 <= v <= 1 for v in p)
