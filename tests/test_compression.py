"""Offline tests for int8-weight serving (shared/compression.py, shared/inference.py,
training/compress_eval.py).

Tiny randomly initialised DistilBERT / MobileBERT models are built from configs in tmp_path:
no download, no real weights, no SMS data, no test split.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from shared import compression as cz  # noqa: E402
from shared.contracts import ModelManifest  # noqa: E402
from shared.inference import load_scorer  # noqa: E402
from training import compress_eval as ce  # noqa: E402

RUN = "ft_tiny_distil_s0"
WORDS = ["win", "free", "prize", "call", "now", "hello", "see", "you", "later", "cash"]


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tiny_distilbert():
    from transformers import DistilBertConfig, DistilBertForSequenceClassification

    cfg = DistilBertConfig(vocab_size=5 + len(WORDS), dim=32, n_layers=2, n_heads=2, hidden_dim=64,
                           max_position_embeddings=64, num_labels=2, pad_token_id=0)
    torch.manual_seed(0)
    return DistilBertForSequenceClassification(cfg).eval()


@pytest.fixture
def artifact(tmp_path):
    """A tiny fine-tuned artifact in artifacts/<RUN>/: weights, tokenizer, hashed manifest."""
    from transformers import DistilBertTokenizerFast

    art = tmp_path / "artifacts" / RUN
    art.mkdir(parents=True)
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]) + "\n")
    DistilBertTokenizerFast(vocab_file=str(vocab)).save_pretrained(str(art))
    _tiny_distilbert().save_pretrained(str(art), safe_serialization=True)
    files = [{"path": p.name, "sha256": _sha(p), "bytes": p.stat().st_size}
             for p in sorted(art.iterdir()) if p.is_file()]
    m = ModelManifest(run_name=RUN, kind="fine_tuned", base_model="test/tiny",
                      base_model_revision="0" * 40, max_length=16, dataset_version="dv",
                      files=files, torch_version=torch.__version__,
                      transformers_version=transformers.__version__,
                      created_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
    (art / "manifest.json").write_text(m.model_dump_json(indent=2))
    return art


def _logits(model, ids):
    with torch.inference_mode():
        return model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits


IDS = torch.tensor([[2, 5, 6, 7, 3, 0], [2, 9, 10, 11, 12, 3]])


# --------------------------------------------------------------------------- quantization math
def test_quantize_rows_error_bound_range_and_zero_rows():
    torch.manual_seed(1)
    w = torch.randn(6, 9)
    w[2] = 0.0
    q, s = cz.quantize_rows(w)
    assert q.dtype == torch.int8 and s.shape == (6, 1)
    assert int(q.abs().max()) <= 127 and int(q[2].abs().max()) == 0 and float(s[2]) == 1.0
    assert torch.all((q.float() * s - w).abs() <= s / 2 + 1e-7)
    # The largest magnitude of every non-zero row maps to +-127.
    assert all(int(q[r].abs().max()) == 127 for r in (0, 1, 3, 4, 5))


def test_targets_exclude_classifier_and_respect_scope():
    model = _tiny_distilbert()
    lin = cz.targets(model, "linear")
    both = cz.targets(model, "linear+embedding")
    assert "classifier" not in lin and "pre_classifier" in lin
    assert set(lin.values()) == {"linear"}
    assert {k for k, v in both.items() if v == "embedding"} == {
        "distilbert.embeddings.word_embeddings", "distilbert.embeddings.position_embeddings"}
    with pytest.raises(ValueError, match="unknown compression scope"):
        cz.targets(model, "int4")


# --------------------------------------------------------------------------- loaders agree
@pytest.mark.parametrize("scope", cz.SCOPES)
def test_streaming_loader_equals_inplace_compression(artifact, scope):
    streamed = cz.load_compressed_from_safetensors(artifact, scope)
    full = transformers.AutoModelForSequenceClassification.from_pretrained(str(artifact))
    inplace = cz.compress_inplace(full, scope)
    assert cz.state_fingerprint(streamed) == cz.state_fingerprint(inplace)
    assert torch.equal(_logits(streamed, IDS), _logits(inplace, IDS))
    pos = streamed.distilbert.embeddings.position_ids
    assert torch.equal(pos, torch.arange(64).expand(1, -1))


@pytest.mark.parametrize("scope", cz.SCOPES)
def test_compressed_model_stays_close_to_fp32(artifact, scope):
    ref = transformers.AutoModelForSequenceClassification.from_pretrained(str(artifact)).eval()
    comp = cz.load_compressed_from_safetensors(artifact, scope)
    assert (_logits(comp, IDS) - _logits(ref, IDS)).abs().max() < 0.05
    assert type(comp.classifier) is torch.nn.Linear  # final layer stays fp32
    assert type(comp.pre_classifier).__name__ == "Int8Linear"


def test_streaming_loader_never_loads_the_fp32_model(artifact, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("from_pretrained would materialise the fp32 model")

    monkeypatch.setattr(transformers.AutoModelForSequenceClassification, "from_pretrained", boom)
    model = cz.load_compressed_from_safetensors(artifact, "linear+embedding")
    assert not any(t.is_meta for t in list(model.parameters()) + list(model.buffers()))
    sizes = cz.compressed_bytes(model)
    assert sizes["int8"] > sizes["float32"]  # most bytes are int8 now


def test_streaming_loader_refuses_mismatched_checkpoint(artifact):
    from safetensors.torch import load_file, save_file

    path = artifact / "model.safetensors"
    sd = load_file(str(path))
    sd.pop("classifier.bias")
    save_file(sd, str(path), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="differ from the model"):
        cz.load_compressed_from_safetensors(artifact, "linear")


def test_fingerprint_changes_when_a_weight_changes(artifact):
    a = cz.load_compressed_from_safetensors(artifact, "linear")
    b = cz.load_compressed_from_safetensors(artifact, "linear")
    assert cz.state_fingerprint(a) == cz.state_fingerprint(b)
    b.classifier.weight.data[0, 0] += 1.0
    assert cz.state_fingerprint(a) != cz.state_fingerprint(b)


def test_mobilebert_inplace_compression_runs_and_stays_close():
    from transformers import MobileBertConfig, MobileBertForSequenceClassification

    cfg = MobileBertConfig(vocab_size=40, hidden_size=32, embedding_size=16, num_hidden_layers=2,
                           num_attention_heads=2, intermediate_size=32, intra_bottleneck_size=16,
                           true_hidden_size=16, max_position_embeddings=64, num_labels=3)
    torch.manual_seed(0)
    model = MobileBertForSequenceClassification(cfg).eval()
    ids = torch.tensor([[1, 5, 6, 7, 2]])
    ref = _logits(model, ids).clone()
    cz.compress_inplace(model, "linear+embedding")
    assert not any(type(m) is torch.nn.Linear for n, m in model.named_modules() if n != "classifier")
    assert (_logits(model, ids) - ref).abs().max() < 0.05


# --------------------------------------------------------------------------- derived manifests
def _derived(artifact, scope, fingerprint=None):
    if fingerprint is None:
        fingerprint = cz.state_fingerprint(cz.load_compressed_from_safetensors(artifact, scope))
    m = ce.derived_manifest(artifact / "manifest.json", scope, fingerprint, commit="c" * 40)
    out = artifact.parent / ce.derived_name(RUN) / "manifest.json"
    out.parent.mkdir()
    out.write_text(json.dumps(m, indent=2))
    return out


def test_derived_manifest_serves_the_validated_compressed_model(artifact):
    texts = ["win free cash now", "see you later"]
    direct = load_scorer(artifact / "manifest.json", compression="linear")
    scorer = load_scorer(_derived(artifact, "linear"))
    assert scorer.run_name == RUN + "__int8" and scorer.parent_run == RUN
    assert scorer.spam_probabilities(texts) == direct.spam_probabilities(texts)
    original = load_scorer(artifact / "manifest.json")  # the evaluated path is unchanged
    assert original.run_name == RUN and getattr(original, "compression", None) is None


def test_derived_manifest_refuses_a_different_fingerprint(artifact):
    with pytest.raises(ValueError, match="fingerprint"):
        load_scorer(_derived(artifact, "linear", fingerprint="0" * 64))


def test_derived_manifest_refuses_a_changed_parent(artifact):
    path = _derived(artifact, "linear")
    parent = artifact / "manifest.json"
    parent.write_text(parent.read_text() + "\n")
    with pytest.raises(ValueError, match="parent manifest"):
        load_scorer(path)


def test_derived_manifest_records_the_change(artifact):
    m = json.loads(_derived(artifact, "linear+embedding").read_text())
    spec = m["hyperparams"]["runtime_compression"]
    assert spec["method"] == cz.METHOD and spec["scope"] == "linear+embedding"
    assert spec["parent_run"] == RUN and spec["compute_dtype"] == "float32"
    assert spec["parent_manifest_sha256"] == _sha(artifact / "manifest.json")
    assert m["files"] == json.loads((artifact / "manifest.json").read_text())["files"]


# --------------------------------------------------------------------------- pre-registered rule
def _f(dis=0, delta=0.0, ci=(-0.01, 0.01)):
    return {"label_disagreements": dis, "delta_f1_compressed_minus_original": delta, "delta_ci": list(ci)}


@pytest.mark.parametrize("f, ok", [
    (_f(), True), (_f(dis=3), True), (_f(dis=4), False),
    (_f(delta=0.01, ci=(0.0, 0.02)), True), (_f(delta=-0.011, ci=(-0.03, 0.0)), False),
    (_f(delta=0.005, ci=(0.001, 0.01)), False),
])
def test_gate(f, ok):
    assert ce.passes(f) is ok


def test_choose_prefers_most_compressed_passing_candidate():
    good, bad = _f(), _f(dis=9)
    assert ce.choose({"linear+embedding": good, "linear": good}) == "linear+embedding"
    assert ce.choose({"linear+embedding": bad, "linear": good}) == "linear"
    assert ce.choose({"linear+embedding": bad, "linear": bad}) is None


def test_fidelity_counts_disagreements_and_delta():
    labels = [1, 1, 0, 0, 0, 1]
    orig = [0.9, 0.8, 0.1, 0.2, 0.4, 0.7]
    comp = [0.9, 0.4, 0.1, 0.2, 0.6, 0.7]  # two flips
    f = ce.fidelity(labels, orig, comp, 0.5)
    assert f["label_disagreements"] == 2 and f["n_examples"] == 6
    assert abs(f["max_abs_prob_diff"] - 0.4) < 1e-12
    assert f["delta_f1_compressed_minus_original"] < 0


def test_run_refuses_uncommitted_preregistration(monkeypatch):
    class R:
        def __init__(self, code):
            self.returncode, self.stdout = code, ""

    monkeypatch.setattr(ce, "_git", lambda *a: R(1))
    with pytest.raises(SystemExit, match="not committed"):
        ce.preregistration_commit()
