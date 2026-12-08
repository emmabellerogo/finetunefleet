"""Regression: frozen reference inputs through POST /predict give the recorded outputs.

Brief (Product 6, Pytest Tests): "a regression test that a frozen reference input produces a
stable output". The model /predict actually serves (today the int8-weight variant
ft_distilbert_lr5e-5_bs32_ep3_s42__int8, rebuilt from the evaluated weights, which are
hash-checked, and its fingerprint checked) is served by the real FastAPI app; only the database is the in-memory store, so nothing is
written to Supabase.

Skips (with the reason) when the reference has not been recorded yet or the weights are not
present (e.g. in CI, where weights are never downloaded). Fails when:
* the inputs file changed since the reference was recorded;
* the served model's manifest differs from the one the reference was recorded with
  (re-record deliberately with scripts/make_regression_reference.py --replace);
* any label differs, or any probability moves by more than the recorded tolerance.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures"
INPUTS = FIXTURES / "regression_inputs.json"
REFERENCE = FIXTURES / "regression_reference.json"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_inputs_are_synthetic_and_unique():
    items = json.loads(INPUTS.read_text(encoding="utf-8"))["inputs"]
    assert len(items) >= 6
    assert len({i["id"] for i in items}) == len(items)
    assert all(i["text"].strip() for i in items)


@pytest.fixture(scope="module")
def reference():
    if not REFERENCE.is_file():
        pytest.skip("no regression reference yet: run python -m scripts.make_regression_reference")
    return json.loads(REFERENCE.read_text(encoding="utf-8"))


def test_reference_matches_inputs_and_served_model(reference):
    from scripts.deploy_artifacts import served_manifest_paths
    from shared.inference import load_manifest

    assert reference["inputs_sha256"] == _sha(INPUTS), "inputs changed after the reference was recorded"
    served = served_manifest_paths()["fine_tuned"]
    assert reference["manifest_path"] == str(served.relative_to(REPO)) and \
        reference["run_name"] == load_manifest(served).run_name, (
        "the served model changed; re-record with scripts/make_regression_reference.py --replace")
    manifest = REPO / reference["manifest_path"]
    assert _sha(manifest) == reference["manifest_sha256"], "the served model's manifest changed"


@pytest.fixture(scope="module")
def live_client(reference):
    pytest.importorskip("torch")
    from fastapi.testclient import TestClient

    from api.db import InMemoryStore
    from api.main import create_app
    from api.models import ModelRegistry
    from api.settings import Settings
    from shared.inference import load_manifest, load_scorer, verify_manifest_files, weights_dir

    manifest_path = REPO / reference["manifest_path"]
    try:
        verify_manifest_files(load_manifest(manifest_path), weights_dir(manifest_path))
    except (FileNotFoundError, ValueError):
        pytest.skip("fine-tuned weights not present locally (fetch them with scripts.deploy_artifacts)")
    import torch

    torch.set_num_threads(reference.get("torch_threads", 1))
    scorer = load_scorer(manifest_path)
    store = InMemoryStore()
    store.add_experiment(scorer.run_name, "fine_tuned", is_selected=True)
    registry = ModelRegistry.from_scorers(scorer, None, thresholds=(scorer.decision_threshold, 0.5))
    settings = Settings(prediction_hash_key=b"regression-test-key-not-a-secret",
                        allowed_origins=["http://localhost:8501"])
    with TestClient(create_app(registry=registry, store=store, settings=settings)) as c:
        c.store = store
        yield c


def test_frozen_inputs_give_recorded_outputs(reference, live_client):
    items = {i["id"]: i["text"] for i in json.loads(INPUTS.read_text(encoding="utf-8"))["inputs"]}
    tol = float(reference["tolerance_abs"])
    for expected in reference["outputs"]:
        r = live_client.post("/predict", json={"text": items[expected["id"]], "source": "test"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["run_name"] == reference["run_name"]
        assert body["label"] == expected["label"], expected["id"]
        assert abs(body["spam_probability"] - expected["spam_probability"]) <= tol, expected["id"]
    # Every call was logged, and no row carries the input text.
    assert len(live_client.store.predictions) == len(reference["outputs"])
    for row in live_client.store.predictions:
        assert all(items_text not in map(str, row.values()) for items_text in items.values())
