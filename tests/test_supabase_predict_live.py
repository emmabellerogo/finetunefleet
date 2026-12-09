"""LIVE: one real POST /predict writes a predictions row joined to its experiments row.

Brief (Product 6, Pytest Tests): "a Supabase test that confirms each /predict call writes a
row joined to an experiments row". Skipped unless explicitly enabled:

    FTF_ALLOW_LIVE_DB=1 plus SUPABASE_URL, SUPABASE_SERVICE_KEY and PREDICTION_HASH_KEY in
    the environment, the fine-tuned weights present locally, and the experiments row for
    the served run already published.

What it does: serves the model /predict really serves (the int8-weight variant
ft_distilbert_lr5e-5_bs32_ep3_s42__int8, built from the hash-checked evaluated weights) through the real
FastAPI app against the REAL Supabase project, posts one synthetic message with
source='test', then reads that predictions row back with a PostgREST join to experiments
and checks the join. The row is deleted afterwards. The message text is not stored
anywhere: the row holds only its keyed hash and length.

This is evidence for the cloud data layer only when it is run against the live project;
record the date and the pass line when you do.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import pytest

from tests.conftest import has_supabase_creds

REPO = Path(__file__).resolve().parents[1]
SYNTHETIC_TEXT = "Live round-trip check: please confirm the meeting moved to 3pm."

pytestmark = pytest.mark.skipif(
    not (has_supabase_creds() and os.environ.get("FTF_ALLOW_LIVE_DB") == "1"
         and os.environ.get("PREDICTION_HASH_KEY")),
    reason="live DB test: needs SUPABASE_URL, SUPABASE_SERVICE_KEY, PREDICTION_HASH_KEY "
           "and FTF_ALLOW_LIVE_DB=1",
)


def _served_manifest() -> Path:
    from scripts.deploy_artifacts import served_manifest_paths

    return served_manifest_paths()["fine_tuned"]


def test_predict_writes_row_joined_to_experiment():
    pytest.importorskip("torch")
    from fastapi.testclient import TestClient

    from api.db import SupabaseStore
    from api.main import create_app
    from api.models import ModelRegistry
    from api.settings import Settings
    from shared.inference import load_manifest, load_scorer, verify_manifest_files, weights_dir

    manifest_path = _served_manifest()
    try:
        verify_manifest_files(load_manifest(manifest_path), weights_dir(manifest_path))
    except (FileNotFoundError, ValueError):
        pytest.skip("fine-tuned weights not present locally")

    settings = dataclasses.replace(Settings.from_env(), fake_mode=False)  # real models only
    store = SupabaseStore(settings.supabase_url, settings.supabase_service_key,
                          timeout_s=settings.db_timeout_s)
    exp = store.get_experiment(load_manifest(manifest_path).run_name)
    if exp is None:
        pytest.skip("the served run has no experiments row yet; publish results first")

    scorer = load_scorer(manifest_path)
    registry = ModelRegistry.from_scorers(scorer, None, thresholds=(scorer.decision_threshold, 0.5))
    pid = None
    with TestClient(create_app(registry=registry, store=store, settings=settings)) as c:
        try:
            r = c.post("/predict", json={"text": SYNTHETIC_TEXT, "source": "test"})
            assert r.status_code == 200, r.json().get("error_code")
            body = r.json()
            pid = body["prediction_id"]
            assert body["logged"] is True and body["experiment_id"] == exp["id"]

            res = (store._db().table("predictions")
                   .select("id, endpoint, source, input_char_len, experiment_id, "
                           "experiments(id, run_name, kind)")
                   .eq("id", pid).execute())
            assert len(res.data) == 1
            row = res.data[0]
            assert row["endpoint"] == "predict" and row["source"] == "test"
            assert row["input_char_len"] == len(SYNTHETIC_TEXT)
            joined = row["experiments"]
            assert joined["id"] == row["experiment_id"] == exp["id"]
            assert joined["run_name"] == scorer.run_name and joined["kind"] == "fine_tuned"
            assert SYNTHETIC_TEXT not in json.dumps(row)
        finally:
            if pid is not None:
                store._db().table("predictions").delete().eq("id", pid).execute()
