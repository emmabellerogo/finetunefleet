"""LIVE Supabase round-trip. Skipped unless explicitly enabled.

Requires SUPABASE_URL + SUPABASE_SERVICE_KEY AND FTF_ALLOW_LIVE_DB=1, and the
002 migration applied with at least one experiments row. Writes ONE
predictions row with source='test' (a hash of a fixed string, never real user
text) and deletes it again.
"""
from __future__ import annotations

import os
import uuid

import pytest

from tests.conftest import has_supabase_creds

pytestmark = pytest.mark.skipif(
    not (has_supabase_creds() and os.environ.get("FTF_ALLOW_LIVE_DB") == "1"),
    reason="live DB test: needs SUPABASE_URL, SUPABASE_SERVICE_KEY and FTF_ALLOW_LIVE_DB=1",
)


def test_live_roundtrip():
    from api.db import SupabaseStore
    from shared.contracts import HASH_SCHEME, input_hash

    store = SupabaseStore(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])
    assert store.ping()
    exps = store.list_experiments()
    if not exps:
        pytest.skip("experiments table is empty; publish results first")
    store.list_evaluations("validation")
    store.list_comparisons("validation")
    exp = exps[0]
    endpoint = "predict" if exp["kind"] == "fine_tuned" else "predict_zero_shot"
    row = dict(experiment_id=exp["id"], endpoint=endpoint, request_id=uuid.uuid4(),
               input_hash=input_hash("roundtrip-fixture", b"roundtrip-test-key"), hash_scheme=HASH_SCHEME,
               input_char_len=17, label=0, label_name="ham", spam_probability=0.01, latency_ms=1.0,
               source="test")
    (pid,) = store.insert_predictions([row])
    try:
        recent = store.recent_predictions(50)
        assert any(r["experiment_id"] == exp["id"] for r in recent)
    finally:
        store._db().table("predictions").delete().eq("id", pid).execute()
