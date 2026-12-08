"""Repository layer: fakes, error masking, secret hygiene (offline)."""
from __future__ import annotations

import uuid

import pytest

from api.db import (
    PREDICTION_COLUMNS,
    InMemoryStore,
    Store,
    StoreError,
    SupabaseStore,
    UnconfiguredStore,
    build_store,
)
from api.settings import Settings


def _row(experiment_id=1, **kw):
    r = dict(experiment_id=experiment_id, endpoint="predict", request_id=uuid.uuid4(), input_hash="ab" * 32,
             hash_scheme="hmac-sha256-v1", input_char_len=5, label=0, label_name="ham",
             spam_probability=0.1, latency_ms=3.0, source="test")
    r.update(kw)
    return r


def test_implementations_satisfy_protocol():
    assert isinstance(InMemoryStore(), Store)
    assert isinstance(UnconfiguredStore(), Store)
    assert isinstance(SupabaseStore("https://x.supabase.co", "k"), Store)


def test_inmemory_batch_insert_is_atomic():
    s = InMemoryStore()
    s.add_experiment("a", "fine_tuned")
    with pytest.raises(StoreError):
        s.insert_predictions([_row(1), _row(999)])  # second violates FK
    assert s.predictions == []
    assert s.insert_predictions([_row(1), _row(1)]) == [1, 2]


def test_prediction_rows_must_not_carry_extra_columns():
    s = InMemoryStore()
    s.add_experiment("a", "fine_tuned")
    with pytest.raises(ValueError):
        s.insert_predictions([{**_row(), "text": "hello"}])
    assert "text" not in PREDICTION_COLUMNS


def test_unconfigured_store_always_fails():
    s = UnconfiguredStore()
    assert s.ping() is False
    with pytest.raises(StoreError):
        s.list_experiments()
    with pytest.raises(StoreError):
        s.insert_predictions([_row()])


def test_build_store_choice():
    assert isinstance(build_store(Settings()), UnconfiguredStore)
    st = build_store(Settings(supabase_url="https://x.supabase.co", supabase_service_key="k"))
    assert isinstance(st, SupabaseStore)


class _ExplodingClient:
    """Mimics a supabase client whose request raises with row data in the message."""

    def table(self, _name):
        return self

    def __getattr__(self, _name):
        def _chain(*_a, **_k):
            return self
        return _chain

    def execute(self):
        raise RuntimeError('Failing row contains (SECRET-ROW-VALUE, service_key=sk-123)')


def test_supabase_errors_are_masked(monkeypatch):
    s = SupabaseStore("https://x.supabase.co", "sk-123")
    monkeypatch.setattr(s, "_db", lambda: _ExplodingClient())
    with pytest.raises(StoreError) as ei:
        s.insert_predictions([_row()])
    assert "SECRET-ROW-VALUE" not in str(ei.value) and "sk-123" not in str(ei.value)
    assert ei.value.__cause__ is None and ei.value.__suppress_context__
    assert s.ping() is False


def test_supabase_insert_row_count_checked(monkeypatch):
    class _Resp:
        data = [{"id": 7}]

    class _Client(_ExplodingClient):
        def execute(self):
            return _Resp()

    s = SupabaseStore("https://x.supabase.co", "k")
    monkeypatch.setattr(s, "_db", lambda: _Client())
    assert s.insert_predictions([_row()]) == [7]
    with pytest.raises(StoreError):
        s.insert_predictions([_row(), _row()])


def test_secrets_not_in_repr():
    st = Settings(supabase_url="https://x.supabase.co", supabase_service_key="sk-SECRET",
                  prediction_hash_key=b"hk-SECRET")
    assert "SECRET" not in repr(st)
    assert "sk-SECRET" not in repr(SupabaseStore("https://x.supabase.co", "sk-SECRET"))


def test_settings_from_env():
    st = Settings.from_env({"SUPABASE_URL": "https://ref123.supabase.co", "SUPABASE_SERVICE_KEY": "k",
                            "PREDICTION_HASH_KEY": "abc", "ALLOWED_ORIGINS": "https://a.app, https://b.app",
                            "FINE_TUNED_MANIFEST": "artifacts/ft/manifest.json"})
    assert st.supabase_project_ref == "ref123"
    assert st.prediction_hash_key == b"abc"
    assert st.allowed_origins == ["https://a.app", "https://b.app"]
    assert st.fake_mode is False
    assert Settings.from_env({}).prediction_hash_key is None
