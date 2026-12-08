"""FTF_FAKE_MODELS: test/demo-only mode must be opt-in, labelled, and refused on Render."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.settings import Settings


def test_fake_mode_off_by_default():
    assert Settings.from_env({}).fake_mode is False


def test_fake_mode_refused_on_render(monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    with pytest.raises(RuntimeError, match="test-only"):
        create_app(settings=Settings(fake_mode=True, prediction_hash_key=b"k"))


def test_fake_mode_is_stamped_and_offline(monkeypatch):
    monkeypatch.delenv("RENDER", raising=False)
    s = Settings(fake_mode=True, prediction_hash_key=b"k",
                 supabase_url="https://x.supabase.co", supabase_service_key="would-be-real")
    app = create_app(settings=s)
    from api.db import InMemoryStore

    assert isinstance(app.state.store, InMemoryStore)  # never the real DB
    with TestClient(app) as c:
        body = c.post("/predict", json={"text": "free prize"}).json()
        assert body["run_name"].startswith("FAKE-") and body["model_id"].startswith("FAKE-")
        assert c.get("/version").json()["fine_tuned_run"].startswith("FAKE-")
        assert all(e["run_name"].startswith("FAKE-") for e in c.get("/experiments").json()["experiments"])
