"""GET /experiments, /metrics, /healthz, /version."""
from __future__ import annotations

import pytest

from api.models import ModelRegistry
from api.settings import Settings
from shared.schemas import ExperimentsResponse, Health, MetricsResponse, Version
from tests.conftest import FT_RUN, FT_RUN_2, ZS_RUN


def test_leaderboard_validation_sorted_desc(client):
    r = client.get("/experiments", params={"split": "validation"})
    assert r.status_code == 200
    body = ExperimentsResponse.model_validate(r.json())
    assert body.split == "validation" and body.sort_by == "f1_spam"
    assert [e.run_name for e in body.experiments] == [FT_RUN, FT_RUN_2, ZS_RUN]
    f1s = [e.f1_spam.value for e in body.experiments]
    assert f1s == sorted(f1s, reverse=True)
    assert all(e.split == "validation" for e in body.experiments)
    assert body.experiments[0].f1_spam.ci_low < body.experiments[0].f1_spam.value
    assert body.experiments[0].is_selected is True
    assert [(c.run_a, c.run_b, c.split) for c in body.comparisons] == [(FT_RUN, ZS_RUN, "validation")]


def test_leaderboard_test_split_kept_separate(client):
    val = client.get("/experiments", params={"split": "validation"}).json()
    test = client.get("/experiments", params={"split": "test"}).json()
    assert test["split"] == "test"
    assert [e["run_name"] for e in test["experiments"]] == [FT_RUN, ZS_RUN]  # no FT_RUN_2 test row
    assert all(e["split"] == "test" for e in test["experiments"])
    assert test["experiments"][0]["f1_spam"]["value"] == pytest.approx(0.89)
    assert val["experiments"][0]["f1_spam"]["value"] == pytest.approx(0.93)
    assert [c["delta"] for c in test["comparisons"]] == [pytest.approx(0.37)]


def test_leaderboard_default_and_bad_split(client):
    assert client.get("/experiments").json()["split"] == "validation"
    for bad in ("train", "adversarial_local", "all"):
        r = client.get("/experiments", params={"split": bad})
        assert r.status_code == 422 and r.json()["error_code"] == "invalid_input"


@pytest.mark.parametrize("path", ["/experiments", "/metrics"])
def test_read_endpoints_db_outage_503(client, path):
    client.store.fail_reads = True
    r = client.get(path)
    assert r.status_code == 503
    assert r.json() == {"error_code": "database_unavailable", "detail": r.json()["detail"], "retryable": True}


def test_metrics_aggregates_predictions(client):
    for t in ["free win", "hi mum", "free cash", "lunch?"]:
        assert client.post("/predict", json={"text": t}).status_code == 200
    assert client.post("/predict_zero_shot", json={"text": "hi"}).status_code == 200
    body = MetricsResponse.model_validate(client.get("/metrics").json())
    by = {e.endpoint: e for e in body.endpoints}
    assert by["predict"].n_predictions == 4 and by["predict"].spam_rate == pytest.approx(0.5)
    assert by["predict"].run_name == FT_RUN
    assert by["predict"].latency_ms_p50 is not None and by["predict"].latency_ms_p95 >= by["predict"].latency_ms_p50
    assert by["predict_zero_shot"].n_predictions == 1 and by["predict_zero_shot"].spam_rate == 0.0
    assert body.window.startswith("last ") and body.uptime_s >= 0


def test_metrics_empty(client):
    body = client.get("/metrics").json()
    assert all(e["n_predictions"] == 0 and e["spam_rate"] is None for e in body["endpoints"])


def test_healthz_ok(client):
    h = Health.model_validate(client.get("/healthz").json())
    assert h.status == "ok" and h.supabase is True
    assert h.fine_tuned.loaded and h.fine_tuned.experiment_id == 1 and h.fine_tuned.run_name == FT_RUN
    assert h.zero_shot.experiment_id == 2


def test_healthz_degraded_when_db_down(client):
    client.store.fail_reads = True
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "degraded" and r.json()["supabase"] is False


def test_healthz_degraded_when_model_missing(make_client, store, settings, scorers):
    c = make_client(ModelRegistry.from_scorers(scorers["fine_tuned"], None), store, settings)
    h = c.get("/healthz").json()
    assert h["status"] == "degraded"
    assert h["zero_shot"]["loaded"] is False and h["zero_shot"]["error"]
    assert h["fine_tuned"]["loaded"] is True


def test_healthz_never_500_with_unconfigured_everything():
    """Production defaults with no env at all: no models, no Supabase."""
    from fastapi.testclient import TestClient

    from api.main import create_app

    with TestClient(create_app(settings=Settings())) as c:
        r = c.get("/healthz")
        assert r.status_code == 200 and r.json()["status"] == "degraded"
        assert r.json()["fine_tuned"]["error"] == "manifest path not configured"
        assert c.post("/predict", json={"text": "hi"}).status_code == 503
        assert c.get("/experiments").status_code == 503
        assert c.get("/version").status_code == 200


def test_manifest_load_failure_is_isolated(tmp_path, store, settings):
    """A broken manifest marks only that slot failed (no torch needed)."""
    reg = ModelRegistry.from_manifests(str(tmp_path / "missing.json"), None)
    reg.load_all()
    assert reg.slots["predict"].loaded is False
    assert reg.slots["predict"].error.startswith("load failed:")
    assert reg.slots["predict_zero_shot"].error == "manifest path not configured"


def test_version(client, monkeypatch):
    monkeypatch.setenv("RENDER_GIT_COMMIT", "0123456789abcdef")
    v = Version.model_validate(client.get("/version").json())
    assert v.git_sha == "0123456"
    assert v.fine_tuned_run == FT_RUN and v.zero_shot_run == ZS_RUN
    assert v.supabase_project_ref == "abcdefghijklmnop"
    assert v.torch_version and v.transformers_version  # version string or 'not installed'


def test_version_does_not_import_torch(client):
    import sys

    already = "torch" in sys.modules
    client.get("/version")
    assert already or "torch" not in sys.modules


def test_unknown_route_is_not_found(client):
    r = client.get("/nope")
    assert r.status_code == 404 and r.json()["error_code"] == "not_found"
