"""Shared pytest fixtures.

API tests build the app through ``api.main.create_app(registry, store, settings)``
with fake scorers and an in-memory store, so they run fully offline: no
network, no Supabase, no model weights, no torch import.
"""
from __future__ import annotations

import os
from typing import List, Optional

import pytest

TEST_HASH_KEY = b"test-only-hash-key-not-a-secret"


def has_supabase_creds() -> bool:
    return bool(os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_KEY"))


class RecordingScorer:
    """Fake scorer: deterministic probability, records how often it ran."""

    def __init__(self, kind: str, run_name: str, prob: float = 0.9, model_id: str = "fake/model",
                 raises: Optional[Exception] = None):
        self.kind, self.run_name, self.model_id = kind, run_name, model_id
        self.prob, self.raises = prob, raises
        self.n_texts = 0

    def spam_probabilities(self, texts: List[str]) -> List[float]:
        if self.raises is not None:
            raise self.raises
        self.n_texts += len(texts)
        # Depends on the input so a cached/precomputed answer would be visible.
        return [self.prob if "spam" in t.lower() or "free" in t.lower() else 1 - self.prob for t in texts]


FT_RUN = "ft-distilbert-lr3e-5-s1"
FT_RUN_2 = "ft-distilbert-lr5e-5-s1"
ZS_RUN = "zs-flan-t5-small"


@pytest.fixture
def store():
    from api.db import InMemoryStore

    s = InMemoryStore()
    ft = s.add_experiment(FT_RUN, "fine_tuned", is_selected=True, is_deployed=True, seed=1,
                          hyperparams={"lr": 3e-5})
    zs = s.add_experiment(ZS_RUN, "zero_shot", is_deployed=True)
    ft2 = s.add_experiment(FT_RUN_2, "fine_tuned", seed=1, hyperparams={"lr": 5e-5})
    # validation leaderboard (deliberately inserted out of order)
    s.add_evaluation(zs, "validation", 0.55)
    s.add_evaluation(ft2, "validation", 0.91)
    s.add_evaluation(ft, "validation", 0.93)
    # test rows: only selected FT + baseline, different numbers than validation
    s.add_evaluation(ft, "test", 0.89)
    s.add_evaluation(zs, "test", 0.52)
    s.add_comparison("validation", ft, zs, 0.38, 0.30, 0.45)
    s.add_comparison("test", ft, zs, 0.37, 0.29, 0.44)
    return s


@pytest.fixture
def scorers():
    return {
        "fine_tuned": RecordingScorer("fine_tuned", FT_RUN, prob=0.97, model_id="distilbert-base-uncased"),
        "zero_shot": RecordingScorer("zero_shot", ZS_RUN, prob=0.7, model_id="google/flan-t5-small"),
    }


@pytest.fixture
def settings():
    from api.settings import Settings

    return Settings(
        supabase_url="https://abcdefghijklmnop.supabase.co",
        supabase_service_key=None,
        prediction_hash_key=TEST_HASH_KEY,
        allowed_origins=["http://localhost:8501"],
    )


@pytest.fixture
def make_client():
    """Factory: make_client(registry, store, settings) -> started TestClient."""
    from fastapi.testclient import TestClient

    from api.main import create_app

    clients = []

    def _make(registry, store, settings):
        c = TestClient(create_app(registry=registry, store=store, settings=settings))
        c.__enter__()  # run lifespan (resolves experiment ids)
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client, scorers, store, settings):
    from api.models import ModelRegistry

    registry = ModelRegistry.from_scorers(scorers["fine_tuned"], scorers["zero_shot"])
    c = make_client(registry, store, settings)
    c.store, c.scorers, c.registry = store, scorers, registry
    return c
