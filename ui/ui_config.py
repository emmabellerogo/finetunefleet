"""Decide, from secrets and environment only, whether each backend is live or mock.

Pure Python (no Streamlit import) so it can be unit-tested.

Rules
-----
* ``FTF_UI_MOCK=1`` forces mock mode for everything.
* A backend whose secrets are missing (or still hold the ``secrets.toml.example``
  placeholder values) runs on labelled mock data so the UI can be built before
  the API and database exist.
* Mock mode is decided ONLY here, from configuration. A live backend that fails
  at runtime is reported as an outage and is never swapped for mock data.

The UI reads exactly three secrets: ``API_URL``, ``SUPABASE_URL`` and
``SUPABASE_ANON_KEY``. No privileged database key belongs in this tier.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Tuple

SECRET_KEYS: Tuple[str, ...] = ("API_URL", "SUPABASE_URL", "SUPABASE_ANON_KEY")
MOCK_ENV_VAR = "FTF_UI_MOCK"
_TRUTHY = {"1", "true", "yes", "on"}

# Fragments that only appear in the example file's placeholder values.
_PLACEHOLDER_FRAGMENTS = ("your-service", "your-project-ref", "your-anon-key", "<", "changeme")


def _is_placeholder(value: str) -> bool:
    low = value.lower()
    return any(frag in low for frag in _PLACEHOLDER_FRAGMENTS)


def _clean(secrets: Mapping[str, object], key: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (value, problem). ``problem`` is a plain-language reason or None."""
    raw = secrets.get(key) if secrets else None
    if raw is None or not str(raw).strip():
        return None, f"{key} is not set"
    value = str(raw).strip()
    if _is_placeholder(value):
        return None, f"{key} still holds the example placeholder value"
    return value, None


@dataclass(frozen=True)
class UiConfig:
    api_url: Optional[str]
    supabase_url: Optional[str]
    supabase_anon_key: Optional[str] = field(repr=False)
    api_mock: bool
    db_mock: bool
    forced_mock: bool
    reasons: Tuple[str, ...] = ()

    @property
    def any_mock(self) -> bool:
        return self.api_mock or self.db_mock

    @property
    def all_mock(self) -> bool:
        return self.api_mock and self.db_mock

    def banner_text(self) -> Optional[str]:
        """Text for the MOCK MODE banner, or None when everything is live."""
        if not self.any_mock:
            return None
        parts = []
        if self.api_mock:
            parts.append("predictions (Try It, Cost & Latency)")
        if self.db_mock:
            parts.append("experiment results (Leaderboard, Model Card metrics)")
        what = " and ".join(parts)
        why = (
            f"{MOCK_ENV_VAR}=1 is set"
            if self.forced_mock
            else "; ".join(self.reasons) or "configuration is incomplete"
        )
        return (
            f"MOCK MODE: {what} are made-up demo values, not real model output. "
            f"Reason: {why}. Every mock value is labelled MOCK."
        )


def resolve_config(secrets: Mapping[str, object], env: Mapping[str, str]) -> UiConfig:
    forced = str(env.get(MOCK_ENV_VAR, "")).strip().lower() in _TRUTHY
    api_url, api_problem = _clean(secrets, "API_URL")
    sb_url, sb_problem = _clean(secrets, "SUPABASE_URL")
    sb_key, key_problem = _clean(secrets, "SUPABASE_ANON_KEY")

    reasons = tuple(p for p in (api_problem, sb_problem, key_problem) if p)
    api_mock = forced or api_url is None
    db_mock = forced or sb_url is None or sb_key is None
    return UiConfig(
        api_url=api_url.rstrip("/") if api_url else None,
        supabase_url=sb_url,
        supabase_anon_key=sb_key,
        api_mock=api_mock,
        db_mock=db_mock,
        forced_mock=forced,
        reasons=reasons,
    )
