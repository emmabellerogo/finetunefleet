"""Runtime settings for the FineTuneFleet API, read once from the environment.

Secrets (``SUPABASE_SERVICE_KEY``, ``PREDICTION_HASH_KEY``) are held here but
are never logged and never appear in ``repr()``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Mapping, Optional


def _flag(env: Mapping[str, str], name: str) -> bool:
    return env.get(name, "").strip().lower() in {"1", "true", "yes"}


@dataclass(frozen=True)
class Settings:
    supabase_url: Optional[str] = None
    supabase_service_key: Optional[str] = field(default=None, repr=False)
    prediction_hash_key: Optional[bytes] = field(default=None, repr=False)
    fine_tuned_manifest: Optional[str] = None
    zero_shot_manifest: Optional[str] = None
    allowed_origins: List[str] = field(default_factory=lambda: ["*"])
    db_timeout_s: float = 5.0
    metrics_window: int = 1000
    # TEST/DEMO ONLY. Never the default; refused when running on Render.
    fake_mode: bool = False

    @property
    def supabase_configured(self) -> bool:
        return bool(self.supabase_url and self.supabase_service_key)

    @property
    def supabase_project_ref(self) -> Optional[str]:
        url = self.supabase_url or ""
        if url.startswith("https://") and ".supabase.co" in url:
            return url.split("//", 1)[1].split(".", 1)[0] or None
        return None

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "Settings":
        env = os.environ if env is None else env
        key = env.get("PREDICTION_HASH_KEY", "")
        origins = [o.strip() for o in env.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
        try:
            timeout = float(env.get("SUPABASE_TIMEOUT_S", "5"))
        except ValueError:
            timeout = 5.0
        return cls(
            supabase_url=env.get("SUPABASE_URL") or None,
            supabase_service_key=env.get("SUPABASE_SERVICE_KEY") or None,
            prediction_hash_key=key.encode("utf-8") if key else None,
            fine_tuned_manifest=env.get("FINE_TUNED_MANIFEST") or None,
            zero_shot_manifest=env.get("ZERO_SHOT_MANIFEST") or None,
            allowed_origins=origins or ["*"],
            db_timeout_s=timeout,
            fake_mode=_flag(env, "FTF_FAKE_MODELS"),
        )
