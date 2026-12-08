"""Write ui/.streamlit/secrets.toml for LOCAL dashboard runs, without printing any value.

    .venv/bin/python -m scripts.make_ui_secrets --api-url http://127.0.0.1:8000

Copies exactly two values from the git-ignored .env: SUPABASE_URL and SUPABASE_ANON_KEY.
API_URL comes from --api-url. Nothing else is written: in particular the service-role
key is never copied, and the script refuses to run if the "anon" key looks privileged.

Safety rules
  * The anon key must be a Supabase JWT whose payload says role "anon", or a
    publishable key (sb_publishable_...). A service-role JWT, a secret key
    (sb_secret_...), or a value equal to SUPABASE_SERVICE_KEY is refused.
  * The output path is ui/.streamlit/secrets.toml, which .gitignore covers. The
    script refuses to write anywhere else.
  * An existing secrets.toml that holds only the example placeholders is replaced.
    One holding other values is kept unless --replace is given. No backup copy is
    made, because a backup would not be git-ignored.
  * The file is created with permissions 600. Only key names are printed.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = REPO_ROOT / ".env"
OUT_PATH = REPO_ROOT / "ui" / ".streamlit" / "secrets.toml"
GITIGNORE_ENTRY = "ui/.streamlit/secrets.toml"
PLACEHOLDERS = ("your-service", "your-project-ref", "your-anon-key")


def parse_env(text: str) -> dict:
    out = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key.strip()] = value
    return out


def jwt_role(token: str):
    parts = token.split(".")
    if len(parts) != 3:
        return None
    try:
        payload = parts[1] + "=" * (-len(parts[1]) % 4)
        return json.loads(base64.urlsafe_b64decode(payload)).get("role")
    except (ValueError, json.JSONDecodeError, AttributeError):
        return None


def check_anon_key(anon: str, service: str) -> None:
    if not anon:
        raise SystemExit("SUPABASE_ANON_KEY is not set in .env")
    if service and anon == service:
        raise SystemExit("SUPABASE_ANON_KEY equals SUPABASE_SERVICE_KEY; refusing (UI gets anon only)")
    if anon.startswith("sb_secret_"):
        raise SystemExit("SUPABASE_ANON_KEY is a secret key (sb_secret_...); refusing")
    if anon.startswith("sb_publishable_"):
        return
    role = jwt_role(anon)
    if role != "anon":
        raise SystemExit(f"SUPABASE_ANON_KEY is not an anon key (JWT role: {role or 'unreadable'}); refusing")


def check_url(name: str, value: str, local_ok: bool) -> None:
    u = urlparse(value)
    if u.scheme not in ("https", "http") or not u.netloc:
        raise SystemExit(f"{name} is not an http(s) URL")
    if u.scheme == "http" and not (local_ok and u.hostname in ("127.0.0.1", "localhost")):
        raise SystemExit(f"{name} must use https unless it points at localhost")


def toml_str(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def existing_is_placeholder_only(path: Path) -> bool:
    values = re.findall(r'^\s*\w+\s*=\s*"([^"]*)"', path.read_text(encoding="utf-8"), re.M)
    return all(any(p in v for p in PLACEHOLDERS) for v in values)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--api-url", required=True, help="e.g. http://127.0.0.1:8000")
    ap.add_argument("--replace", action="store_true",
                    help="overwrite an existing secrets.toml that holds non-placeholder values")
    a = ap.parse_args(argv)

    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    if GITIGNORE_ENTRY not in (line.strip() for line in gitignore):
        raise SystemExit(f".gitignore does not list {GITIGNORE_ENTRY}; refusing to write secrets")
    if not ENV_PATH.is_file():
        raise SystemExit(".env not found at the repository root")

    env = parse_env(ENV_PATH.read_text(encoding="utf-8"))
    sb_url = env.get("SUPABASE_URL", "")
    anon = env.get("SUPABASE_ANON_KEY", "")
    check_url("SUPABASE_URL", sb_url, local_ok=False)
    check_url("--api-url", a.api_url, local_ok=True)
    check_anon_key(anon, env.get("SUPABASE_SERVICE_KEY", ""))

    if OUT_PATH.exists() and not a.replace and not existing_is_placeholder_only(OUT_PATH):
        raise SystemExit("ui/.streamlit/secrets.toml already holds non-placeholder values; "
                         "re-run with --replace to overwrite it (no backup is made)")

    body = (
        "# LOCAL dashboard secrets, written by scripts/make_ui_secrets.py. Git-ignored.\n"
        "# Anon key only; never put a privileged database key here.\n"
        f"API_URL = {toml_str(a.api_url.rstrip('/'))}\n"
        f"SUPABASE_URL = {toml_str(sb_url)}\n"
        f"SUPABASE_ANON_KEY = {toml_str(anon)}\n"
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(OUT_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(body)
    os.chmod(OUT_PATH, 0o600)
    print("wrote ui/.streamlit/secrets.toml (mode 600) with keys: API_URL, SUPABASE_URL, "
          "SUPABASE_ANON_KEY (anon role verified; values not shown)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
