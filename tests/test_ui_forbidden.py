"""Guardrails: the UI tier holds no privileged key, no ML libraries, no SQL, no shared imports."""
from __future__ import annotations

import ast
import re
from pathlib import Path

UI_DIR = Path(__file__).resolve().parents[1] / "ui"
TEXT_SUFFIXES = {".py", ".md", ".toml", ".example", ".txt", ".cfg", ".json", ".yaml", ".yml"}

FORBIDDEN_SUBSTRINGS = [
    "service_role", "service-role", "SUPABASE_SERVICE_KEY", "SUPABASE_SERVICE_ROLE",
    "import torch", "from torch", "transformers",
]
SQL_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    r"\bselect\s+[\w\*,\s\.\"]+\s+from\s+\w",
    r"\binsert\s+into\b",
    r"\bupdate\s+\w+\s+set\b",
    r"\bdelete\s+from\b",
    r"\b(create|drop|alter)\s+table\b",
    r"\bselect\s+\*",
)]
FORBIDDEN_IMPORT_ROOTS = {"torch", "transformers", "shared", "pydantic", "psycopg2", "sqlalchemy"}


def _files():
    return [p for p in UI_DIR.rglob("*")
            if p.is_file() and (p.suffix in TEXT_SUFFIXES or p.name.endswith(".example"))
            and "__pycache__" not in p.parts]


def test_ui_files_exist():
    names = {p.name for p in _files()}
    assert {"app.py", "api_client.py", "data_access.py", "mock_data.py"} <= names


def test_no_forbidden_strings_in_ui():
    hits = []
    for path in _files():
        text = path.read_text(encoding="utf-8")
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in text:
                hits.append(f"{path.relative_to(UI_DIR)}: {bad}")
    assert not hits, hits


def test_no_sql_in_python_string_literals():
    hits = []
    for path in UI_DIR.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for pat in SQL_PATTERNS:
                    if pat.search(node.value):
                        hits.append(f"{path.relative_to(UI_DIR)}: {node.value[:60]!r}")
    assert not hits, hits


def test_no_sql_in_markdown_content():
    for path in UI_DIR.rglob("*.md"):
        text = path.read_text(encoding="utf-8")
        for pat in SQL_PATTERNS:
            assert not pat.search(text), f"{path}: {pat.pattern}"


def test_no_forbidden_imports():
    hits = []
    for path in UI_DIR.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots = [node.module.split(".")[0]]
            else:
                continue
            hits += [f"{path.relative_to(UI_DIR)}: {r}" for r in roots if r in FORBIDDEN_IMPORT_ROOTS]
    assert not hits, hits


def test_only_the_three_ui_secrets_are_read():
    keys = set()
    for path in UI_DIR.rglob("*.py"):
        keys |= set(re.findall(r"st\.secrets(?:\.get\(|\[)\s*[\"'](\w+)[\"']", path.read_text()))
    assert keys <= {"API_URL", "SUPABASE_URL", "SUPABASE_ANON_KEY"}


def test_no_real_secrets_file_committed_by_ui():
    real = UI_DIR / ".streamlit" / "secrets.toml"
    if real.exists():  # a developer's local file is allowed but must not be the example
        assert ".example" not in real.name
    example = (UI_DIR / ".streamlit" / "secrets.toml.example").read_text()
    for key in ("API_URL", "SUPABASE_URL", "SUPABASE_ANON_KEY"):
        assert key in example
    assert "your-anon-key" in example  # placeholder, not a real key
