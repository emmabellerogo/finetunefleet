"""Static check: the API's pinned requirements cover what its model-loading code needs.

Regression for the Render failure where /predict_zero_shot failed with ImportError:
transformers 4.44.2 requires `accelerate` for from_pretrained(..., low_cpu_mem_usage=True),
and api/requirements.txt did not install it. No imports of torch/transformers; file reads only.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SERVED_CODE = ["shared/zero_shot.py", "shared/inference.py", "shared/compression.py", "api"]


def _pins(path: Path) -> dict:
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        m = re.match(r"([A-Za-z0-9_.\-\[\]]+)\s*(==|<|>|<=|>=)?\s*(.*)", line)
        pins[m.group(1).split("[")[0].lower()] = (m.group(3) or "").strip()
    return pins


def _served_sources() -> str:
    out = []
    for rel in SERVED_CODE:
        p = REPO / rel
        files = sorted(p.rglob("*.py")) if p.is_dir() else [p]
        out += [f.read_text(encoding="utf-8") for f in files]
    return "\n".join(out)


def test_low_cpu_mem_usage_has_accelerate_in_api_requirements():
    assert "low_cpu_mem_usage=True" in _served_sources()
    pins = _pins(REPO / "api" / "requirements.txt")
    assert pins.get("accelerate") == "0.33.0"


def test_accelerate_is_pinned_once():
    # requirements-train.txt includes api/requirements.txt; it must not pin accelerate again.
    assert "accelerate" not in _pins(REPO / "requirements-train.txt")
