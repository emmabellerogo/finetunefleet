"""Load the SMS corpus into the Supabase ``documents`` table through Hugging Face ``datasets``.

    .venv/bin/python -m db.load            # dry run (default): build + check, no writes
    .venv/bin/python -m db.load --apply    # upsert dataset_versions + documents

This is the brief's loader entry point ("load it into the documents table via db/load.py").

1. ``shared.sms_data.load_records()`` rebuilds the frozen split from the checksum-verified
   raw file and checks it against ``data/splits/<dataset_version>.csv``.
2. The rows become a ``datasets.Dataset`` (shared/hf_dataset.py).
3. Its per-split counts must equal ``results/dataset/<dataset_version>.json``.
4. ``--apply`` upserts the rows with the same idempotent code as ``scripts/load_sms.py``
   (conflict on ``(dataset_version, source_line)``). The service-role key comes from the
   environment and is never printed.

Nothing is written to the repository: the split CSV and stats JSON are only read. Message
text is never printed. The raw archive must already be present: run
``python -m scripts.load_sms --download`` once if it is not.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List, Optional

from shared import sms_data as sd

STATS_DIR = sd.REPO_ROOT / "results" / "dataset"


def expected_counts(version: str) -> Dict[str, Dict[str, int]]:
    """{split: {"rows", "ham", "spam"}} from the committed stats file."""
    path = STATS_DIR / f"{version}.json"
    if not path.is_file():
        raise sd.DataIntegrityError(f"missing {path.relative_to(sd.REPO_ROOT)}")
    per_split = json.loads(path.read_text(encoding="utf-8"))["stats"]["per_split"]
    out = {}
    for split, e in per_split.items():
        ham, spam = int(e["rows"]["ham"]), int(e["rows"]["spam"])
        if ham + spam:  # e.g. "excluded" is listed with 0 rows
            out[split] = {"rows": ham + spam, "ham": ham, "spam": spam}
    return dict(sorted(out.items()))


def build(version: Optional[str] = None):
    """Return (dataset_version, documents Dataset, model DatasetDict) after all checks."""
    from shared.hf_dataset import build_documents_dataset, build_model_splits, split_counts

    records = sd.load_records(version)
    v = records[0].dataset_version
    docs = build_documents_dataset(records)
    got = split_counts(docs)
    want = expected_counts(v)
    if got != want:
        raise sd.DataIntegrityError(f"per-split counts differ from results/dataset/{v}.json")
    if len(docs) != sd.EXPECTED_ROWS:
        raise sd.DataIntegrityError(f"expected {sd.EXPECTED_ROWS} rows, built {len(docs)}")
    splits = build_model_splits(records)  # representatives; checks no group crosses splits
    return v, docs, splits


def rows_for_upload(docs) -> List[Dict[str, object]]:
    return [dict(r) for r in docs.to_list()]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--apply", action="store_true",
                    help="upsert dataset_versions + documents into Supabase (service-role key)")
    a = ap.parse_args(argv)
    from shared.hf_dataset import split_counts  # same helper build() uses for its count check

    try:
        version, docs, splits = build()
    except (sd.DataIntegrityError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"dataset_version : {version}")
    print(f"documents rows  : {len(docs)} (all rows; duplicates and excluded rows included)")
    for split, c in split_counts(docs).items():
        print(f"  {split:<18} rows={c['rows']:>5} ham={c['ham']:>5} spam={c['spam']:>4}")
    print("model splits (group representatives): "
          + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
    print("checks: split CSV, committed per-split counts, no group across splits: OK")
    if not a.apply:
        print("dry run: no database writes (use --apply to upsert into Supabase)")
        return 0
    from scripts.load_sms import apply_to_supabase

    apply_to_supabase(version, rows=rows_for_upload(docs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
