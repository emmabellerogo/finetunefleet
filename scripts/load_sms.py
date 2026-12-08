"""Build, check and (optionally) upload the SMS Spam Collection split.

    .venv/bin/python -m scripts.load_sms                # dry run (default, offline)
    .venv/bin/python -m scripts.load_sms --download     # fetch the archive if missing
    .venv/bin/python -m scripts.load_sms --apply        # upsert into Supabase

Dry run (default): verifies the raw file's checksums, recomputes the split,
writes ``data/splits/<dataset_version>.csv`` (no text) and
``results/dataset/<dataset_version>.json`` (stats, no text), and prints a
summary. It never touches the network unless you pass ``--download``.

``--apply`` also upserts ``dataset_versions`` and then ``documents`` into
Supabase with the service-role client, using ``SUPABASE_URL`` and
``SUPABASE_SERVICE_KEY`` from the environment. The upserts are batched and
idempotent: ``documents`` conflicts on ``(dataset_version, source_line)``.
Credentials are never printed. Message text goes only to the ``documents``
table (no anon access), never to stdout or the JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

from shared import sms_data as sd
from shared.contracts import DATASET_SOURCE_URL

RESULTS_DIR = sd.REPO_ROOT / "results" / "dataset"
BATCH_SIZE = 500


def download_archive(dest: Path = sd.RAW_ARCHIVE) -> None:
    """Download the official archive only if it is missing, and verify its SHA-256."""
    if dest.exists():
        sd.verify_archive(dest)
        print(f"archive present and verified: {dest.relative_to(sd.REPO_ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".zip.part")
    print(f"downloading {DATASET_SOURCE_URL}")
    with urllib.request.urlopen(DATASET_SOURCE_URL, timeout=60) as resp:  # noqa: S310 (fixed https URL)
        data = resp.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sd.EXPECTED_ARCHIVE_SHA256:
        raise sd.DataIntegrityError(
            f"downloaded archive sha256 {digest} != expected {sd.EXPECTED_ARCHIVE_SHA256}"
        )
    tmp.write_bytes(data)
    tmp.replace(dest)


def build_outputs() -> Dict[str, object]:
    source, assignments, fingerprint, version = sd.build_current()
    csv_path = sd.write_split_csv(assignments, version)
    sd.verify_split_csv(assignments, csv_path)  # round-trip check
    info = sd.dataset_version_info()
    stats = sd.dataset_stats(assignments)
    report = {
        "dataset_version": version,
        "fingerprint": fingerprint,
        "dataset_version_row": json.loads(info.model_dump_json()),
        "source": {
            "file_sha256": source.file_sha256,
            "archive_sha256": source.archive_sha256,
            "archive_verified_locally": source.archive_verified,
            "encoding": source.encoding,
        },
        "normalization": sd.NORMALIZATION_ID,
        "split_seed": sd.SPLIT_SEED,
        "split_ratios_target_groups": sd.SPLIT_RATIOS,
        "split_csv": str(csv_path.relative_to(sd.REPO_ROOT)),
        "stats": stats,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{version}.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    report["_json_path"] = str(out.relative_to(sd.REPO_ROOT))
    return report


def print_summary(report: Dict[str, object]) -> None:
    st = report["stats"]
    print(f"dataset_version : {report['dataset_version']}")
    print(f"fingerprint     : {report['fingerprint']}")
    print(f"file sha256     : {report['source']['file_sha256']} ({report['source']['encoding']})")
    print(f"archive sha256  : {report['source']['archive_sha256']} "
          f"(verified locally: {report['source']['archive_verified_locally']})")
    print(f"normalization   : {report['normalization']}  seed={report['split_seed']}")
    print(f"rows={st['total_rows']} raw={st['raw_label_counts']} groups={st['total_groups']} "
          f"representatives={st['total_representatives']}")
    print(f"duplicates      : {st['duplicates']}")
    print(f"conflicting label groups: {st['conflicting_label_groups']} "
          f"(rows excluded: {st['conflicting_label_rows_excluded']})")
    print(f"{'split':<11}{'rows ham':>9}{'rows spam':>10}{'rep ham':>9}{'rep spam':>9}"
          f"{'groups':>8}{'spam%':>8}{'share%':>8}")
    for s, e in st["per_split"].items():
        print(f"{s:<11}{e['rows']['ham']:>9}{e['rows']['spam']:>10}{e['representatives']['ham']:>9}"
              f"{e['representatives']['spam']:>9}{e['n_groups']:>8}"
              f"{str(e.get('spam_pct_representatives', '-')):>8}"
              f"{str(e.get('share_of_representatives_pct', '-')):>8}")
    print(f"leakage checks all zero: {st['leakage_checks']['all_zero']}")
    print(f"wrote {report['split_csv']} and {report['_json_path']}")


# ---------------------------------------------------------------------------
# --apply (Supabase). Not run by agents.
# ---------------------------------------------------------------------------
def _document_rows(version: str) -> List[Dict[str, object]]:
    return [
        {
            "dataset_version": r.dataset_version,
            "source_line": r.source_line,
            "text": r.text,
            "source_sha256": r.source_sha256,
            "group_sha256": r.group_sha256,
            "label": r.label,
            "label_name": r.label_name,
            "split": r.split,
            "is_group_representative": r.is_group_representative,
            "exclusion_reason": r.exclusion_reason,
            "char_len": r.char_len,
        }
        for r in sd.load_records(version)
    ]


def apply_to_supabase(version: str, batch_size: int = BATCH_SIZE,
                      rows: Optional[List[Dict[str, object]]] = None) -> None:
    """Upsert dataset_versions, then documents. ``rows`` defaults to every corpus row
    (db/load.py passes the same rows, read through a Hugging Face Dataset)."""
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_KEY")
    missing = [n for n, v in (("SUPABASE_URL", url), ("SUPABASE_SERVICE_KEY", key)) if not v]
    if missing:
        raise SystemExit(f"--apply needs env vars: {', '.join(missing)} (values are never printed)")

    from supabase import create_client  # lazy: dry run needs no network client

    client = create_client(url, key)
    info = sd.dataset_version_info()
    if info.dataset_version != version:
        raise SystemExit("internal error: dataset_version changed between build and apply")

    # 1) Parent row first (documents.dataset_version references it).
    client.table("dataset_versions").upsert(
        json.loads(info.model_dump_json()), on_conflict="dataset_version"
    ).execute()
    print(f"upserted dataset_versions[{version}]")

    # 2) Documents, batched and idempotent on (dataset_version, source_line).
    rows = rows if rows is not None else _document_rows(version)
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        client.table("documents").upsert(
            batch, on_conflict="dataset_version,source_line"
        ).execute()
        print(f"upserted documents {i + 1}-{i + len(batch)} of {len(rows)}")

    # 3) Read back a count to confirm (exact count, no row data).
    res = (
        client.table("documents")
        .select("id", count="exact")
        .eq("dataset_version", version)
        .limit(1)
        .execute()
    )
    print(f"documents for {version} in database: {res.count} (expected {len(rows)})")
    if res.count != len(rows):
        raise SystemExit("row count mismatch after upsert")


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True,
                      help="(default) build split + stats locally; no database writes")
    mode.add_argument("--apply", action="store_true",
                      help="also upsert dataset_versions and documents into Supabase")
    p.add_argument("--download", action="store_true",
                   help="download the official archive if it is missing (checksum-verified)")
    args = p.parse_args(argv)

    if args.download:
        download_archive()
    report = build_outputs()
    print_summary(report)
    if not report["stats"]["leakage_checks"]["all_zero"]:
        print("LEAKAGE CHECK FAILED", file=sys.stderr)
        return 1
    if args.apply:
        apply_to_supabase(report["dataset_version"])
    else:
        print("dry run: no database writes (use --apply to upsert into Supabase)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
