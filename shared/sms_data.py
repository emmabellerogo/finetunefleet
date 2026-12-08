"""SMS Spam Collection: parsing, duplicate grouping and a reproducible split.

Owned by workstream A (data). Training/eval (workstream B) depends on exactly:

    load_records(dataset_version: str | None = None) -> list[DocumentRecord]
    split_texts(records, split) -> tuple[list[str], list[int]]
    dataset_version_info() -> DatasetVersion

Everything here is offline, deterministic (independent of dict ordering and of
``PYTHONHASHSEED``) and stdlib + pydantic only, so any tier can import it.

Pipeline
--------
1. **Parse** ``data/raw/SMSSpamCollection`` (``label<TAB>text`` per line).
   The file is decoded as strict UTF-8. Fallback: if strict UTF-8 fails, it is
   decoded as Latin-1, which maps every byte to one code point and so never
   loses data; the encoding used is recorded. The pinned file decodes as UTF-8,
   so the fallback never runs for it (its SHA-256 is checked first anyway).
   Message text is kept **exactly** (no stripping; C1 control characters such
   as U+0092 that came from cp1252 are left as they are). ``source_line`` is the
   1-based line number.
2. **Group** rows by ``group_sha256(normalize_for_grouping(text))``.
3. **Duplicate policy.** A group whose members carry both labels is
   ``excluded`` (``exclusion_reason='conflicting_labels'``, no representative).
   Every other group has exactly one representative, the member with the
   lowest ``source_line``. Other members get the group's split and
   ``is_group_representative=False``.
4. **Split** whole groups, stratified on the group label, with a fixed seed:
   train/validation/test = 0.70/0.15/0.15 of *groups* per label. No normalized
   text can appear in two splits.
5. **Fingerprint** (see :func:`compute_fingerprint`) and
   ``dataset_version = "uci-sms-v1-s<seed>-<first 8 hex of fingerprint>"``.
6. The split assignment (no text) is written to
   ``data/splits/<dataset_version>.csv`` by ``scripts/load_sms.py``.
   :func:`load_records` recomputes everything from the raw file and fails
   loudly if that CSV is missing or disagrees.
"""
from __future__ import annotations

import csv
import hashlib
import io
import random
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from shared.contracts import (
    DATASET_NAME,
    DATASET_SOURCE_URL,
    LABEL_TO_ID,
    LABELS,
    DatasetVersion,
    DocumentRecord,
    group_sha256,
    source_sha256,
)

# ---------------------------------------------------------------------------
# Pinned source and split parameters
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
RAW_FILE = RAW_DIR / "SMSSpamCollection"
RAW_ARCHIVE = RAW_DIR / "sms_spam_collection.zip"
ARCHIVE_MEMBER = "SMSSpamCollection"
SPLITS_DIR = REPO_ROOT / "data" / "splits"

EXPECTED_ARCHIVE_SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"
EXPECTED_FILE_SHA256 = "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d"
EXPECTED_ROWS = 5574
EXPECTED_LABEL_COUNTS = {"ham": 4827, "spam": 747}

SPLIT_SEED = 42
SPLIT_RATIOS: Dict[str, float] = {"train": 0.70, "validation": 0.15, "test": 0.15}
MODEL_SPLITS: Tuple[str, ...] = ("train", "validation", "test")
ALL_SPLITS: Tuple[str, ...] = ("train", "validation", "test", "excluded")
VERSION_PREFIX = "uci-sms-v1"

NORMALIZATION_ID = "nfkc-casefold-htmlent3-ws-v1"
CONFLICT_REASON = "conflicting_labels"

SPLIT_CSV_COLUMNS: Tuple[str, ...] = (
    "source_line",
    "source_sha256",
    "group_sha256",
    "label",
    "split",
    "is_group_representative",
    "exclusion_reason",
)


class DataIntegrityError(RuntimeError):
    """Raised when the raw file, checksums or split file do not match."""


# ---------------------------------------------------------------------------
# Normalization (duplicate detection only; model inputs keep the source text)
# ---------------------------------------------------------------------------
_ENTITY_RE = re.compile(r"&(lt|gt|amp);")
_ENTITY_MAP = {"lt": "<", "gt": ">", "amp": "&"}
_WS_RE = re.compile(r"\s+")


def normalize_for_grouping(text: str) -> str:
    """Conservative normalization for duplicate grouping (``nfkc-casefold-htmlent3-ws-v1``).

    Steps, in order:

    1. Decode exactly three HTML entities, ``&lt;`` ``&gt;`` ``&amp;``, in a
       single regex pass (so ``&amp;lt;`` becomes ``&lt;``, not ``<``). The
       corpus contains 314 ``&lt;``, 314 ``&gt;`` and 88 ``&amp;`` next to
       about 200 raw ``&`` and a few raw ``<``/``>``: the same character
       appears in both encoded and raw form, so an escaped and an unescaped
       copy of one message should be treated as one message. Other entities
       do not occur, and ``html.unescape`` is avoided because it also decodes
       semicolon-less forms such as ``&pound`` and would be less predictable.
    2. Unicode NFKC (compatibility forms such as full-width digits or the
       ellipsis character fold to their plain equivalents).
    3. ``str.casefold()``.
    4. Collapse every run of whitespace to one space and strip both ends.

    Punctuation, digits and spelling are left alone: "call me" and "call me!"
    stay in different groups. On the pinned corpus, step 1 changes no
    grouping (5159 groups with or without it). It is a safeguard for
    consistency, not a source of extra merges.
    """
    t = _ENTITY_RE.sub(lambda m: _ENTITY_MAP[m.group(1)], text)
    t = unicodedata.normalize("NFKC", t)
    t = t.casefold()
    return _WS_RE.sub(" ", t).strip()


# ---------------------------------------------------------------------------
# Raw file handling
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RawRow:
    source_line: int
    label_name: str
    text: str


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_raw(data: bytes) -> Tuple[str, str]:
    """Decode raw bytes: strict UTF-8, else Latin-1 (lossless). Returns (text, encoding)."""
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return data.decode("latin-1"), "latin-1 (fallback)"


def parse_raw_text(content: str) -> List[RawRow]:
    """Parse ``label<TAB>text`` lines. Only ``\\n`` separates lines.

    A single trailing newline at the end of the file is allowed. Any other
    empty line, missing tab or unknown label raises ``DataIntegrityError``.
    """
    lines = content.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    rows: List[RawRow] = []
    for i, line in enumerate(lines, start=1):
        if "\t" not in line:
            raise DataIntegrityError(f"line {i}: no tab separator")
        label, text = line.split("\t", 1)
        if label not in LABEL_TO_ID:
            raise DataIntegrityError(f"line {i}: unknown label {label!r}")
        rows.append(RawRow(source_line=i, label_name=label, text=text))
    return rows


def ensure_raw_file(raw_file: Path = RAW_FILE, archive: Path = RAW_ARCHIVE) -> Path:
    """Return the raw file, extracting it from the local archive if needed.

    Never downloads. ``scripts/load_sms.py --download`` handles a missing archive.
    """
    if raw_file.exists():
        return raw_file
    if not archive.exists():
        raise FileNotFoundError(
            f"{raw_file} and {archive} are missing. Run "
            "`.venv/bin/python -m scripts.load_sms --download` (fetches "
            f"{DATASET_SOURCE_URL} and verifies its SHA-256)."
        )
    verify_archive(archive)
    with zipfile.ZipFile(archive) as zf:
        data = zf.read(ARCHIVE_MEMBER)  # read one named member; no extractall
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_file.write_bytes(data)
    return raw_file


def verify_archive(archive: Path = RAW_ARCHIVE) -> str:
    digest = sha256_file(archive)
    if digest != EXPECTED_ARCHIVE_SHA256:
        raise DataIntegrityError(
            f"archive sha256 mismatch: got {digest}, expected {EXPECTED_ARCHIVE_SHA256}"
        )
    return digest


@dataclass(frozen=True)
class RawSource:
    rows: Tuple[RawRow, ...]
    file_sha256: str
    archive_sha256: str
    archive_verified: bool
    encoding: str


def read_raw_source(raw_file: Path = RAW_FILE, archive: Path = RAW_ARCHIVE) -> RawSource:
    """Read, checksum-verify and parse the pinned corpus.

    The file SHA-256 must match ``EXPECTED_FILE_SHA256``. The archive is
    verified when it is present (``archive_verified``); if it is absent, the
    pinned archive hash is reported, because the file hash already pins the
    content.
    """
    path = ensure_raw_file(raw_file, archive)
    data = path.read_bytes()
    file_digest = hashlib.sha256(data).hexdigest()
    if file_digest != EXPECTED_FILE_SHA256:
        raise DataIntegrityError(
            f"{path.name} sha256 mismatch: got {file_digest}, expected {EXPECTED_FILE_SHA256}"
        )
    archive_verified = archive.exists()
    if archive_verified:
        verify_archive(archive)
    content, encoding = decode_raw(data)
    rows = parse_raw_text(content)
    if len(rows) != EXPECTED_ROWS:
        raise DataIntegrityError(f"expected {EXPECTED_ROWS} rows, parsed {len(rows)}")
    counts = {lab: sum(r.label_name == lab for r in rows) for lab in LABELS}
    if counts != EXPECTED_LABEL_COUNTS:
        raise DataIntegrityError(f"label counts {counts} != {EXPECTED_LABEL_COUNTS}")
    return RawSource(
        rows=tuple(rows),
        file_sha256=file_digest,
        archive_sha256=EXPECTED_ARCHIVE_SHA256,
        archive_verified=archive_verified,
        encoding=encoding,
    )


# ---------------------------------------------------------------------------
# Grouping + split assignment (pure functions; tested on synthetic rows)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Assignment:
    source_line: int
    text: str
    source_sha256: str
    group_sha256: str
    label: int
    label_name: str
    split: str
    is_group_representative: bool
    exclusion_reason: Optional[str]
    char_len: int

    def split_row(self) -> Dict[str, str]:
        """The CSV row for ``data/splits``: no text."""
        return {
            "source_line": str(self.source_line),
            "source_sha256": self.source_sha256,
            "group_sha256": self.group_sha256,
            "label": str(self.label),
            "split": self.split,
            "is_group_representative": "true" if self.is_group_representative else "false",
            "exclusion_reason": self.exclusion_reason or "",
        }


def _allocate(n: int, ratios: Dict[str, float]) -> Dict[str, int]:
    """Split ``n`` groups into train/validation (rounded half up); test gets the rest."""
    n_train = int(n * ratios["train"] + 0.5)
    n_val = int(n * ratios["validation"] + 0.5)
    n_val = min(n_val, n - n_train)
    return {"train": n_train, "validation": n_val, "test": n - n_train - n_val}


def assign_splits(
    rows: Sequence[RawRow],
    seed: int = SPLIT_SEED,
    ratios: Optional[Dict[str, float]] = None,
) -> List[Assignment]:
    """Group, apply the duplicate policy and split whole groups. Pure and deterministic.

    Determinism: groups are ordered by ``group_sha256`` (a hex string), then
    shuffled with ``random.Random(seed)``, ham first and then spam. Nothing
    depends on set or dict iteration order or on ``PYTHONHASHSEED``.
    """
    ratios = dict(ratios or SPLIT_RATIOS)
    if set(ratios) != set(MODEL_SPLITS) or abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError(f"ratios must cover {MODEL_SPLITS} and sum to 1: {ratios}")

    gkeys: Dict[int, str] = {}
    members: Dict[str, List[RawRow]] = {}
    for r in rows:
        g = group_sha256(normalize_for_grouping(r.text))
        gkeys[r.source_line] = g
        members.setdefault(g, []).append(r)

    group_split: Dict[str, str] = {}
    by_label: Dict[str, List[str]] = {lab: [] for lab in LABELS}
    for g in sorted(members):
        labels = {r.label_name for r in members[g]}
        if len(labels) > 1:
            group_split[g] = "excluded"
        else:
            by_label[labels.pop()].append(g)

    rng = random.Random(seed)
    for lab in LABELS:  # fixed order: ham, spam
        groups = by_label[lab]  # already sorted
        rng.shuffle(groups)
        alloc = _allocate(len(groups), ratios)
        start = 0
        for split in MODEL_SPLITS:
            for g in groups[start:start + alloc[split]]:
                group_split[g] = split
            start += alloc[split]

    representative: Dict[str, int] = {
        g: min(r.source_line for r in ms)
        for g, ms in members.items()
        if group_split[g] != "excluded"
    }

    out: List[Assignment] = []
    for r in sorted(rows, key=lambda x: x.source_line):
        g = gkeys[r.source_line]
        split = group_split[g]
        excluded = split == "excluded"
        out.append(
            Assignment(
                source_line=r.source_line,
                text=r.text,
                source_sha256=source_sha256(r.text),
                group_sha256=g,
                label=LABEL_TO_ID[r.label_name],
                label_name=r.label_name,
                split=split,
                is_group_representative=(not excluded) and representative[g] == r.source_line,
                exclusion_reason=CONFLICT_REASON if excluded else None,
                char_len=len(r.text),
            )
        )
    return out


def compute_fingerprint(assignments: Iterable[Assignment]) -> str:
    """SHA-256 over the split, per the ``DatasetVersion.fingerprint`` contract.

    Tuples ``(source_line, group_sha256, label, split, is_group_representative)``
    are sorted by ``source_line`` and serialized one per line as
    ``f"{source_line}\\t{group_sha256}\\t{label}\\t{split}\\t{0|1}\\n"`` in UTF-8.
    It changes iff any of those fields changes for any row.
    """
    h = hashlib.sha256()
    for a in sorted(assignments, key=lambda x: x.source_line):
        h.update(
            f"{a.source_line}\t{a.group_sha256}\t{a.label}\t{a.split}\t"
            f"{int(a.is_group_representative)}\n".encode("utf-8")
        )
    return h.hexdigest()


def make_dataset_version(seed: int, fingerprint: str) -> str:
    """``uci-sms-v1-s<seed>-<first 8 hex chars of fingerprint>``."""
    return f"{VERSION_PREFIX}-s{seed}-{fingerprint[:8]}"


def compute_counts(assignments: Sequence[Assignment]) -> Dict[str, Dict[str, int]]:
    """split -> {'ham', 'spam', 'rows', 'groups'}.

    ``ham``/``spam`` count **group representatives**, the examples that
    training and evaluation actually use. For ``excluded`` there are no
    representatives, so ``ham``/``spam`` count excluded rows by label.
    ``rows`` counts every row and ``groups`` the distinct ``group_sha256``.
    """
    counts: Dict[str, Dict[str, int]] = {}
    for split in ALL_SPLITS:
        rows = [a for a in assignments if a.split == split]
        if split == "excluded":
            basis = rows
        else:
            basis = [a for a in rows if a.is_group_representative]
        counts[split] = {
            "ham": sum(a.label_name == "ham" for a in basis),
            "spam": sum(a.label_name == "spam" for a in basis),
            "rows": len(rows),
            "groups": len({a.group_sha256 for a in rows}),
        }
    return counts


# ---------------------------------------------------------------------------
# Split CSV
# ---------------------------------------------------------------------------
def split_csv_path(dataset_version: str, splits_dir: Path = SPLITS_DIR) -> Path:
    return splits_dir / f"{dataset_version}.csv"


def render_split_csv(assignments: Sequence[Assignment]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(SPLIT_CSV_COLUMNS), lineterminator="\n")
    w.writeheader()
    for a in sorted(assignments, key=lambda x: x.source_line):
        w.writerow(a.split_row())
    return buf.getvalue()


def write_split_csv(
    assignments: Sequence[Assignment], dataset_version: str, splits_dir: Path = SPLITS_DIR
) -> Path:
    path = split_csv_path(dataset_version, splits_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_split_csv(assignments), encoding="utf-8", newline="")
    return path


def verify_split_csv(assignments: Sequence[Assignment], path: Path) -> None:
    """Fail loudly unless ``path`` equals a fresh rendering of ``assignments``."""
    if not path.exists():
        raise DataIntegrityError(
            f"split file {path} is missing. Generate it with "
            "`.venv/bin/python -m scripts.load_sms` (dry run, offline)."
        )
    on_disk = path.read_text(encoding="utf-8")
    header = on_disk.split("\n", 1)[0].split(",")
    if tuple(header) != SPLIT_CSV_COLUMNS:
        raise DataIntegrityError(f"{path.name}: unexpected columns {header}")
    if on_disk != render_split_csv(assignments):
        fresh = {a.source_line: a.split_row() for a in assignments}
        diffs = []
        for row in csv.DictReader(io.StringIO(on_disk)):
            sl = int(row["source_line"])
            if fresh.get(sl) != row:
                diffs.append(sl)
        raise DataIntegrityError(
            f"{path.name} disagrees with the recomputed split "
            f"({len(diffs)} differing rows, first: {diffs[:5]}; "
            f"row counts {on_disk.count(chr(10)) - 1} vs {len(assignments)})"
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Built:
    source: RawSource
    assignments: Tuple[Assignment, ...]
    fingerprint: str
    dataset_version: str


@lru_cache(maxsize=1)
def _build() -> _Built:
    source = read_raw_source()
    assignments = tuple(assign_splits(source.rows, SPLIT_SEED, SPLIT_RATIOS))
    fp = compute_fingerprint(assignments)
    return _Built(source, assignments, fp, make_dataset_version(SPLIT_SEED, fp))


def build_current() -> Tuple[RawSource, List[Assignment], str, str]:
    """(source, assignments, fingerprint, dataset_version) without CSV checks."""
    b = _build()
    return b.source, list(b.assignments), b.fingerprint, b.dataset_version


def dataset_version_info() -> DatasetVersion:
    """The ``dataset_versions`` row for the current split (offline)."""
    b = _build()
    return DatasetVersion(
        dataset_version=b.dataset_version,
        dataset_name=DATASET_NAME,
        source_url=DATASET_SOURCE_URL,
        source_archive_sha256=b.source.archive_sha256,
        source_file_sha256=b.source.file_sha256,
        split_seed=SPLIT_SEED,
        split_ratios=dict(SPLIT_RATIOS),
        normalization=NORMALIZATION_ID,
        fingerprint=b.fingerprint,
        counts=compute_counts(b.assignments),
    )


def load_records(dataset_version: Optional[str] = None) -> List[DocumentRecord]:
    """All 5574 rows as ``DocumentRecord``, ordered by ``source_line``.

    Recomputes the split from the raw file and checks it against
    ``data/splits/<dataset_version>.csv``; raises ``DataIntegrityError`` if the
    file is missing or differs. If ``dataset_version`` is given, it must equal
    the version this code produces (otherwise ``ValueError``).
    """
    b = _build()
    if dataset_version is not None and dataset_version != b.dataset_version:
        raise ValueError(
            f"requested dataset_version {dataset_version!r}, but this code and raw file "
            f"produce {b.dataset_version!r}"
        )
    verify_split_csv(b.assignments, split_csv_path(b.dataset_version))
    return [
        DocumentRecord(
            dataset_version=b.dataset_version,
            source_line=a.source_line,
            text=a.text,
            source_sha256=a.source_sha256,
            group_sha256=a.group_sha256,
            label=a.label,
            label_name=a.label_name,
            split=a.split,
            is_group_representative=a.is_group_representative,
            exclusion_reason=a.exclusion_reason,
            char_len=a.char_len,
        )
        for a in b.assignments
    ]


def split_texts(records: Sequence[DocumentRecord], split: str) -> Tuple[List[str], List[int]]:
    """(texts, labels) for the group representatives of ``split``, by ``source_line``.

    Non-representative duplicates and excluded rows are never returned.
    Labels are ids: 0 = ham, 1 = spam.
    """
    if split not in ALL_SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {ALL_SPLITS}")
    chosen = sorted(
        (r for r in records if r.split == split and r.is_group_representative),
        key=lambda r: r.source_line,
    )
    return [r.text for r in chosen], [r.label for r in chosen]


# ---------------------------------------------------------------------------
# Stats (used by scripts/load_sms.py; no text in the output)
# ---------------------------------------------------------------------------
def _quantiles(values: Sequence[int]) -> Dict[str, float]:
    if not values:
        return {}
    import numpy as np

    arr = np.asarray(values, dtype=float)
    q = np.percentile(arr, [25, 50, 75, 95])  # linear interpolation
    return {
        "n": int(arr.size),
        "min": int(arr.min()),
        "p25": float(q[0]),
        "median": float(q[1]),
        "p75": float(q[2]),
        "p95": float(q[3]),
        "max": int(arr.max()),
    }


def dataset_stats(assignments: Sequence[Assignment]) -> Dict[str, object]:
    """Counts, duplicate/conflict summary, length distribution and leakage checks."""
    by_split = {s: [a for a in assignments if a.split == s] for s in ALL_SPLITS}
    reps_total = sum(a.is_group_representative for a in assignments)

    per_split: Dict[str, object] = {}
    for s, rows in by_split.items():
        reps = [a for a in rows if a.is_group_representative]
        entry: Dict[str, object] = {
            "rows": {lab: sum(a.label_name == lab for a in rows) for lab in LABELS},
            "representatives": {lab: sum(a.label_name == lab for a in reps) for lab in LABELS},
            "n_rows": len(rows),
            "n_groups": len({a.group_sha256 for a in rows}),
            "n_representatives": len(reps),
            "non_representative_duplicates": len(rows) - len(reps) if s != "excluded" else 0,
        }
        if s != "excluded":
            entry["spam_pct_representatives"] = (
                round(100.0 * entry["representatives"]["spam"] / len(reps), 3) if reps else None
            )
            entry["share_of_representatives_pct"] = round(100.0 * len(reps) / reps_total, 3)
            entry["char_len_representatives"] = {
                lab: _quantiles([a.char_len for a in reps if a.label_name == lab]) for lab in LABELS
            }
        per_split[s] = entry

    groups: Dict[str, List[Assignment]] = {}
    for a in assignments:
        groups.setdefault(a.group_sha256, []).append(a)
    dup_groups = [g for g in groups.values() if len(g) > 1]
    exact_dup_rows = len(assignments) - len({a.source_sha256 for a in assignments})
    conflicting = [g for g in groups.values() if len({a.label for a in g}) > 1]

    # Leakage checks across model splits.
    def ids(split: str, attr: str) -> set:
        return {getattr(a, attr) for a in by_split[split]}

    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    leakage = {
        "group_sha256_overlap": {f"{x}~{y}": len(ids(x, "group_sha256") & ids(y, "group_sha256")) for x, y in pairs},
        "source_sha256_overlap": {f"{x}~{y}": len(ids(x, "source_sha256") & ids(y, "source_sha256")) for x, y in pairs},
        "normalized_text_overlap": {
            f"{x}~{y}": len(
                {normalize_for_grouping(a.text) for a in by_split[x]}
                & {normalize_for_grouping(a.text) for a in by_split[y]}
            )
            for x, y in pairs
        },
        "groups_spanning_multiple_splits": sum(len({a.split for a in g}) > 1 for g in groups.values()),
        "groups_without_exactly_one_representative": sum(
            sum(a.is_group_representative for a in g) != (0 if g[0].split == "excluded" else 1)
            for g in groups.values()
        ),
    }
    leakage["all_zero"] = all(
        (sum(v.values()) if isinstance(v, dict) else v) == 0 for v in leakage.values()
    )

    all_rows = list(assignments)
    return {
        "total_rows": len(all_rows),
        "raw_label_counts": {lab: sum(a.label_name == lab for a in all_rows) for lab in LABELS},
        "raw_spam_pct": round(100.0 * sum(a.label for a in all_rows) / len(all_rows), 3),
        "total_groups": len(groups),
        "total_representatives": reps_total,
        "representative_spam_pct": round(
            100.0 * sum(a.label for a in all_rows if a.is_group_representative) / reps_total, 3
        ),
        "duplicates": {
            "groups_with_more_than_one_row": len(dup_groups),
            "rows_in_duplicate_groups": sum(len(g) for g in dup_groups),
            "non_representative_rows_dropped_from_training_eval": sum(
                not a.is_group_representative and a.split != "excluded" for a in all_rows
            ),
            "exact_duplicate_rows_by_source_sha256": exact_dup_rows,
            "extra_rows_merged_only_by_normalization": (len(all_rows) - len(groups)) - exact_dup_rows,
            "largest_group_size": max(len(g) for g in groups.values()),
        },
        "conflicting_label_groups": len(conflicting),
        "conflicting_label_rows_excluded": sum(len(g) for g in conflicting),
        "per_split": per_split,
        "char_len_all_rows": {
            lab: _quantiles([a.char_len for a in all_rows if a.label_name == lab]) for lab in LABELS
        },
        "leakage_checks": leakage,
    }
