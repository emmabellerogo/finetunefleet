"""Workstream A: duplicate policy, group-aware split, fingerprint, split CSV (offline)."""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from collections import defaultdict

import pytest

from shared import sms_data as sd

needs_raw = pytest.mark.skipif(
    not sd.RAW_FILE.exists() and not sd.RAW_ARCHIVE.exists(),
    reason="data/raw not present (run scripts.load_sms --download)",
)


# ---------------------------------------------------------------------------
# Synthetic: duplicate / conflict policy
# ---------------------------------------------------------------------------
def _synthetic():
    rows = []
    line = 0
    for i in range(200):
        lab = "spam" if i % 5 == 0 else "ham"
        line += 1
        rows.append(sd.RawRow(line, lab, f"message number {i}"))
    # duplicates (same label, different surface form)
    rows.append(sd.RawRow(line + 1, "ham", "MESSAGE   number 3"))
    rows.append(sd.RawRow(line + 2, "spam", "Message number 5 "))
    # conflicting labels: same normalized text, both labels
    rows.append(sd.RawRow(line + 3, "ham", "Win a prize"))
    rows.append(sd.RawRow(line + 4, "spam", "WIN a  prize"))
    rows.append(sd.RawRow(line + 5, "spam", "win a prize"))
    return rows


def test_conflicting_groups_excluded():
    out = sd.assign_splits(_synthetic(), seed=7)
    conflict = [a for a in out if sd.normalize_for_grouping(a.text) == "win a prize"]
    assert len(conflict) == 3
    for a in conflict:
        assert a.split == "excluded"
        assert a.exclusion_reason == "conflicting_labels"
        assert a.is_group_representative is False
    assert all(a.exclusion_reason is None for a in out if a.split != "excluded")


def test_one_representative_lowest_line_per_group():
    out = sd.assign_splits(_synthetic(), seed=7)
    groups = defaultdict(list)
    for a in out:
        groups[a.group_sha256].append(a)
    for members in groups.values():
        reps = [a for a in members if a.is_group_representative]
        if members[0].split == "excluded":
            assert reps == []
        else:
            assert len(reps) == 1
            assert reps[0].source_line == min(a.source_line for a in members)
            assert len({a.split for a in members}) == 1


def test_seed_changes_split_and_is_reproducible():
    rows = _synthetic()
    a = sd.compute_fingerprint(sd.assign_splits(rows, seed=1))
    assert a == sd.compute_fingerprint(sd.assign_splits(list(reversed(rows)), seed=1))
    assert a != sd.compute_fingerprint(sd.assign_splits(rows, seed=2))


def test_fingerprint_sensitive_to_split_fields():
    out = sd.assign_splits(_synthetic(), seed=3)
    fp = sd.compute_fingerprint(out)
    import dataclasses

    flipped = list(out)
    i = next(k for k, a in enumerate(out) if a.split == "train")
    flipped[i] = dataclasses.replace(out[i], split="test")
    assert sd.compute_fingerprint(flipped) != fp


# ---------------------------------------------------------------------------
# Real corpus
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def built():
    if not sd.RAW_FILE.exists() and not sd.RAW_ARCHIVE.exists():
        pytest.skip("data/raw not present")
    source, assignments, fp, version = sd.build_current()
    return source, assignments, fp, version


@needs_raw
def test_no_group_or_text_in_two_splits(built):
    _, assignments, _, _ = built
    split_of_group = defaultdict(set)
    split_of_norm = defaultdict(set)
    split_of_source = defaultdict(set)
    for a in assignments:
        split_of_group[a.group_sha256].add(a.split)
        split_of_norm[sd.normalize_for_grouping(a.text)].add(a.split)
        split_of_source[a.source_sha256].add(a.split)
    assert all(len(s) == 1 for s in split_of_group.values())
    assert all(len(s) == 1 for s in split_of_norm.values())
    assert all(len(s) == 1 for s in split_of_source.values())
    stats = sd.dataset_stats(assignments)
    assert stats["leakage_checks"]["all_zero"] is True


@needs_raw
def test_real_corpus_representatives_and_conflicts(built):
    _, assignments, _, _ = built
    groups = defaultdict(list)
    for a in assignments:
        groups[a.group_sha256].append(a)
    for members in groups.values():
        labels = {a.label for a in members}
        n_rep = sum(a.is_group_representative for a in members)
        if len(labels) > 1:
            assert all(a.split == "excluded" for a in members) and n_rep == 0
        else:
            assert n_rep == 1


@needs_raw
def test_stratification_and_ratios(built):
    _, assignments, _, _ = built
    reps = [a for a in assignments if a.is_group_representative]
    overall_spam = sum(a.label for a in reps) / len(reps)
    for split, target in sd.SPLIT_RATIOS.items():
        s = [a for a in reps if a.split == split]
        assert abs(len(s) / len(reps) - target) < 0.005
        assert abs(sum(a.label for a in s) / len(s) - overall_spam) < 0.01


@needs_raw
def test_public_api_matches_split_csv(built):
    _, assignments, fp, version = built
    records = sd.load_records()
    assert len(records) == 5574
    assert records[0].dataset_version == version
    assert sd.load_records(version)[10] == records[10]
    with pytest.raises(ValueError):
        sd.load_records("uci-sms-v1-s42-deadbeef")
    info = sd.dataset_version_info()
    assert info.fingerprint == fp and info.dataset_version == version
    assert version == f"uci-sms-v1-s{sd.SPLIT_SEED}-{fp[:8]}"
    assert info.normalization == sd.NORMALIZATION_ID
    total_reps = 0
    for split in ("train", "validation", "test"):
        texts, labels = sd.split_texts(records, split)
        assert len(texts) == len(labels)
        assert set(labels) <= {0, 1}
        assert info.counts[split]["ham"] == labels.count(0)
        assert info.counts[split]["spam"] == labels.count(1)
        total_reps += len(texts)
    assert total_reps == sum(a.is_group_representative for a in assignments)
    assert sd.split_texts(records, "excluded") == ([], [])
    with pytest.raises(ValueError):
        sd.split_texts(records, "dev")


@needs_raw
def test_split_csv_has_no_text_and_detects_tampering(built, tmp_path):
    _, assignments, _, version = built
    path = sd.split_csv_path(version)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == sd.SPLIT_CSV_COLUMNS
        assert "text" not in reader.fieldnames
        rows = list(reader)
    assert len(rows) == 5574
    # No message text leaks into any cell.
    long_texts = {a.text for a in assignments if len(a.text) > 20}
    blob = path.read_text(encoding="utf-8")
    assert not any(t in blob for t in list(long_texts)[:500])

    tampered = tmp_path / path.name
    tampered.write_text(blob.replace(",train,", ",test,", 1), encoding="utf-8")
    with pytest.raises(sd.DataIntegrityError):
        sd.verify_split_csv(assignments, tampered)
    with pytest.raises(sd.DataIntegrityError):
        sd.verify_split_csv(assignments, tmp_path / "missing.csv")


_SNIPPET = (
    "from shared import sms_data as sd;"
    "_, a, fp, v = sd.build_current();"
    "print(v, fp, sd.compute_fingerprint(sd.assign_splits(sd.read_raw_source().rows[::-1])))"
)


@needs_raw
@pytest.mark.parametrize("hashseed", ["0", "12345"])
def test_deterministic_across_hash_seeds(built, hashseed):
    _, _, fp, version = built
    env = {**os.environ, "PYTHONHASHSEED": hashseed}
    out = subprocess.run(
        [sys.executable, "-c", _SNIPPET],
        cwd=sd.REPO_ROOT, env=env, capture_output=True, text=True, check=True,
    ).stdout.split()
    assert out == [version, fp, fp]
