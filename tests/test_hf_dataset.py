"""shared/hf_dataset.py and db/load.py: the Hugging Face datasets view of the frozen split.

Synthetic records only (no corpus text, no network, no database). The last test uses the
real raw file when it is present locally and skips otherwise (it is git-ignored, so CI skips).
"""
from __future__ import annotations

import pytest

pytest.importorskip("datasets")

from shared import sms_data as sd  # noqa: E402
from shared.contracts import DocumentRecord  # noqa: E402
from shared.hf_dataset import (MODEL_SPLITS, build_documents_dataset, build_model_splits,  # noqa: E402
                               check_matches_frozen_split, split_counts, tokenize_split)

V = "test-v1"


def rec(line, split, label, group=None, rep=True, text=None):
    return DocumentRecord(
        dataset_version=V, source_line=line, text=text or f"synthetic message {line}",
        source_sha256="s" * 64, group_sha256=group or f"g{line:063d}", label=label,
        label_name="spam" if label else "ham", split=split, is_group_representative=rep,
        exclusion_reason=None, char_len=len(text or f"synthetic message {line}"))


@pytest.fixture
def records():
    return [
        rec(5, "train", 1), rec(1, "train", 0), rec(2, "train", 0, group="g" * 64),
        rec(3, "train", 0, group="g" * 64, rep=False),  # duplicate: not a model row
        rec(4, "validation", 1), rec(6, "validation", 0),
        rec(7, "test", 0), rec(8, "test", 1),
    ]


def test_model_splits_equal_split_texts(records):
    dsd = build_model_splits(records)
    assert tuple(dsd.keys()) == MODEL_SPLITS
    for split in MODEL_SPLITS:
        texts, labels = sd.split_texts(records, split)
        assert dsd[split]["text"] == texts and dsd[split]["label"] == labels
    assert dsd["train"]["source_line"] == [1, 2, 5]  # by source_line, representatives only
    assert dsd["train"].features["label"].names == ["ham", "spam"]


def test_group_crossing_splits_is_rejected(records):
    records.append(rec(9, "test", 0, group="g" * 64))  # same group as a train row
    with pytest.raises(sd.DataIntegrityError, match="more than one split"):
        build_model_splits(records)


def test_tampered_view_is_rejected(records):
    from datasets import Dataset, DatasetDict

    dsd = build_model_splits(records)
    bad = dsd["test"].to_dict()
    bad["label"] = [1 - x for x in bad["label"]]
    tampered = DatasetDict({**dsd, "test": Dataset.from_dict(bad, features=dsd["test"].features)})
    with pytest.raises(sd.DataIntegrityError, match="differs from the frozen split"):
        check_matches_frozen_split(tampered, records)


def test_documents_dataset_keeps_every_row_and_counts(records):
    docs = build_documents_dataset(records)
    assert len(docs) == len(records)
    assert docs["source_line"] == sorted(r.source_line for r in records)
    assert split_counts(docs) == {
        "test": {"rows": 2, "ham": 1, "spam": 1},
        "train": {"rows": 4, "ham": 3, "spam": 1},
        "validation": {"rows": 2, "ham": 1, "spam": 1},
    }
    row = docs[0]
    assert set(row) >= {"text", "label", "split", "dataset_version", "source_line"}


class _FakeTokenizer:
    def __call__(self, texts, truncation, max_length):
        ids = [[101] + [len(w) for w in t.split()][: max_length - 2] + [102] for t in texts]
        return {"input_ids": ids, "attention_mask": [[1] * len(i) for i in ids]}


def test_tokenize_split_drops_text_and_renames_labels(records):
    ds = build_model_splits(records)["validation"]
    enc = tokenize_split(ds, _FakeTokenizer(), max_length=4)
    assert set(enc.column_names) == {"input_ids", "attention_mask", "labels"}
    assert enc["labels"] == ds["label"]
    assert all(len(x) <= 4 for x in enc["input_ids"])


def test_db_load_counts_check_ignores_empty_splits(tmp_path, monkeypatch):
    import json

    from db import load as dbload

    monkeypatch.setattr(dbload, "STATS_DIR", tmp_path)
    (tmp_path / f"{V}.json").write_text(json.dumps({"stats": {"per_split": {
        "train": {"rows": {"ham": 3, "spam": 1}}, "excluded": {"rows": {"ham": 0, "spam": 0}}}}}))
    assert dbload.expected_counts(V) == {"train": {"rows": 4, "ham": 3, "spam": 1}}


def test_db_load_dry_run_never_writes(records, monkeypatch, capsys):
    from db import load as dbload

    monkeypatch.setattr(dbload.sd, "load_records", lambda version=None: records)
    monkeypatch.setattr(dbload.sd, "EXPECTED_ROWS", len(records))
    monkeypatch.setattr(dbload, "expected_counts",
                        lambda v: split_counts(build_documents_dataset(records)))

    def no_apply(*a, **k):
        raise AssertionError("dry run must not write")

    import scripts.load_sms as load_sms

    monkeypatch.setattr(load_sms, "apply_to_supabase", no_apply)
    assert dbload.main([]) == 0
    out = capsys.readouterr().out
    assert "dry run" in out
    assert not any(r.text in out for r in records)  # no message text printed


def test_db_load_apply_passes_dataset_rows(records, monkeypatch):
    from db import load as dbload

    monkeypatch.setattr(dbload.sd, "load_records", lambda version=None: records)
    monkeypatch.setattr(dbload.sd, "EXPECTED_ROWS", len(records))
    monkeypatch.setattr(dbload, "expected_counts",
                        lambda v: split_counts(build_documents_dataset(records)))
    seen = {}
    import scripts.load_sms as load_sms

    monkeypatch.setattr(load_sms, "apply_to_supabase",
                        lambda version, rows=None, **k: seen.update(version=version, rows=rows))
    assert dbload.main(["--apply"]) == 0
    assert seen["version"] == V and len(seen["rows"]) == len(records)
    assert {r["source_line"] for r in seen["rows"]} == {r.source_line for r in records}


def test_real_frozen_split_when_raw_file_present():
    if not sd.RAW_FILE.is_file():
        pytest.skip("raw SMS file not present (git-ignored); run scripts.load_sms --download")
    from db import load as dbload

    version, docs, splits = dbload.build()
    assert len(docs) == sd.EXPECTED_ROWS
    recs = sd.load_records(version)
    for split in MODEL_SPLITS:
        assert splits[split]["text"] == sd.split_texts(recs, split)[0]
