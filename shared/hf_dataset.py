"""Hugging Face ``datasets`` view of the frozen SMS split (brief: "Prepare the dataset using
Hugging Face datasets").

The split itself is NOT recomputed here and can never drift: every row comes from
``shared.sms_data.load_records()``, which rebuilds the split from the checksum-verified raw
file and checks it against the committed ``data/splits/<dataset_version>.csv``. This module
only re-expresses those rows as ``datasets.Dataset`` objects and checks that they match
``split_texts()`` exactly (same texts, same labels, same order).

* :func:`build_model_splits`: ``DatasetDict`` with ``train`` / ``validation`` / ``test``,
  group representatives only (what training and evaluation use).
* :func:`build_documents_dataset`: every corpus row with the ``documents`` table's columns
  (what ``db/load.py`` uploads).
* :func:`tokenize_split`: tokenises with ``Dataset.map`` for the Hugging Face Trainer.

Everything stays in memory (``Dataset.from_dict``), so nothing is downloaded and no cache
files are written. Message text is never printed.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from shared.contracts import LABELS, DocumentRecord
from shared.sms_data import DataIntegrityError, load_records, split_texts

MODEL_SPLITS = ("train", "validation", "test")
DOCUMENT_COLUMNS = ("dataset_version", "source_line", "text", "source_sha256", "group_sha256",
                    "label", "label_name", "split", "is_group_representative",
                    "exclusion_reason", "char_len")


def _features_model():
    from datasets import ClassLabel, Features, Value

    return Features({
        "source_line": Value("int32"),
        "group_sha256": Value("string"),
        "text": Value("string"),
        "label": ClassLabel(names=list(LABELS)),  # 0 = ham, 1 = spam (shared.contracts)
    })


def build_model_splits(records: Optional[Sequence[DocumentRecord]] = None,
                       dataset_version: Optional[str] = None):
    """``DatasetDict(train, validation, test)`` of group representatives, by ``source_line``."""
    from datasets import Dataset, DatasetDict

    recs = list(records) if records is not None else load_records(dataset_version)
    feats = _features_model()
    out = {}
    for split in MODEL_SPLITS:
        chosen = sorted((r for r in recs if r.split == split and r.is_group_representative),
                        key=lambda r: r.source_line)
        out[split] = Dataset.from_dict({
            "source_line": [r.source_line for r in chosen],
            "group_sha256": [r.group_sha256 for r in chosen],
            "text": [r.text for r in chosen],
            "label": [r.label for r in chosen],
        }, features=feats, split=split)
    dsd = DatasetDict(out)
    check_matches_frozen_split(dsd, recs)
    return dsd


def check_matches_frozen_split(dsd, records: Sequence[DocumentRecord]) -> None:
    """Raise unless every split equals ``split_texts`` and no group crosses splits."""
    for split in MODEL_SPLITS:
        texts, labels = split_texts(records, split)
        if dsd[split]["text"] != texts or dsd[split]["label"] != labels:
            raise DataIntegrityError(f"datasets view of {split!r} differs from the frozen split")
    seen: Dict[str, str] = {}
    for split in MODEL_SPLITS:
        for g in dsd[split]["group_sha256"]:
            if seen.setdefault(g, split) != split:
                raise DataIntegrityError("a duplicate group appears in more than one split")


def build_documents_dataset(records: Optional[Sequence[DocumentRecord]] = None,
                            dataset_version: Optional[str] = None):
    """Every corpus row (including duplicates and excluded rows) as a ``datasets.Dataset``."""
    from datasets import Dataset

    recs = sorted(records if records is not None else load_records(dataset_version),
                  key=lambda r: r.source_line)
    cols: Dict[str, List[object]] = {c: [] for c in DOCUMENT_COLUMNS}
    for r in recs:
        row = r.model_dump()
        for c in DOCUMENT_COLUMNS:
            cols[c].append(row[c])
    return Dataset.from_dict(cols)


def split_counts(ds) -> Dict[str, Dict[str, int]]:
    """{split: {"rows": n, "ham": n, "spam": n}} for a documents dataset (no text)."""
    out: Dict[str, Dict[str, int]] = {}
    for split, name in zip(ds["split"], ds["label_name"]):
        e = out.setdefault(split, {"rows": 0, "ham": 0, "spam": 0})
        e["rows"] += 1
        e[name] += 1
    return dict(sorted(out.items()))


def tokenize_split(ds, tokenizer, max_length: int):
    """Tokenise for the Trainer: keeps ``input_ids``/``attention_mask``(/``token_type_ids``) +
    ``labels``; drops text and ids so nothing else reaches the model."""
    def _enc(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    enc = ds.map(_enc, batched=True, remove_columns=["source_line", "group_sha256", "text"],
                 load_from_cache_file=False, desc=None)
    return enc.rename_column("label", "labels")
