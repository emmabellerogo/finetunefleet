"""Workstream A: raw parsing, normalization and hash semantics (offline)."""
from __future__ import annotations

import pytest

from shared import sms_data as sd
from shared.contracts import group_sha256, source_sha256

needs_raw = pytest.mark.skipif(
    not sd.RAW_FILE.exists() and not sd.RAW_ARCHIVE.exists(),
    reason="data/raw not present (run scripts.load_sms --download)",
)


@needs_raw
def test_raw_counts_and_checksums():
    src = sd.read_raw_source()
    assert len(src.rows) == 5574
    assert sum(r.label_name == "ham" for r in src.rows) == 4827
    assert sum(r.label_name == "spam" for r in src.rows) == 747
    assert src.file_sha256 == sd.EXPECTED_FILE_SHA256
    assert src.archive_sha256 == sd.EXPECTED_ARCHIVE_SHA256
    assert src.encoding == "utf-8"
    assert [r.source_line for r in src.rows] == list(range(1, 5575))


@needs_raw
def test_source_text_kept_exactly():
    src = sd.read_raw_source()
    raw_lines = sd.RAW_FILE.read_bytes().decode("utf-8").split("\n")
    for r in src.rows[:: 97]:
        assert raw_lines[r.source_line - 1] == f"{r.label_name}\t{r.text}"
    # C1 control chars from cp1252 survive untouched.
    assert any("\x92" in r.text for r in src.rows)


def test_parser_rejects_malformed():
    assert len(sd.parse_raw_text("ham\thi\nspam\tWIN\n")) == 2
    assert len(sd.parse_raw_text("ham\thi")) == 1  # no trailing newline is fine
    row = sd.parse_raw_text("ham\ta\tb\n")[0]
    assert row.text == "a\tb" and row.source_line == 1
    with pytest.raises(sd.DataIntegrityError):
        sd.parse_raw_text("ham hi\n")
    with pytest.raises(sd.DataIntegrityError):
        sd.parse_raw_text("eggs\thi\n")
    with pytest.raises(sd.DataIntegrityError):
        sd.parse_raw_text("ham\thi\n\nham\tyo\n")


def test_decode_fallback_is_lossless():
    text, enc = sd.decode_raw("café".encode("utf-8"))
    assert (text, enc) == ("café", "utf-8")
    text, enc = sd.decode_raw(b"caf\xe9 \x92")
    assert enc == "latin-1 (fallback)"
    assert text.encode("latin-1") == b"caf\xe9 \x92"


def test_normalization_rules():
    n = sd.normalize_for_grouping
    assert n("  Hello\t\nWORLD  ") == "hello world"
    assert n("I'll be there &lt;#&gt; mins") == n("i'll be there <#> mins")
    assert n("T&amp;C apply") == n("T&C apply")
    assert n("&amp;lt;") == "&lt;"  # single pass, no double decode
    assert n("ＡＢＣ …") == "abc ..."  # NFKC full-width + ellipsis
    assert n("STRASSE") == n("straße")  # casefold
    assert n("call me") != n("call me!")  # punctuation preserved


def test_source_vs_group_hash_semantics():
    a, b = "Free entry NOW", "free   ENTRY now"
    assert source_sha256(a) != source_sha256(b)
    ga = group_sha256(sd.normalize_for_grouping(a))
    gb = group_sha256(sd.normalize_for_grouping(b))
    assert ga == gb
    assert source_sha256(a) != ga  # different inputs to the hash
    rows = [sd.RawRow(1, "spam", a), sd.RawRow(2, "spam", b)]
    out = sd.assign_splits(rows, seed=1)
    assert out[0].group_sha256 == out[1].group_sha256
    assert out[0].source_sha256 != out[1].source_sha256
    assert out[0].split == out[1].split
    assert [o.is_group_representative for o in out] == [True, False]
