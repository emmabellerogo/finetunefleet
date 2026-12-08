# Data: UCI SMS Spam Collection

## Source and license

- **Dataset:** SMS Spam Collection, UCI Machine Learning Repository (dataset 228).
- **URL:** <https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip>
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Citation:** Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011).
  *Contributions to the Study of SMS Spam Filtering: New Collection and Results.*
  Proceedings of the 11th ACM Symposium on Document Engineering (DocEng '11),
  Mountain View, CA, USA, pp. 259–262. Dataset DOI: 10.24432/C5CC84.

Pinned checksums (verified by `shared/sms_data.py` on every load):

| File | SHA-256 |
|---|---|
| `sms_spam_collection.zip` | `1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3` |
| `SMSSpamCollection` (extracted) | `7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d` |

## What is committed and what is ignored

| Path | Git | Contents |
|---|---|---|
| `data/raw/` | **ignored** | The archive, the extracted `SMSSpamCollection` and `readme`. Holds message text. |
| `data/splits/<dataset_version>.csv` | committed | Split assignment per row: `source_line, source_sha256, group_sha256, label, split, is_group_representative, exclusion_reason`. **No message text.** |
| `results/dataset/<dataset_version>.json` | committed | Counts, length distributions and leakage checks. No message text. |

## Reproduce

```bash
# Offline if data/raw/ exists. --download fetches the archive only if missing and checks its SHA-256.
.venv/bin/python -m scripts.load_sms            # dry run (default): writes the CSV and JSON above
.venv/bin/python -m pytest tests/test_data_*.py -q
```

`--apply` also upserts `dataset_versions`, then `documents`, into Supabase
(`SUPABASE_URL` / `SUPABASE_SERVICE_KEY` from the environment). Rows go in
batches of 500 and are idempotent on `(dataset_version, source_line)`. Only a
person should run this, after migration `002_finetunefleet.sql` has been applied.

In Python (workstream B):

```python
from shared.sms_data import load_records, split_texts, dataset_version_info
records = load_records()                  # all 5574 rows, CSV-verified
X_train, y_train = split_texts(records, "train")   # representatives only; 0=ham, 1=spam
info = dataset_version_info()             # DatasetVersion (fingerprint, counts, ...)
```

`load_records` recomputes the split from the raw file and raises
`DataIntegrityError` if `data/splits/<version>.csv` is missing or differs.

## Parsing

Each line is `label<TAB>text`, with lines separated by `\n` and a single
trailing newline. The file is decoded as strict UTF-8. If that ever fails, the
parser falls back to Latin-1, which is lossless byte for byte, and records the
encoding it used. The pinned file decodes as UTF-8. Message text is kept
**exactly**, including about 50 C1 control characters (e.g. U+0092) left over
from cp1252. `source_line` is 1-based.

## Normalization (`nfkc-casefold-htmlent3-ws-v1`)

The normalization is used **only** to detect duplicates. Models see the exact source text.

1. Decode three HTML entities, `&lt;` `&gt;` `&amp;`, in one pass. The corpus
   has 314 `&lt;`, 314 `&gt;` and 88 `&amp;`, alongside about 200 raw `&` and
   a few raw `<`/`>`, so one character appears in two encodings. No other
   entities occur. On this corpus the step changes no grouping (5159 groups
   either way).
2. Unicode NFKC, 3. `casefold()`, 4. collapse whitespace runs to one space and strip.

Punctuation, digits and spelling are not touched.

## Duplicate and conflicting-label policy

- `source_sha256` = SHA-256 of the exact text (row identity). `group_sha256` =
  SHA-256 of the normalized text (duplicate-group key).
- A group whose rows carry both labels: every row gets `split=excluded`,
  `exclusion_reason=conflicting_labels`, and no representative.
- Every other group has one representative, its lowest `source_line`. The
  other members share the group's split but have `is_group_representative=false`.
  Training and evaluation use representatives only.

## Split

Whole groups are assigned, stratified by group label, with `random.Random(42)`
over groups sorted by `group_sha256` (ham first, then spam). The targets are
70/15/15 % of groups per label for train/validation/test, rounded half up,
with test taking the remainder. The result does not depend on `PYTHONHASHSEED`
or dict order (tested).

- **Fingerprint:** SHA-256 over lines `source_line\tgroup_sha256\tlabel\tsplit\t{0|1}\n`, sorted by `source_line`.
- **`dataset_version`:** `uci-sms-v1-s<seed>-<first 8 hex of fingerprint>`.

## Current version (computed by `scripts.load_sms`, dry run)

- `dataset_version`: **`uci-sms-v1-s42-0eca4351`**
- fingerprint: `0eca4351890ecc7b58f13613bc6558c3ab77c3cf6de33fdb2abcd50bdee8e862`
- Raw: 5574 rows (4827 ham / 747 spam, 13.402 % spam).
- 5159 duplicate groups, all single-label: **0 conflicting groups, 0 excluded rows**.
- 290 groups have more than one row (705 rows in total; the largest group has 30 rows).
  415 non-representative rows are dropped from training/eval. 403 of them are
  exact duplicates (same `source_sha256`); 12 more are merged only by normalization.
- 5159 representatives, 12.444 % spam.

| split | rows ham | rows spam | rows | representatives ham | representatives spam | representatives (= groups) | spam % (reps) | share of reps % |
|---|---|---|---|---|---|---|---|---|
| train | 3383 | 525 | 3908 | 3162 | 449 | 3611 | 12.434 | 69.994 |
| validation | 719 | 109 | 828 | 678 | 96 | 774 | 12.403 | 15.003 |
| test | 725 | 113 | 838 | 677 | 97 | 774 | 12.532 | 15.003 |
| excluded | 0 | 0 | 0 | 0 | 0 | 0 | – | – |

Leakage checks (`group_sha256`, `source_sha256` and normalized text overlap
between each pair of splits, groups spanning splits, groups without exactly one
representative): all **0**.

Character length (all raw rows): ham min 2 / median 52 / p95 159 / max 910;
spam min 13 / median 149 / p95 162 / max 223. Per-split, per-label
distributions (min/p25/median/p75/p95/max) are in
`results/dataset/uci-sms-v1-s42-0eca4351.json`.
