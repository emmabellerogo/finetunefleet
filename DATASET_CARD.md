# Dataset card: UCI SMS Spam Collection, FineTuneFleet version `uci-sms-v1-s42-0eca4351`

Every figure here is from `results/dataset/uci-sms-v1-s42-0eca4351.json`, which
`scripts/load_sms.py` computes. The full procedure is in [data/README.md](data/README.md).

## Source

| Item | Value |
|---|---|
| Dataset | SMS Spam Collection, UCI Machine Learning Repository, dataset 228 |
| URL | https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Citation | Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results.* DocEng '11, pp. 259–262. DOI 10.24432/C5CC84 |
| Pinned checksums | archive `1587ea43…963ce3`; extracted file `7d039a24…c239d`, verified on every load |
| Language | English, mostly UK and Singapore usage, with period slang and abbreviations |
| Size | 5,574 messages: 4,827 ham, 747 spam (13.40% spam) |

**Composition (from the authors' `readme`, which ships with the archive):**
- **Grumbletext:** 425 spam messages, extracted by hand from this UK forum, where phone users
  posted complaints about SMS spam.
- **Caroline Tagg's PhD thesis:** 450 ham messages.
- **NUS SMS Corpus:** 3,375 ham messages. These are mostly from students at the National
  University of Singapore, who volunteered them and "were made aware that their
  contributions were going to be made publicly available".
- **SMS Spam Corpus v.0.1 Big:** 1,002 ham and 322 spam messages.

## Cleaning

- **Text:** kept byte for byte, including about 50 leftover cp1252 control characters. The
  models see the original text.
- **Duplicates:** messages are grouped by a normalised form of the text: `&lt;`, `&gt;` and
  `&amp;` decoded, Unicode NFKC, casefold, whitespace collapsed. The normalised form is used
  only to find duplicates.
- **Groups:**
  - The corpus forms 5,159 groups. 290 of them have more than one row; the largest has 30.
  - 415 non-representative rows are dropped from training and evaluation: 403 exact
    duplicates and 12 merged by normalisation.
  - **0** groups have conflicting labels, so **0** rows are excluded.

## Split

Whole groups are assigned to a split, stratified by label, using `random.Random(42)` over
groups sorted by their hash. The target is 70/15/15.

| Split | Rows (ham / spam) | Representatives (ham / spam) | Spam % of representatives |
|---|---|---|---|
| train | 3,908 (3,383 / 525) | 3,611 (3,162 / 449) | 12.43 |
| validation | 828 (719 / 109) | 774 (678 / 96) | 12.40 |
| test | 838 (725 / 113) | 774 (677 / 97) | 12.53 |

**Why this prevents leakage.** Exact and near-duplicate messages share a group, and a group
is never split. The recorded checks give **0** overlap between any pair of splits for group
hashes, exact-text hashes and normalised text. No group spans two splits.

**Fingerprint:** `0eca4351890ecc7b58f13613bc6558c3ab77c3cf6de33fdb2abcd50bdee8e862`, over the
per-row split assignment. `load_records()` rebuilds the split from the raw file and refuses to
run if it differs from the committed `data/splits/uci-sms-v1-s42-0eca4351.csv`.

## Length distribution (characters, all raw rows)

| Label | Min | Median | 95th percentile | Max |
|---|---|---|---|---|
| ham | 2 | 52 | 159 | 910 |
| spam | 13 | 149 | 162 | 223 |

Spam messages are longer and narrower in length, which a model can partly exploit.
Distributions for each split are in the JSON file.

## Tokenization

| Model | Tokenizer | Max length | Truncation |
|---|---|---|---|
| Fine-tuned DistilBERT | `distilbert-base-uncased` WordPiece, lowercased | 128 tokens | message truncated; this rarely applies given the lengths above |
| Zero-shot MobileBERT-MNLI | `mobilebert-uncased` WordPiece | 256 tokens | only the message (the premise) is truncated, never the hypothesis |

## Where it is stored

| Location | Contents | Message text? |
|---|---|---|
| `data/raw/` (git-ignored) | the downloaded archive and file | yes, local only |
| `data/splits/uci-sms-v1-s42-0eca4351.csv` (committed) | row number, hashes, label, split, representative flag | **no** |
| `results/dataset/…json` (committed) | counts, lengths, leakage checks | **no** |
| Supabase `documents` | all 5,574 rows with `text`, `label`, `label_name` and `split`, plus provenance | yes; RLS blocks the anon key (checked: 401, code 42501) |

**Loading:** the rows were loaded by `scripts/load_sms.py --apply`, which is idempotent on
`(dataset_version, source_line)`. `db/load.py` builds the same rows as a Hugging Face
`datasets.Dataset` and uses the same upsert.

## Known biases and limitations

- **Age:** the collection predates many current scam formats.
- **Who is represented:** the genuine messages over-represent a few communities (UK forum
  users, Singapore university volunteers), so other dialects, code-switching and other
  languages are scarce.
- **Labels:** each message has one label from the original collection. Label noise was not
  audited.
- **Spam is a minority:** the class is about 12.5% of the data, so F1 on the spam class is
  the headline metric rather than accuracy. A model that labels everything ham scores 87.5%
  accuracy.
- **Consent and privacy:** the messages come from real people and may contain names or
  numbers. The project does not republish the text: it is not committed to Git, and the
  dashboard cannot read it.
