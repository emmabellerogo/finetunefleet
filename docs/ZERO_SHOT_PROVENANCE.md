# Zero-shot baseline: candidate provenance and decision

Workstream B, 2026-12-07. Question per candidate: does its training data include
the UCI SMS Spam Collection or any SMS/spam-classification task? If it does, the
"zero-shot" score would be contaminated and the candidate is rejected.
Selection order: clean provenance > fits memory (512 MB, together with the
fine-tuned model) > reasonable zero-shot quality.

## Candidates

| Candidate (pinned revision) | Training data (primary source) | SMS-spam exposure | Size (fp32 weights) | Decision |
|---|---|---|---|---|
| `google/flan-t5-small` @ `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab` | Flan 2022 collection, which includes Natural Instructions v2 tasks | **Yes, verified**: `flan_collection_info.csv` in google-research/FLAN (commit `e9e4ec6e2701182c7a91af176f705310da541277`), row `NIv2,sms_spam_collection_v.1,task109_smsspamcollection_spamsmsdetection,Spam Classification`. The NIv2 task file has `"Source": ["sms_spam_collection_v.1"]` and asks to label text messages spam/ham. | 308 MB | **Rejected** (contamination) |
| `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33` (and the whole `*-zeroshot-v1.x` family, incl. xtremedistil) | 33 datasets: NLI and reformatted classification data | **Yes, verified**: model card lists `spam` among training datasets (hypothesis "This example sms is spam."); `v1_human_data/datasets_overview.csv` in MoritzLaurer/zeroshot-classifier maps `sms_spam` to UCI dataset 228 / HF `sms_spam`, `used_in_v1.0=TRUE, used_in_v1.1=TRUE`. | ≥ 70M params | **Rejected** (contamination) |
| `cross-encoder/nli-MiniLM2-L6-H768` @ `b95119ce93d3e065de6214e38cd4a97b0f2f2c6d` | SNLI + MultiNLI (model card); base `nreimers/MiniLMv2-L6-H768-distilled-from-RoBERTa-Large` | None listed. The RoBERTa teacher's pre-training corpus includes web crawls (CC-News, OpenWebText), so incidental exposure cannot be ruled out. | 328 MB | Rejected on **memory** (too big to share 512 MB) |
| `typeform/distilbert-base-uncased-mnli` @ `cfa538a0fddbbd978fefe8966c1aeff7ad409c90` | `distilbert-base-uncased` (BookCorpus + English Wikipedia) fine-tuned on MultiNLI (card: `datasets: multi_nli`) | None listed | 268 MB | Clean, but **peak 538 MB** with bert-mini on macOS: rejected on memory |
| **`typeform/mobilebert-uncased-mnli` @ `7bde1575aeaec3819a2ed901a35f114faf4a5318`** | `google/mobilebert-uncased` (@ `1f90a6c24c7879273a291d34a849033eba2dbc0f`) fine-tuned on MultiNLI (card: `datasets: multi_nli`, `finetuning_task: mnli` in config.json). MobileBERT paper: "we use the BooksCorpus (Zhu et al., 2015) and English Wikipedia as our pre-training data." | None listed | 98 MB (25M params) | **Selected** |

MultiNLI genres (fiction, government, Slate, telephone speech, travel, plus
letters, 9/11 report, face-to-face, OUP, verbatim) contain no SMS spam task.

## What was verified vs. not verifiable

Verified from primary sources:
* Flan 2022 includes NIv2 task109 (SMS Spam Collection), so flan-t5 is contaminated.
* MoritzLaurer zeroshot v1.0/v1.1 trained on `sms_spam` (UCI 228), so it is contaminated.
* The model cards / configs of the Typeform MNLI models declare MultiNLI as the only
  fine-tuning dataset, and the MobileBERT paper names BooksCorpus + Wikipedia.

Not verifiable:
* Typeform published no training script, logs or data manifest. The MNLI-only claim
  rests on the model card and the config's `finetuning_task: mnli`.
* Pre-training corpora (BooksCorpus, Wikipedia) are not text-searchable by us here. We
  cannot exclude that a few spam-like strings appear in them. There is no evidence of
  the SMS Spam Collection or a spam-classification objective.

## Zero-shot method (fixed a priori)

* NLI single-label scheme: premise = SMS text; hypotheses
  "This is an advertisement." (spam) and "This is a conversation between friends." (ham).
  P(spam) = softmax over the two entailment logits. Label spam iff P(spam) >= 0.5.
  max_length 256, premise-only truncation. Implemented in `shared/zero_shot.py`.
  Manifest: `artifacts/zero_shot_mobilebert_mnli/manifest.json`.
* How it was fixed: before any row of the SMS corpus was read, 7 template/verbalizer
  variants (e.g. "This text message is spam / not spam") were tried on **8 invented
  messages** (4 spam-like, 4 personal) on mobilebert-mnli and distilbert-mnli. The
  literal "spam / not spam" wording behaved close to chance (MNLI models handle the word
  "spam" and negated hypotheses poorly). The "advertisement vs. conversation between
  friends" wording ranked the invented messages best and was frozen. No validation or
  test data was used for this choice, and the threshold is **not** calibrated.
* Expect a weak baseline. Small MNLI models are a poor fit for this domain. That is the
  price of clean provenance and the 512 MB budget.

## Sources

* FLAN collection task list: https://github.com/google-research/FLAN/blob/main/flan/v2/flan_collection_info.csv
* NIv2 task109: https://github.com/allenai/natural-instructions/blob/master/tasks/task109_smsspamcollection_spamsmsdetection.json
* flan-t5-small card: https://huggingface.co/google/flan-t5-small
* MoritzLaurer xsmall card: https://huggingface.co/MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33
* MoritzLaurer large card (spam hypothesis): https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v1.1-all-33
* Dataset overview: https://github.com/MoritzLaurer/zeroshot-classifier/blob/main/v1_human_data/datasets_overview.csv
* cross-encoder card: https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768
* typeform/distilbert-base-uncased-mnli card: https://huggingface.co/typeform/distilbert-base-uncased-mnli
* typeform/mobilebert-uncased-mnli card + config: https://huggingface.co/typeform/mobilebert-uncased-mnli
* MobileBERT paper: https://arxiv.org/abs/2004.02984
* Revisions: Hugging Face API `https://huggingface.co/api/models/<id>` (`sha`), 2026-12-07.
