# Model card: FineTuneFleet SMS spam classifier

Every number on this card comes from committed result files (`results/experiments/distilbert/`,
`results/experiments/compression/`) or from the cloud evidence in `docs/DEPLOYMENT.md`. The
dashboard shows a shorter version of this card (`ui/content/model_card.md`).

## Model details

| Item | Value |
|---|---|
| Evaluated model | `ft_distilbert_lr5e-5_bs32_ep3_s42` (Supabase experiment 7) |
| Served model (`/predict`) | `ft_distilbert_lr5e-5_bs32_ep3_s42__int8` (experiment 10): the same weights stored as int8 with one float32 scale per row; arithmetic in float32; the `classifier` layer, biases and LayerNorms stay float32 |
| Base model | `distilbert/distilbert-base-uncased`, revision `12040accade4e8a0f71eabdb258fecc2e7e948be` |
| Architecture | DistilBERT encoder with a 2-label sequence-classification head |
| Training | Hugging Face `Trainer`, learning rate 5e-5, batch 32, 3 epochs, weight decay 0.01, warmup 6%, linear schedule, seed 42, max length 128; best checkpoint chosen by validation spam F1 (step 226) |
| Training compute | CPU, Apple M2, 4 threads, 467.47 s |
| Software | torch 2.4.1, transformers 4.44.2 |
| Output | `spam` or `ham`, plus the spam probability (softmax); label spam if the probability ≥ 0.5 |
| Baseline served beside it | `/predict_zero_shot`: `typeform/mobilebert-uncased-mnli` (revision `7bde1575…`), used as-is through NLI entailment (experiment 5) |
| Weights | GitHub Release `model-v2-distilbert`, bundle sha256 `0935fb1d…c54c1`, pinned in `deploy/artifact_lock.json` |
| Owner | Emma Rogoveanu (sole contributor; see the README's contributions section) |

## Intended use

- **Who:** a small communications team receiving messages through a public inbound-SMS form.
- **What:** flag likely spam so staff read genuine messages first. A person reviews flagged
  messages; nothing is deleted unseen.
- **Input:** one English SMS of up to 1,000 characters (the API rejects longer input).

## Out of scope

- Deleting messages or blocking senders without human review.
- Other languages, emails, long documents, or attachments.
- Judging whether a message is true, urgent, abusive, or a security threat. The model only
  separates promotional or scam-style messages from genuine ones.
- Profiling or scoring people or phone numbers.

## Training data

The model was trained on the UCI SMS Spam Collection (CC BY 4.0), dataset version
`uci-sms-v1-s42-0eca4351`, train split. The train split is 3,611 deduplicated messages, 449
of them spam. See [DATASET_CARD.md](DATASET_CARD.md).

## Evaluation

The metric is spam F1, with 95% bootstrap intervals (2,000 resamples, seed 20261207).
Differences between models use a paired bootstrap.

**Selection (validation, 774 messages, 96 spam):**
- **How it was chosen:** this run had the highest validation spam F1 of three pre-registered
  DistilBERT configurations: 0.9681 [0.9399, 0.9894].
- **The tie:** it tied exactly with `lr5e-5_bs16_ep4` (paired Δ 0.0000 [−0.0164, +0.0159]),
  and the pre-registered order chose it.

**Test (774 messages, 97 spam). Results of the evaluated float32 run:**

| Metric | Fine-tuned DistilBERT | Zero-shot MobileBERT-MNLI |
|---|---|---|
| Spam F1 | **0.9368** [0.8980, 0.9706] | 0.5119 [0.4373, 0.5800] |
| Spam precision | 0.9570 [0.9118, 0.9903] | 0.3827 |
| Spam recall | 0.9175 [0.8587, 0.9688] | 0.7732 |
| Accuracy | 0.9845 [0.9755, 0.9922] | 0.8152 |
| Confusion (TP / FP / FN / TN) | 89 / 4 / 8 / 673 | 75 / 121 / 22 / 556 |

- **Δ spam F1, fine-tuned − zero-shot (paired):** **+0.4249** [0.3559, 0.4974].
- **Ranking scores, fine-tuned:** AUROC 0.9958; average precision 0.9816.
- **Supplementary:** the earlier BERT-Mini run `ft_bertmini_lr3e-4_s42` scored test F1 0.9424
  [0.9050, 0.9732]. DistilBERT − BERT-Mini is −0.0056 [−0.0287, +0.0152], so there is no
  detectable difference. DistilBERT is served because the brief requires it, not because it
  scored higher.
- **Test-split disclosure:** the test split was first scored on 2026-12-07 for BERT-Mini and
  the zero-shot baseline. This DistilBERT result is a second, pre-registered use of that
  split, made after the validation-only selection was committed (`87a25e6`).

**The served int8 variant was checked on validation only:**
- **Fidelity:** it gave the same label as the original on all 774 messages; spam F1
  difference 0.0000 [0.0000, 0.0000]; max probability difference 0.022.
- **Integrity:** at startup the API refuses to serve unless the variant's state fingerprint
  equals the validated one (`e4aefe21…57c28`).
- **No test score:** it was not scored on test, so the test results above belong to the
  float32 run.

## Performance on the deployed host

Measured on Render Free (0.1 CPU) on 2026-12-07, with a fixed batch of 20 synthetic messages
per model:

| Measure | Value |
|---|---|
| Mean server time per message, fine-tuned (int8) | 1,758.1 ms |
| Mean server time per message, zero-shot | 439.9 ms |
| Dashboard round trip, whole batch, both models | 44,133 ms |
| Process memory (`/metrics` RSS) | 758.4 MB, against 512 MB advertised. **Unresolved** |

For comparison, a local Mac measurement of the float32 model (single message, 1 thread) gave a
p50 of 18.92 ms. That is not a Render measurement.

## Limitations

- **Old, regional data.** The corpus is more than ten years old and mostly UK and Singapore
  English. Newer scam styles (parcel fees, crypto, bank impersonation, QR lures) and other
  dialects or languages are under-represented.
- **Both kinds of error.** On test, 8 of 97 spam messages were missed and 4 of 677 genuine
  messages were flagged. A genuine message that sounds promotional is the most likely false
  alarm.
- **Small evaluation set.** 97 spam messages in test give wide intervals; see the CIs.
- **Uncalibrated probabilities.** Spam probabilities are scores, not calibrated likelihoods.
- **Hosting.** In the one measured batch on 0.1 CPU it was slower than the zero-shot
  baseline. The memory fit on the
  free plan is unproven, so the service may be restarted for memory.

## Foreseeable misuse

- **Silent auto-deletion** of flagged messages, which would drop genuine messages from the
  public.
- **Profiling or blocking** individual senders on the basis of spam scores.
- **Evasion probing.** Repeatedly querying the public endpoint to find wording that slips
  through. A production deployment should rate-limit or restrict access.
- **Off-label use** for email, other languages, or content moderation.

## Privacy

- **Submitted text:** the API stores a keyed HMAC-SHA256 hash of each input, its length,
  label, probability, latency and the serving `experiment_id`. It never stores the text, in
  the database or in application logs.
- **Unlogged predictions:** if the log write fails, the API returns 503 and no prediction.
- **The dashboard:** the dashboard's anon key cannot read `predictions` or `documents`.

## Ethical considerations

The people whose messages make up the corpus did not write them to train a classifier. The
service uses the public, licensed release, attributes it, keeps its text out of anon reach,
and stores no text from new users. Errors fall on real senders, so the model is presented as
a triage aid with its error rates and intervals visible, not as an automatic filter.
