## Model card: FineTuneFleet SMS spam triage model

> **Status:** results below are copied from the committed result files
> (`results/experiments/distilbert/`, `results/experiments/compression/`). No metric on
> this page is invented; published metrics also appear in the "Live published results"
> box above, read from the results database.

### At a glance

| Item | Value |
|---|---|
| Task | Sort an incoming SMS into **spam** or **ham** (ham = a genuine message) |
| Deployed model (run name) | `ft_distilbert_lr5e-5_bs32_ep3_s42__int8`: an int8-weight serving variant (float32 arithmetic) of the evaluated, validation-selected run `ft_distilbert_lr5e-5_bs32_ep3_s42` |
| Base model | `distilbert/distilbert-base-uncased` at revision `12040accade4e8a0f71eabdb258fecc2e7e948be` |
| Model type | A small pre-trained language model, fine-tuned for two-way classification |
| Comparison baseline | Zero-shot `typeform/mobilebert-uncased-mnli` (revision `7bde1575…`), no training on this task, served unchanged side by side on the Try It tab |
| Primary metric | Spam F1 on the held-out test set, with a 95% bootstrap interval |
| Decision threshold | 0.5 (from the model manifest) |

### Intended use

- **Who:** a small communications team that runs a public inbound-SMS form.
- **What:** flag incoming messages as likely spam so staff can read genuine
  messages first. A person stays in the loop: spam-flagged messages should be
  moved to a review queue, not deleted unseen.
- **Inputs:** a single English SMS of up to 1000 characters.
- **Outputs:** a label (`spam` / `ham`) and a spam probability between 0 and 1.

### Out of scope

- Automatic deletion or blocking of senders without human review.
- Languages other than English, long emails, or messages with attachments.
- Judging whether a message is true, urgent, abusive or a security threat.
  It only separates unsolicited promotional or scam-style messages from
  genuine ones.

### Training data

- **Source:** the public *SMS Spam Collection* (UCI Machine Learning
  Repository, CC BY 4.0): 5,574 English SMS messages, about 13% labelled spam,
  collected over a decade ago, largely from the UK and Singapore.
- **Cleaning:** exact and near-duplicate messages are grouped, and every group
  is kept in a single split so the same text never appears in both training and
  evaluation.
- **Splits:** dataset version `uci-sms-v1-s42-0eca4351` (fingerprint `0eca4351…`):
  train 3,611 groups (449 spam), validation 774 (96 spam), test 774 (97 spam).
- **Selection:** the training checkpoint and the configuration were chosen using
  **validation** spam F1 only. The test split was scored only after selection: first on 2026-12-07 for the earlier BERT-Mini selection, then once more, as a disclosed second pre-registered use, for the selected DistilBERT run.

### Evaluation results (test split, 774 messages, 97 spam)

These are the results of the ORIGINAL evaluated run `ft_distilbert_lr5e-5_bs32_ep3_s42`
(float32). This was a second, pre-registered use of the test split (the first, on
2026-12-07, was for the earlier BERT-Mini selection).

| Metric | Value (95% bootstrap CI) |
|---|---|
| Spam F1 | 0.9368 (0.8980–0.9706) |
| Spam precision | 0.9570 (0.9118–0.9903) |
| Spam recall | 0.9175 (0.8587–0.9688) |
| Accuracy | 0.9845 (0.9755–0.9922) |
| Zero-shot baseline, spam F1 | 0.5119 (0.4373–0.5800) |
| Paired-bootstrap difference (fine-tuned minus zero-shot) | +0.4249 (0.3559–0.4974) |

**The deployed variant was checked on validation only.** On the 774 validation messages,
the int8-weight variant gave the same label as the original on every message (0
disagreements; spam F1 difference 0.0000). It was not scored on the test split. The
zero-shot model failed the same check (11 and 15 disagreements), so it is served
unchanged.

Supplementary (not used for selection): the earlier BERT-Mini run
`ft_bertmini_lr3e-4_s42` scored test spam F1 0.9424 (0.9050–0.9732).

### Limitations

- **Old data.** The corpus predates many current scam styles (fake parcel
  fees, crypto offers, bank-impersonation links, QR-code lures). New scam
  wording may be missed.
- **Regional and language bias.** Mostly UK and Singapore English with period
  slang and abbreviations; other dialects, other languages and code-switching
  are not represented.
- **Errors go both ways.** Some spam will be marked ham (missed) and some
  genuine messages will be marked spam (false alarms). A genuine message that
  looks promotional, for example one mentioning a "free" event, is at risk.
- **Small evaluation set.** The corpus has only 747 spam messages in total, so
  the test split holds a small share of them and results carry real
  uncertainty; see the intervals.
- **Probability is not certainty.** Spam probabilities are model scores and
  are not calibrated guarantees.
- **Hosting.** On the deployed host (Render Free, 0.1 CPU), a fixed batch of 20
  messages averaged 1,758.1 ms per message for the deployed model and 439.9 ms for
  the zero-shot baseline. The service reported 758.4 MB of process memory, above the
  plan's advertised 512 MB; that discrepancy is unresolved, so the memory fit is not
  proven.

### Foreseeable misuse

- **Silent auto-deletion.** Using the label to delete messages unseen would
  silently drop genuine messages from members of the public.
- **Judging people.** Using spam scores to rate, profile or block individual
  senders or phone numbers.
- **Evasion probing.** Spammers could repeatedly query the public demo to find
  wording that slips through. Rate-limit or restrict access in production.
- **Off-label use.** Applying it to email, other languages, or content
  moderation (hate, harassment, misinformation), which it was not trained or
  evaluated for.
- **Over-trust.** Treating the leaderboard numbers as guarantees for a
  different inbox whose messages may look nothing like the training data.

### Privacy

The service does not store message text. Each prediction is logged with a
keyed hash of the input, the label, the probability, the latency and the
model that served it. This page holds only a public read-only database key.
