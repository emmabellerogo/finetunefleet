## Model card: FineTuneFleet SMS spam triage model

> **Status: draft.** Items marked **TODO (pending real results)** are filled in
> once training and the final test evaluation are complete. No metric on this
> page is invented; published metrics appear in the "Live published results"
> box above, read from the results database.

### At a glance

| Item | Value |
|---|---|
| Task | Sort an incoming SMS into **spam** or **ham** (ham = a genuine message) |
| Deployed model (run name) | **TODO (pending real results)** |
| Base model | **TODO (pending real results)**: Hugging Face model id and revision |
| Model type | A small pre-trained language model, fine-tuned for two-way classification |
| Comparison baseline | A zero-shot model (no training on this task), served side by side on the Try It tab |
| Primary metric | Spam F1 on the held-out test set, with a 95% bootstrap interval |
| Decision threshold | **TODO (pending real results)**: from the model manifest (default 0.5) |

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
- **Splits:** train / validation / test. **TODO (pending real results):**
  dataset version, split counts and fingerprint.
- **Selection:** the training checkpoint and the configuration were chosen using
  **validation** spam F1 only. The test split was scored only after selection: first on 2026-12-07 for the earlier BERT-Mini selection, then once more, as a disclosed second pre-registered use, for the selected DistilBERT run.

### Evaluation results (test split)

| Metric | Value (95% bootstrap CI) |
|---|---|
| Spam F1 | **TODO (pending real results)** |
| Spam precision | **TODO (pending real results)** |
| Spam recall | **TODO (pending real results)** |
| Accuracy | **TODO (pending real results)** |
| Zero-shot baseline, spam F1 | **TODO (pending real results)** |
| Paired-bootstrap difference (fine-tuned minus zero-shot) | **TODO (pending real results)** |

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
- **Hosting.** Memory and latency figures measured on a laptop are provisional
  until measured on the deployed host.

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
