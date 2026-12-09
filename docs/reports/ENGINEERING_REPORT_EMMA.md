# Engineering report: FineTuneFleet (Product 6)

**Author:** Emma Rogoveanu
**Course:** AIT-204 / CST-435, Topic 6

## Decision justification

**The task and the data.** The customer is a small communications team that reviews messages
from a public inbound-SMS form, so the task is SMS spam classification (variant A).
- **Dataset:** the UCI SMS Spam Collection (5,574 English messages, CC BY 4.0), which matches
  the input type.
- **Leakage control:** duplicates were grouped and whole groups assigned to splits (3,611
  training, 774 validation, 774 test), with no text shared between splits.
- **Headline metric:** spam is about 12.5% of messages, so labelling everything "ham" scores
  87.5% accuracy. Spam F1 is the headline metric.

**The model.** The brief specifies `distilbert-base-uncased`.
- **The sweep:** three configurations, varying learning rate, batch size and epochs, were
  registered in the repository before training. Their validation spam F1 scores were 0.9681,
  0.9622 and 0.9681.
- **The tie:** the two best runs had identical validation confusion counts (paired difference
  0.0000, 95% CI [−0.0164, +0.0159]). Validation cannot separate them, which is not proof
  they are equivalent; the pre-registered order selected `lr5e-5_bs32_ep3`.
- **Test results (original float32 run):** on the held-out test set it reached spam F1 **0.9368** [0.8980, 0.9706],
  precision 0.9570 and recall 0.9175.
- **Supplementary BERT-Mini:** an earlier sweep scored 0.9424 on test (paired difference
  −0.0056 [−0.0287, +0.0152], no detectable gap), so DistilBERT was chosen for the brief's
  requirement, not higher accuracy.
- **Disclosure:** the test split had already been scored once for BERT-Mini, so the DistilBERT
  figure is a second, pre-registered use of it, not a first untouched evaluation.

**Is it good enough?** Yes, for triage with human review.
- **Against the baseline:** zero-shot MobileBERT-MNLI scored 0.5119 [0.4373, 0.5800]. The
  improvement is **+0.4249** [0.3559, 0.4974], far from zero.
- **In practice:** on 774 test messages the original fine-tuned model missed 8 of 97 spam messages and
  flagged 4 of 677 genuine ones.
- **For this team:** a reviewed spam folder with four false alarms per 677 genuine messages is
  workable. Automatic deletion would not be acceptable.

**Is it cheaper?** Yes in fees, but only slightly.
- **The small model** runs on free plans (Render, Supabase and Streamlit Community Cloud) for
  $0 per month.
- **The frontier estimate:** at the posted price for `gpt-6.2-sol` ($2 per million input
  tokens, $10 per million output tokens, checked 2026-12-07), 2,000 messages a month comes
  to about $0.45.
- **Both figures are small.** The estimate excludes development labour, and no frontier
  accuracy was measured. The real gain is avoiding an additional external LLM API, not money.
  Submitted text is still processed by Streamlit and Render, but not stored.

**Is it faster?** Not in the batch we measured.
- **Measured once on Render's 0.1 CPU:** a fixed batch of 20 synthetic messages per model averaged
  **1,758.1 ms** per message for the fine-tuned model and 439.9 ms for the zero-shot model.
- **Possible cause:** the served model stores 8-bit weights and rebuilds them per request
  (not measured separately).
- **Separate evidence for the served model:** this compressed variant gave the same label as
  the original on all 774 validation messages. It was not scored on test; the test figures
  above describe only the original weights.

**Unresolved: memory.** The service reported 758.4 MB of process memory against the plan's
advertised 512 MB, so a reliable fit is not established.

**Recommendation.** Adopt the fine-tuned model as a triage aid with human review. It is good
enough and costs nothing in fees, but it was slower in the measured batch and its free hosting
is unproven.

## Ethical reflection

**Risk: unequal errors.** The training messages are more than ten years old and come mostly
from UK and Singapore English speakers.
- **Who could bear the errors:** genuine senders who write differently, such as other
  dialects, code-switching, or promotional-sounding community announcements, may be flagged
  more often. This is an unmeasured risk: no per-group error rates were evaluated.
- **Misuse:** using the score to delete messages or block numbers automatically.

**Mitigations built into the service:**
- **Uncertainty is visible.** Every response returns the spam probability, not only a label,
  and the dashboard shows confidence intervals next to every metric.
- **Every decision is traceable.** Each prediction is logged with the experiment that produced
  it, so a disputed decision can be traced to a specific model and its recorded error rates.
- **No unrecorded predictions.** If the log cannot be written, the API returns an error
  instead of an unrecorded prediction.
- **Documented limits:** the model card rules out automatic deletion and profiling.

**What I would add:** a review queue instead of deletion, and periodic false-positive audits
on recent, consented samples.

**What is persisted, and what is not:**
- **Persisted:** the public corpus in `documents`, which the dashboard's key cannot read.
  Experiment metrics are persisted too.
- **Per prediction:** a keyed hash of the text, its length, label, probability, latency and
  serving experiment.
- **Never persisted:** the text submitted to the service, in the database or in application
  logs.
- **Why a keyed hash:** it supports auditing without storing words, and it can't be checked
  against guessed texts without the server's secret key.

## Worldview reflection

"Do not withhold good from those to whom it is due, when it is in your power to do it"
(Proverbs 3:27, ESV). The model's skill comes from people who wrote these messages for other
purposes, then had them published for research.

**What the service owes them:**
- **Credit:** the dataset is cited and its licence followed.
- **Restraint:** their words are not republished further. The text is kept out of Git and out
  of the dashboard's reach.
- **Honesty:** the 8 missed spam messages, 4 false alarms, slower latency and unresolved
  memory figure are all reported.

**What it owes new users:** it is in the service's power to store nothing they write, so it
stores only a keyed hash, the label it gave them, and the model that decided it.
