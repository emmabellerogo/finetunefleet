# FineTuneFleet: a fine-tuned SMS spam classifier as a service

AIT-204 / CST-435, Topic 6. Product 6 (CLC) and Product 6B "FleetDeck" (individual).
Task variant (A): SMS spam classification fine-tuned from `distilbert-base-uncased`.
**Emma Rogoveanu was the sole contributor to this project; there were no other team members.**

## Submission links

| Deliverable | Link |
|---|---|
| GitHub repository (Product 6) | https://github.com/emmabellerogo/finetunefleet |
| Render API (FastAPI) | https://finetunefleet-api-rg8c.onrender.com |
| Supabase project reference | `wjlzufgdhojpxxlgafyx` |
| CI (GitHub Actions, green) | https://github.com/emmabellerogo/finetunefleet/actions/runs/48001250708 |
| FleetDeck (Product 6B, Emma), Streamlit | https://finetunefleet-eddusrjp6wwepjh79cpuus.streamlit.app/ |
| FleetDeck branch (Product 6B, Emma) | https://github.com/emmabellerogo/finetunefleet/tree/emma-fleetdeck |
| FleetDeck README and deployment reflection | [docs/FLEETDECK_README.md](docs/FLEETDECK_README.md) |
| Engineering report, Emma Rogoveanu | [docs/reports/ENGINEERING_REPORT_EMMA.md](docs/reports/ENGINEERING_REPORT_EMMA.md) |
| Emma Rogoveanu — Product 6 walkthrough (video) | https://www.loom.com/share/41741d1c72304ea5bf8109dd4c501ea2 |

## Pitch

A small communications team runs a public inbound-SMS form. Genuine messages from the public
arrive mixed with promotions and scams. The team has read the marketing for frontier-LLM APIs
and asked one question: **would a fine-tuned small model on free-tier compute be cheaper,
faster, and good enough?**

FineTuneFleet answers it with a hosted service and recorded evidence. A DistilBERT model was
fine-tuned on the public UCI SMS Spam Collection. It is served next to a zero-shot baseline,
and every training run, evaluation and live prediction is recorded in Supabase, so a future
engineer can reproduce the choice.

**The short answer, from the recorded numbers:**
- **Good enough, with a person reviewing flagged messages.** Held-out test spam F1 is
  **0.9368** [95% CI 0.8980, 0.9706] for the original float32 run, against **0.5119** [0.4373, 0.5800] for the zero-shot
  baseline. The paired difference is **+0.4249** [0.3559, 0.4974].
- **Cheaper in fees.** Hosting costs **$0/month** on free plans. An illustrative frontier-LLM
  estimate is about **$0.45/month** for 2,000 messages. Both amounts are small, and the
  frontier model's quality and speed were not measured.
- **Not faster in the measured batch.** On Render Free, one 20-message batch
  averaged **1,758.1 ms** per message for the fine-tuned model and **439.9 ms** for zero-shot.
- **Hosting reliability is not proven.** The service reported **758.4 MB** of process memory
  against the 512 MB the free plan advertises. That discrepancy is unresolved.

## Architecture

```
          Product 6B (individual)                 Product 6
┌─────────────────────────────┐  HTTPS/JSON  ┌──────────────────────────────┐ service-role ┌───────────────────────┐
│ FleetDeck, Streamlit Cloud  │ ───────────► │ FastAPI on Render Free       │ ───────────► │ Supabase (Postgres)   │
│ ui/app.py                   │  /predict    │ api/main.py                  │  writes      │ documents             │
│ no weights, no ML libraries │  /predict_   │ /predict: DistilBERT (int8   │              │ experiments           │
│ no SQL, no writes           │  zero_shot   │   weights), experiment 10    │              │ evaluation_results    │
│                             │  /predict_   │ /predict_zero_shot: Mobile-  │              │ model_comparisons     │
│                             │  batch       │   BERT-MNLI zero-shot, exp. 5│              │ predictions (hash     │
│                             │              │ logs every prediction, or    │              │   only, never text)   │
│                             │              │ refuses (503) if it cannot   │              │ dataset_versions      │
│                             │ ◄─ anon key, read-only SELECT on summary tables ──────────► │ RLS on every table    │
└─────────────────────────────┘                                                             └───────────────────────┘
                                   ▲ weights: GitHub Release bundle (sha256-locked),
                                   │ fetched at build time; never in Git or Supabase
   Local training (Mac, CPU): HF Trainer → artifacts/ manifests, logs/trainer/, results/ → publish_results → Supabase
```

**Why the separation matters for a fine-tuning workflow:**
- **Training is offline; serving is fixed.** Runs are trained locally and published as rows.
  The API serves one pinned artifact, checked by sha256 against `deploy/artifact_lock.json`.
  It never trains, so a new experiment can't silently change what is served.
- **Every prediction is traceable.** Each `predictions` row carries the `experiment_id` of
  the run that served it, so live behaviour can be traced back to a specific training run
  and its recorded metrics.
- **Keys follow the tiers.** Only the API holds the service-role key and writes. The
  dashboard holds an anon key that can read only the summary tables (`experiments`,
  `evaluation_results`, `model_comparisons`, `dataset_versions`). It cannot read `documents`
  or `predictions`.
- **The dashboard can be replaced.** A classmate's dashboard can target the same API and
  experiment store without touching the model or the data.

### API endpoints (Render)

| Method | Path | Purpose |
|---|---|---|
| POST | `/predict` | Fine-tuned model; logs a `predictions` row joined to its experiment |
| POST | `/predict_zero_shot` | Zero-shot baseline on the same input; logged the same way |
| POST | `/predict_batch` | A fixed batch to both models (used by Cost & Latency) |
| GET | `/experiments` | Leaderboard read from Supabase |
| GET | `/healthz` | Liveness, and which models loaded |
| GET | `/version` | Build commit and served runs |
| GET | `/metrics` | Latency aggregates over recent logged predictions, plus process memory |

## Data

The dataset is the UCI SMS Spam Collection (CC BY 4.0, DOI 10.24432/C5CC84): 5,574 English
SMS messages, 747 of them spam. Full details are in the
[dataset card](DATASET_CARD.md) and [data/README.md](data/README.md).

- **Cleaning:**
  - Text is kept exactly as published.
  - Duplicates are found by a normalised form of the text: three HTML entities decoded,
    Unicode NFKC, casefold, whitespace collapsed.
  - That gives 5,159 duplicate groups, none of them with conflicting labels. Only one
    representative per group is used for training and evaluation.
- **Split:** whole groups are assigned to a split, stratified by label, with seed 42, at
  70/15/15.

  | Split | Representatives | Spam | Spam % |
  |---|---|---|---|
  | train | 3,611 | 449 | 12.43 |
  | validation | 774 | 96 | 12.40 |
  | test | 774 | 97 | 12.53 |
- **Why the split prevents leakage:** near-duplicates share a group, and a group never spans
  two splits. The recorded checks find **0** shared groups, exact texts or normalised texts
  between any two splits.
- **Tokenization:**
  - **Fine-tuned model:** the `distilbert-base-uncased` WordPiece tokenizer (lowercasing),
    truncation at 128 tokens. Ham median length is 52 characters and spam median is 149
    (95th percentiles 159 and 162), so almost no message is cut.
  - **Zero-shot model:** the MobileBERT tokenizer at 256 tokens, truncating only the message
    (the premise).
- **Loading:**
  - `documents` holds all 5,574 rows with their split labels (dataset version
    `uci-sms-v1-s42-0eca4351`).
  - The rows were loaded by `scripts/load_sms.py`, which is idempotent.
  - `db/load.py` is the brief's entry point. It builds the same rows through Hugging Face
    `datasets` and calls the same upsert.
  - DistilBERT training read the split through `datasets` (`data_pipeline: hf_datasets`).

## Experiments: hyperparameter sweep

These values come from the committed records in `results/experiments/` and `logs/trainer/`.
The same rows are published to the Supabase `experiments` and `evaluation_results` tables.
All runs use seed 42, max length 128, weight decay 0.01, warmup ratio 0.06, a linear
schedule, and CPU training on Apple M2.

**Headline metric:** validation spam F1 with its 95% bootstrap CI (2,000 resamples). Model
selection used validation only; the best checkpoint within each run was chosen by
validation spam F1.

### DistilBERT (`distilbert/distilbert-base-uncased`): the brief's variant (A)
| Run | LR | Batch | Epochs | Train time (s) | Best step | Val spam F1 [95% CI] | Val accuracy |
|---|---|---|---|---|---|---|---|
| **`ft_distilbert_lr5e-5_bs32_ep3_s42`** (selected; experiment 7) | 5e-5 | 32 | 3 | 467.47 | 226 | **0.9681** [0.9399, 0.9894] | 0.9922 |
| `ft_distilbert_lr2e-5_bs32_ep3_s42` | 2e-5 | 32 | 3 | 641.02 | 113 | 0.9622 [0.9319, 0.9872] | 0.9910 |
| `ft_distilbert_lr5e-5_bs16_ep4_s42` | 5e-5 | 16 | 4 | 1,670.73 | 678 | 0.9681 [0.9401, 0.9896] | 0.9922 |

- **Pre-registration:** the configurations and the selection rule were committed in
  `5387988`, before any DistilBERT run.
- **The tie:** the two 5e-5 runs tied exactly on validation (paired Δ 0.0000
  [−0.0164, +0.0159]): identical validation confusion counts. Validation cannot separate
  them; that does not make them equivalent. The pre-registered order chose the first.
- **A confound:** the third run changes batch size and epochs together, so its effect can't
  be attributed to either one.

### BERT-Mini (`google/bert_uncased_L-4_H-256_A-4`): earlier sweep, supplementary
| Run | LR | Batch | Epochs | Class weighting | Train time (s) | Val spam F1 [95% CI] |
|---|---|---|---|---|---|---|
| `ft_bertmini_lr3e-4_s42` (selected within BERT-Mini) | 3e-4 | 32 | 4 | none | 88.93 | 0.9733 [0.9474, 0.9943] |
| `ft_bertmini_ep8_s42` | 1e-4 | 32 | 8 | none | 159.37 (resumed part only) | 0.9630 [0.9326, 0.9866] |
| `ft_bertmini_baseline_s42` | 1e-4 | 32 | 4 | none | 112.27 | 0.9574 [0.9240, 0.9834] |
| `ft_bertmini_clsweight_s42` | 1e-4 | 32 | 4 | inverse frequency | 80.45 | 0.9529 [0.9184, 0.9800] |

BERT-Mini was swept first, before moving to the brief's DistilBERT base model. Its
runs are kept and published as supplementary evidence. They are not used to choose the
served model.

### Zero-shot baseline (no training)
| Run | Method | Val spam F1 [95% CI] |
|---|---|---|
| **`zero_shot_mobilebert_mnli`** (the baseline; experiment 5) | `typeform/mobilebert-uncased-mnli`, NLI entailment, prompt fixed before the corpus was read, threshold 0.5 | **0.5205** [0.4444, 0.5859] |
| `zero_shot_mobilebert_mnli_valtuned` (diagnostic only) | Same model, threshold tuned on validation | 0.6105 [0.5263, 0.6903] |

Two other zero-shot candidates were rejected because their training data includes this SMS
dataset ([docs/ZERO_SHOT_PROVENANCE.md](docs/ZERO_SHOT_PROVENANCE.md)).

### Final test results (774 messages, 97 spam)
| Model | Test spam F1 [95% CI] | Precision | Recall | Accuracy |
|---|---|---|---|---|
| DistilBERT `ft_distilbert_lr5e-5_bs32_ep3_s42` | **0.9368** [0.8980, 0.9706] | 0.9570 | 0.9175 | 0.9845 |
| Zero-shot `zero_shot_mobilebert_mnli` | 0.5119 [0.4373, 0.5800] | 0.3827 | 0.7732 | 0.8152 |
| BERT-Mini `ft_bertmini_lr3e-4_s42` (supplementary) | 0.9424 [0.9050, 0.9732] | 0.9574 | 0.9278 | 0.9858 |

**Paired-bootstrap differences in test spam F1:**
- **DistilBERT − zero-shot:** **+0.4249** [0.3559, 0.4974].
- **DistilBERT − BERT-Mini:** −0.0056 [−0.0287, +0.0152]. There is no detectable
  difference; this does not mean the two are equivalent.

**Disclosure:** the test split was first scored on 2026-12-07 for the BERT-Mini selection and
the zero-shot baseline. The DistilBERT test score is a **second, pre-registered use** of that
split, made after its validation-only selection was committed (`87a25e6`). It is not a first,
untouched evaluation.

### What is served
- **`/predict` serves `ft_distilbert_lr5e-5_bs32_ep3_s42__int8`** (experiment 10).
  - It holds the selected run's weights as int8 with per-row scales; the arithmetic stays
    float32.
  - It was built to fit the free plan, and it is rebuilt at startup from the unchanged,
    sha256-locked bundle.
  - It was checked on **validation only**: 0 label disagreements with the original out of
    774, spam F1 difference 0.0000.
  - **The test results above belong to the original float32 run, not to this variant.**
- **`/predict_zero_shot` serves the original zero-shot model unchanged** (experiment 5). Its
  int8 candidates failed the same check (11 and 15 disagreements).
- Details are in [docs/COMPRESSION.md](docs/COMPRESSION.md).

## Data persisted / not persisted

| Persisted (Supabase) | Not persisted |
|---|---|
| `documents`: the public UCI corpus text, label and split. The anon key cannot read it | **Text submitted to `/predict`, `/predict_zero_shot` or the dashboard**: not in the database, not in application logs, not in error messages |
| `experiments`, `evaluation_results`, `model_comparisons`: hyperparameters, metrics, CIs, artifact hashes | Phone numbers or sender identities (the API has no such fields). Render's platform access log records request lines and client addresses, never request bodies; that log is outside Supabase |
| `predictions`: a keyed hash of the input (HMAC-SHA256 under a server secret), character length, label, spam probability, latency, serving `experiment_id`, `request_id`, `source`, timestamp. The anon key cannot read it | Model weights (a GitHub Release, sha256-pinned) |

**Privacy statement.** The service keeps a keyed hash of submitted text, never the raw text.
The hash links repeat submissions of the same text for auditing, and without the server key
it can't be checked against guessed texts. A request whose prediction cannot be logged gets
a 503 and no prediction, so nothing is served without a record.
Submitted text is still processed in memory by Streamlit Community Cloud (the dashboard)
and Render (the API) to produce each prediction; neither tier stores it.

## Setup

**Local (Python 3.11):**
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt          # train + api (CPU torch) + ui + test deps
python -m pytest -q -rs                       # offline; live and weight-dependent tests skip with reasons
cp .env.example .env                          # SUPABASE_URL, SUPABASE_SERVICE_KEY, PREDICTION_HASH_KEY (API only)
HF_HUB_OFFLINE=0 python -m scripts.deploy_artifacts fetch   # served weights (sha256-checked) + pinned zero-shot model
FINE_TUNED_MANIFEST=artifacts/ft_distilbert_lr5e-5_bs32_ep3_s42__int8/manifest.json \
ZERO_SHOT_MANIFEST=artifacts/zero_shot_mobilebert_mnli/manifest.json \
HF_HUB_OFFLINE=1 uvicorn api.main:app --env-file .env --port 8000
```

- **The API does not load `.env` by itself:** `--env-file .env` passes the secrets, and the two
  manifest variables select the same served pair as Render (`render.yaml`).
- **Database:** apply `db/migrations/002_finetunefleet.sql` in the Supabase SQL editor. Load
  the corpus with `python -m db.load` (a dry run; add `--apply` to write). Publish recorded
  results with `python -m scripts.publish_results` (also a dry run by default).
- **Training (reproduction):** `python -m training.train` with the configurations in
  `training/configs.py`. The commands and the evaluation order are in
  [docs/DISTILBERT_PLAN.md](docs/DISTILBERT_PLAN.md).
- **Deployment:** the Render and Streamlit settings are in
  [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).
- **Not applied:** `db/migrations/003_brief_views.sql` is a draft and has not been applied.

## Tests and CI

- **CI:** `.github/workflows/ci.yml` runs the offline suite on every push and pull request
  ([green run](https://github.com/emmabellerogo/finetunefleet/actions/runs/48001250708)).
- **What CI skips:** tests that need weights, the raw corpus or credentials skip, and the
  log lists each skip with its reason.
- **Those were run locally instead,** with results in [docs/VERIFICATION.md](docs/VERIFICATION.md).

| Brief test | File | Evidence |
|---|---|---|
| Schema validation for `/predict` | `tests/test_api_privacy_validation.py`, `tests/test_api_predict.py` | Runs in CI |
| Frozen reference input gives a stable output | `tests/test_regression_frozen_input.py` | Passed locally with the real served model (39 passed). In CI the reference checks run and the model comparison skips |
| Fine-tuned model beats zero-shot on held-out data | `tests/test_behavioral_fine_tuned_beats_zero_shot.py` | Runs in CI on the committed test results |
| `/predict` writes a row joined to `experiments` | `tests/test_supabase_predict_live.py` | 1 passed locally, against the live Supabase project, with cleanup. Skips in CI |
| Supabase outage path (503, no prediction) | `tests/test_api_predict.py`, `tests/test_api_batch.py`, `tests/test_db_store.py` | Runs in CI (simulated outage) |

Trainer logs are checked in under `logs/trainer/`.

## Limitations

- **Memory on Render Free is unresolved.** `/metrics` reported RSS 758.4 MB against an
  advertised 512 MB. The service may be restarted for memory, and that hasn't been ruled
  out. The fallback design (zero-shot in a second free service) is documented in
  [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) but not built.
- **Slow on 0.1 CPU.** The fine-tuned endpoint averaged 1,758.1 ms per message, and the first
  request after idle waits for a cold start.
- **The served variant has no test score.** Its fidelity to the tested model was checked on
  validation only.
- **The test split was used twice** (see the disclosure above).
- **Old and regional data.** The corpus is more than ten years old and mostly UK and Singapore
  English, so current scam styles and other dialects are under-represented.
- **Small evaluation sets.** 97 test spam messages give wide intervals.
- **The frontier comparison is price only.** No frontier LLM was called, so its accuracy and
  latency are unknown.
- **Schema shape:**
  - The tables carry the brief's information under normalised names (for example,
    `hyperparams` JSON instead of `lr`, `batch_size` and `epochs` columns), and the
    predictions log is one row per model call, sharing a `request_id`.
  - `003_brief_views.sql`, a draft migration that is not applied, would expose the brief's
    exact column names as views.
- **Provenance:**
  - The early training runs and the two evaluators ran before their code was committed.
  - The recorded git hashes identify the base commit
    ([docs/RUN_PROVENANCE.md](docs/RUN_PROVENANCE.md)).

## Product 6B: FleetDeck deployment reflection

Product 6B is Emma Rogoveanu's individual assignment. The dashboard is at
https://finetunefleet-eddusrjp6wwepjh79cpuus.streamlit.app/ (branch
[`emma-fleetdeck`](https://github.com/emmabellerogo/finetunefleet/tree/emma-fleetdeck)). It
calls the Render API above and reads Supabase project `wjlzufgdhojpxxlgafyx` with the anon key.
The dashboard loads no model weights and issues no SQL writes; the boundary and the verification
record are in [docs/FLEETDECK_README.md](docs/FLEETDECK_README.md), which keeps the full
FleetDeck documentation.

**The customer's question.** The fine-tuned model is good enough for reviewed triage and costs
nothing in hosting fees, but it was slower than the baseline in the batch I measured.
- **Good enough:** the Experiment Leaderboard shows test spam F1 **0.9368** [0.8980, 0.9706]
  for the original DistilBERT run against **0.5119** for zero-shot, a paired gain of
  **+0.4249** [0.3559, 0.4974]. Separately, the served compressed variant matched the
  original's labels on all 774 validation messages.
- **Cheaper:** Cost & Latency shows **$0/month** in hosting fees against about **$0.45/month**
  for a frontier LLM at 2,000 messages. The frontier model's quality and speed were not
  measured.
- **Not faster here:** the same tab's fixed 20-message batch measured **1,758.1 ms** per message
  for the fine-tuned model and **439.9 ms** for zero-shot.

**Presentation choice.** The leaderboard prints the 95% bootstrap interval beside every
score.
- **What it costs:** a bare column of point estimates would look cleaner and more decisive.
- **What it shows:** the two best DistilBERT configurations tied exactly on validation
  (difference 0.0000 [−0.0164, +0.0159]), so validation cannot separate them, while the
  gain over zero-shot is far larger than its interval.
- **Why it's the right choice:** a manager can repeat the claim without overstating it.

**Worldview.** I was tempted to leave off the 1,758.1 ms latency, because it
contradicts "faster" and sits beside a $0 cost that looks like a clean win. It stayed, together
with the unresolved 758.4 MB memory reading, because the team would otherwise expect speed
the measured batch did not show. "For which of you, desiring to build a tower, does not first sit
down and count the cost, whether he has enough to complete it?" (Luke 14:28, ESV). Counting the
cost honestly includes the numbers that weaken my case.

## Contributions and task list

> **Emma Rogoveanu was the sole contributor.** The task list follows the brief, and the
> "Evidence" column cites only the repository and the AI-use records. Every commit in the
> repository is by Emma. Claude Code wrote much of the code under Emma's direction, and
> ChatGPT assisted with planning, as recorded in [ai_documentation/](ai_documentation/).

### Tasks identified in the project
| # | Task | Evidence in the repository |
|---|---|---|
| 1 | Fork the template; choose variant (A); write the pitch | `126605b`, this README |
| 2 | Write and apply the SQL migration | `db/migrations/002_finetunefleet.sql` (`e6ee947`), applied by Emma |
| 3 | Prepare the dataset with Hugging Face `datasets`; load `documents`; document split, tokenization and cleaning | `e6ee947`, `5387988`; `data/README.md`; [dataset card](DATASET_CARD.md) |
| 4 | Zero-shot baseline as an experiments row | `3b1d134`; `docs/ZERO_SHOT_PROVENANCE.md` |
| 5 | Fine-tune ≥3 configurations with the Trainer; keep the best checkpoint | `3b1d134` (BERT-Mini), `5387988`, `87a25e6` (DistilBERT) |
| 6 | Evaluate: accuracy, F1, Δ vs zero-shot, 95% bootstrap CI; persist | `5265838`, `a2aa9e8` |
| 7 | FastAPI: `/predict` (logs), `/predict_zero_shot`, `/experiments`, `/healthz`, `/version`, `/metrics` | `3b1d134` |
| 8 | Fit the served pair on the free plan (int8 weights, validation gate) | `8334525`, `6eb9319` |
| 9 | Deploy on Render; fix the zero-shot load error | `f9fa8d9`, `93facb0`, `docs/DEPLOYMENT.md` |
| 10 | Required pytest tests and CI | `8ac75d1`, `docs/VERIFICATION.md` |
| 11 | Model card, dataset card, README | [MODEL_CARD.md](MODEL_CARD.md), [DATASET_CARD.md](DATASET_CARD.md) |
| 12 | Video (3–5 min) | [Emma Rogoveanu — Product 6 walkthrough](https://www.loom.com/share/41741d1c72304ea5bf8109dd4c501ea2) |
| 13 | Engineering report (800–1,000 words) | [docs/reports/ENGINEERING_REPORT_EMMA.md](docs/reports/ENGINEERING_REPORT_EMMA.md) |
| 14 | Individual FleetDeck dashboard (6B) | `ui/`, `docs/FLEETDECK_README.md`, branch `emma-fleetdeck` |
| 15 | AI-use documentation | [ai_documentation/](ai_documentation/) |

### Emma Rogoveanu
- Chose the task variant, the customer scenario and spam F1 as the headline metric.
- Set the project rules: validation-only selection, hash-only logging, no fabricated results.
- Created the Supabase project, applied migration 002 and handled every secret.
- Ran the training, evaluation, compression check, publishing, tests, uploads and
  deployments herself from the workflow change onward. Claude Code ran the earliest data load
  and tests at her request (see `ai_documentation/ai_assistance_log.md`).
- Authored every commit in the repository.
- Built and deployed FleetDeck (Product 6B) individually.


## AI assistance

Claude Code (Anthropic) assisted with code, tests and documentation under Emma's direction.
ChatGPT assisted with project planning, explanations, and drafting prompts.
The records are in [ai_documentation/](ai_documentation/).

## Further documentation

- [MODEL_CARD.md](MODEL_CARD.md)
- Pre-training objectives comparison (MLM, CLM, span corruption, contrastive; LaTeX and a task-suitability matrix): the FleetDeck Concepts tab, from [ui/content/concepts.py](ui/content/concepts.py). It is linked for both Product 6 and Product 6B.
- [DATASET_CARD.md](DATASET_CARD.md)
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
- [docs/COMPRESSION.md](docs/COMPRESSION.md)
- [docs/VERIFICATION.md](docs/VERIFICATION.md)
- [docs/COMPLIANCE.md](docs/COMPLIANCE.md)
- [docs/CONTRACTS.md](docs/CONTRACTS.md)
- [docs/RUN_PROVENANCE.md](docs/RUN_PROVENANCE.md)
- [docs/ZERO_SHOT_PROVENANCE.md](docs/ZERO_SHOT_PROVENANCE.md)
