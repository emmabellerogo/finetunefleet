# FineTuneFleet / FleetDeck: requirements compliance map

> **Status: audit of the repository and the reported evidence, 2026-12-07.**
>
> **Evidence labels:**
> - **Local:** run on Emma's Mac.
> - **CI:** passed in the green GitHub Actions run
>   https://github.com/emmabellerogo/finetunefleet/actions/runs/48001250708
> - **Cloud:** observed on the live Render, Supabase or Streamlit service, as reported by Emma.
>
> **Status values:**
> - **Met:** the evidence is recorded.
> - **Equivalent:** the same information in a different shape.
> - **Partial:** some of the evidence exists.
> - **Missing:** nothing exists yet.

## Sources
| Tag | Source |
|---|---|
| **B6** | Product 6 brief, verbatim: [`docs/briefs/product6.md`](briefs/product6.md) |
| **B6B** | Product 6B brief, verbatim: [`docs/briefs/product6b.md`](briefs/product6b.md) |
| **R6** | Rubric `AIT-204-R-T6-Product6_FineTuneFleet_FineTunedLLMService.docx` |
| **R6B** | Rubric `AIT-204-R-T6B-Product6B_FleetDeck_DeployingTheFineTuningExperimentDashboard.docx` |
| **CLC** | Course instructions: videos, commits, AI documentation |

Both briefs give the due date as Dec 5, 2026, 11:59 PM. Whether late work is accepted is for
Emma and the instructor.

---

## Rubric note: where the pre-training comparison is graded
- **R6B** (extracted text): criterion "Concepts and Model Card Tabs", covering the MLM, CLM, span-corruption and contrastive comparison.
- **R6** (extracted text): the first row is "Pre-Training Objectives Comparison (MLM / CLM / T5 / Contrastive)".
- **Discrepancy:** Emma has said the comparison belongs to Product 6B. The extracted Product 6 rubric also lists it. Nothing here adds or removes a criterion; Emma should check both rubrics on Halo.
- **Coverage either way:** the README links the Concepts tab for both submissions.

---

## 1. Brief requirements still not met

Emma was the sole contributor, so there are no other members' deliverables. Only these items remain open.

1. **Video (B6 Presentation; R6 Documentation).** The README links "Emma Rogoveanu — Product 6 walkthrough" (https://www.loom.com/share/41741d1c72304ea5bf8109dd4c501ea2).
   **Link added; not checked.** Its length (3–5 minutes), its content against the brief, and public accessibility are for Emma to check. Product 6B needs no separate video.
2. **Transcripts (CLC AI documentation).** No transcript has been exported. The exact commands
   and the review steps are in `ai_documentation/ai_conversations.md`. **Missing.**
3. **"What I learned" (CLC).** Emma writes it in `ai_documentation/ai_assistance_log.md`.
   **Missing.**
4. **Deployed error recovery (B6B "Fail honestly"; R6B Error Handling, Target).**
   - A real cold-start message, followed by recovery without a reload, was **not observed**.
   - The dashboard's code and simulated tests cover it, but nothing records it on the
     deployed app.
5. **Cloud checks (R6 Service Deployment).**
   - **Verified (reported by Emma):** `/healthz` (status `ok`, Supabase true, experiments 10
     and 5); `/version` (the two served runs, Supabase reference); `/experiments` (10
     validation rows with confidence intervals, 6 comparisons).
   - **Not recorded:** the final deployed Streamlit leaderboard.
6. **The `emma-fleetdeck` branch** must receive the final documents. It was last updated from
   `main` at `93facb0`. Until a pull request from `main` is merged, the individual branch
   holds the old text.
7. **Schema shape (B6 Build step 2): Equivalent, not literal.**
   - Migration 002 holds every brief field under normalised names (section 3).
   - The brief's exact column names would exist only as views in
     `db/migrations/003_brief_views.sql`, which is **not applied**, by decision.
   - Whether the equivalent shape is acceptable is Emma's call.

**Not brief requirements, but open:**
- **Render memory:** `/metrics` RSS 758.4 MB against the 512 MB advertised. Unresolved. Peak memory is **not measured**, and can't be on Render Free, whose memory graphs need paid compute.
- **`is_deployed`:** set to true on experiments 5 and 10 (Supabase update, reported by Emma).
- **Test split:** used twice, and disclosed everywhere.
- **Served model:** the int8 variant has validation-only evidence. It has no test score.

---

## 2. Product 6 Build Steps (B6)

| # | Brief requirement | Status | Evidence |
|---|---|---|---|
| 1 | Fork the Three-Cloud template | **Met** | Template commit `126605b` |
| 1 | Variant (A), fine-tuned from `distilbert-base-uncased` | **Met** | Three DistilBERT runs (`5387988`, `87a25e6`). The selected run is experiment 7; `/predict` serves its int8-weight variant, experiment 10 |
| 1 | Customer scenario in the README pitch | **Met** | `README.md`, "Pitch" |
| 2 | Migration for `documents`, `experiments`, `predictions` | **Equivalent** | `db/migrations/002_finetunefleet.sql` (section 3). `003_brief_views.sql` is not applied |
| 2 | Apply it to Supabase | **Met** (002) | Applied by Emma; project `wjlzufgdhojpxxlgafyx` |
| 3 | Prepare the dataset using Hugging Face `datasets` | **Met** | `shared/hf_dataset.py`; the DistilBERT manifests record `data_pipeline: hf_datasets`; `tests/test_hf_dataset.py` (CI) |
| 3 | Load it into `documents` via `db/load.py` | **Met in substance** | All 5,574 rows were loaded by `scripts/load_sms.py --apply`. `db/load.py` is the brief's entry point and calls the same idempotent upsert, but no run of it is recorded |
| 3 | Document the split, tokenization and cleaning | **Met** | `README.md` "Data", `DATASET_CARD.md`, `data/README.md` |
| 4 | Zero-shot baseline with an off-the-shelf pretrained classifier head | **Met** | `typeform/mobilebert-uncased-mnli`, its MNLI head used as-is; `docs/ZERO_SHOT_PROVENANCE.md` |
| 4 | Baseline recorded as an experiments row tagged `base_model='zero_shot'` | **Equivalent** | Experiment 5, `kind='zero_shot'` (`base_model` holds the real model id) |
| 5 | Hugging Face Trainer, at least three configurations varying LR, batch size and epochs, one row each | **Met** | `training/train.py`; the DistilBERT configurations cover all three factors (one confounded run, disclosed); 3 DistilBERT + 4 BERT-Mini rows |
| 5 | Keep the best checkpoint | **Met** | Per-epoch validation selection; `best_checkpoint_step` in the manifests |
| 6 | Accuracy + F1; Δ vs zero-shot; 95% bootstrap CI; persisted | **Met** | Original float32 run: test F1 0.9368 [0.8980, 0.9706]; Δ +0.4249 [0.3559, 0.4974] (paired bootstrap); stored in `evaluation_results` and `model_comparisons`. Second, pre-registered use of the test split, disclosed |
| 7 | `/predict` writes to `predictions`; `/predict_zero_shot`, `/experiments`, `/healthz`, `/version`, `/metrics` | **Met** | `api/main.py`. Local and CI tests; the live join test passed against the live project; deployed on Render |
| — | Service reachable and documented for a classmate's dashboard | **Met** | Render URL; `docs/DEPLOYMENT.md`; FleetDeck runs against it |

### Rubric items beyond the brief (R6)
| Rubric item | Status | Evidence / caveat |
|---|---|---|
| Seeded reproducibility | **Met** | Seed 42, fixed threads; Trainer logs in `logs/trainer/` |
| Best checkpoint deployed behind FastAPI | **Met, with a caveat** | It serves the validation winner as an int8-weight variant: 0 validation label disagreements, state fingerprint checked at load. The variant has no test score |
| Every prediction joined to the experiments row that served it | **Met** | FK `predictions.experiment_id`; `tests/test_supabase_predict_live.py` 1 passed against the live project |
| Architecture diagram explaining the separation | **Met** | `README.md`, "Architecture" |
| Cost-and-quality story with numbers, for the named customer | **Met** | README pitch, engineering report, Cost & Latency tab: $0 vs about $0.45/month; 1,758.1 vs 439.9 ms (one measured batch); test F1 0.9368 (original float32 run) vs 0.5119 |
| CI green on every push; Supabase-outage path; Trainer logs checked in | **Met** | Green run (above); outage tests in CI (simulated); `logs/trainer/` |
| Model card, dataset card, sweep table, privacy statement | **Met** | `MODEL_CARD.md`, `DATASET_CARD.md`, README sweep tables and "Data persisted / not persisted" |
| Contribution statement and video link | **Partial** | The README states Emma was the sole contributor, with a task list tied to commits. The video link is in the README (not checked) |
| Ethics: risk, built-in mitigation, persist vs not, stewardship | **Met** | Engineering report (reviewed by Emma); README privacy section. The dialect-related risk is stated as unmeasured |

---

## 3. Database: brief fields vs the 002 schema

| Brief field | Where it lives | Missing information? |
|---|---|---|
| `documents.label_or_summary` | `documents.label_name` (`ham`/`spam`) and `label` | No |
| `experiments.lr` / `batch_size` / `epochs` | `experiments.hyperparams` jsonb | No |
| `experiments.headline_metric` | `evaluation_results.f1_spam`, with CIs | No |
| `experiments.duration_seconds` | `experiments.train_duration_s` | Partly. NULL for zero-shot (no training); BERT-Mini ep8 covers only the resumed part |
| Checkpoint path | `artifacts/<run_name>/` plus `artifact_sha256`; the bundle URL is in `deploy/artifact_lock.json` | No |
| `base_model='zero_shot'` | `experiments.kind='zero_shot'` | No |
| `predictions.request_hash` | `predictions.input_hash` (HMAC-SHA256) | No |
| `fine_tuned_output` + `zero_shot_output` in one row | Two rows sharing `request_id` | Only when one endpoint is called alone. The dashboard and `/predict_batch` call both |
| `served_by_experiment_id` | `predictions.experiment_id` FK | No |

---

## 4. Required tests (B6) and CI

| Brief test | Status | Evidence |
|---|---|---|
| Schema validation for `/predict` | **Met (CI)** | `tests/test_api_privacy_validation.py`, `tests/test_api_predict.py` |
| Frozen reference input gives a stable output | **Met (local, real served model)** | 39 passed together with `tests/test_deploy_artifacts.py`. In CI the reference checks run and the model comparison skips |
| Fine-tuned strictly beats zero-shot on the held-out set | **Met (CI)** | `tests/test_behavioral_fine_tuned_beats_zero_shot.py`, on the committed test results |
| Supabase test: each `/predict` writes a row joined to `experiments` | **Met (local app, live project)** | `tests/test_supabase_predict_live.py`: 1 passed, cleanup completed. Skips in CI |
| CI green on every push | **Met** | Green run (above) |

Details: [docs/VERIFICATION.md](VERIFICATION.md).

---

## 5. Product 6B FleetDeck (B6B, R6B)

| Brief requirement | Status | Evidence |
|---|---|---|
| Fork or branch; README names the team repository and Render service | **Met** | Branch `emma-fleetdeck`; `docs/FLEETDECK_README.md` deployment links |
| Secrets from Streamlit secrets; no committed key; no service-role key | **Met** | `ui/ui_config.py`; `tests/test_ui_forbidden.py` (CI) |
| Tabs: Concepts, Try It, Experiment Leaderboard, Cost & Latency, Model Card | **Met** | `ui/app.py` tab names; deployed app. Concepts (R6B criterion; see the rubric note above): LaTeX for MLM, CLM, span corruption and InfoNCE, a task-suitability matrix, and a note on when zero-shot wins (`ui/content/concepts.py`) |
| CI beside every headline metric; cost assumptions on the same screen | **Met in code** | `ui/views/leaderboard.py`, `ui/views/cost.py`; observation on the deployed app not recorded |
| Fail honestly (cold start vs outage; no stale or fabricated output) | **Met in code (CI, simulated)** | `tests/test_ui_api_client.py`, `tests/test_ui_mock_and_stats.py`; real cold-start message and recovery: **pending**, not yet observed |
| Try It side by side on the deployed app, each call logged server-side | **Met (cloud)** | No MOCK banner; both models returned and logged as predictions 47 and 48 (reported by Emma) |
| Deployed on Streamlit Cloud against the deployed Render service; URL recorded | **Met** | https://finetunefleet-eddusrjp6wwepjh79cpuus.streamlit.app/; the fixed batch ran against Render |
| README boundary statement: no weights, no SQL writes | **Met** | `docs/FLEETDECK_README.md`, "Tier boundary" |
| Deployment reflection, 200–300 words, with Luke 14:28 | **Met** | In the root `README.md` ("Product 6B" section) and in `docs/FLEETDECK_README.md` (about 285 words, reviewed by Emma) |
| Deliverables: branch URL, Streamlit URL, Render URL, Supabase reference, reflection | **Met** | `docs/FLEETDECK_README.md`; the branch must receive the final text (open item 6) |

---

## 6. AI-use records (CLC)

| Requirement | Status | Evidence |
|---|---|---|
| `ai_conversations.md`: full transcripts | **Missing transcripts** | Index and exporter only; see `ai_documentation/ai_conversations.md` for the list of exports Emma must run |
| `prompts_used.md` | **Partial** | Covers the early prompts; later prompts are in the transcript once exported |
| `ai_assistance_log.md` | **Updated** | Covers the work through documentation; "What I learned" is for Emma to write |
| ChatGPT disclosure | **Met** | "ChatGPT assisted with project planning, explanations, and drafting prompts." |
