# AI assistance log

**Type: summary.** Claude (Claude Code, VS Code extension) wrote this log on December 7, 2026. It draws on the session, the sub-agents' reports, the files in this repository, and commands that were actually run. It is not a transcript.

**Status:** the first part of this log was written mid-project. The section "Later work" at the end extends it through deployment, CI and documentation.

## Who did what

### Emma (student)
- **Chose the task:** SMS spam classification for the scenario of a small communications team with an inbound-SMS form. Chose spam F1 as the primary metric.
- **Set the rules:** the boundaries and contract corrections Claude worked to (see [prompts_used.md](prompts_used.md)).
- **Set up accounts:** created the Supabase project and the other accounts.
- **Handled credentials privately:** entered the Supabase URL, service-role key and anon key into the local, git-ignored `.env`. Claude never displayed them.
- **Applied the database migration:** ran `db/migrations/002_finetunefleet.sql` in Supabase. Claude did not apply any SQL.
- **Reviewed and committed:** reviewed the work and made the commits. Commit `e6ee947`, "Add SMS dataset loader, fixed group-aware split, contracts, and additive migration", is the first commit of this work.
- **Took over execution:** from the workflow change (prompt 6) onward, runs every command herself.

### ChatGPT

> ChatGPT assisted with project planning, explanations, and drafting prompts.

That is Emma's disclosure. No further ChatGPT record is included (see [ai_conversations.md](ai_conversations.md)).

### Claude: main session (integrator)
- **Inspection and planning:** inspected the repository and course materials, then proposed four workstreams with separate file ownership and an integrator who owns the shared files.
- **Contracts:**
  - **Wrote** `shared/contracts.py`, `shared/schemas.py`, `docs/CONTRACTS.md`, and the additive migration `db/migrations/002_finetunefleet.sql`. The migration enables RLS on all six tables, lets the anon key read only the four summary tables, and creates a predictions table that holds a keyed hash, never text.
  - **Edited** `.gitignore`, `.env.example`, `api/requirements.txt`, `requirements-train.txt` and `requirements-dev.txt`.
- **Secrets:** confirmed `.env` is git-ignored without displaying it. Generated `PREDICTION_HASH_KEY` locally without printing it.
- **Database (at Emma's explicit request):** ran the dataset loader's `--apply` mode twice against her Supabase project. Ran the read-only anon-key checks.
- **Verification:**
  - Checked each agent's results.
  - **Found and fixed a pyarrow/NumPy version clash** that broke local Streamlit tables, by pinning `pyarrow==17.0.0` in `requirements-dev.txt`.
  - **Found** that `training/train.py --all` would have deleted completed runs; workstream B fixed it.
- **Documentation:** wrote this folder, including `tools/export_claude_transcript.py`.

### Claude: sub-agents (each owned its own files)
- **A, data:**
  - Wrote `shared/sms_data.py`, `scripts/load_sms.py`, `data/README.md`, the hash-only split file `data/splits/uci-sms-v1-s42-0eca4351.csv`, `results/dataset/…json`, and `tests/test_data_*.py`.
  - The data is the UCI SMS Spam Collection (CC BY 4.0), deduplicated by normalized-text group, with a group-aware stratified 70/15/15 split using seed 42.
- **B, model:**
  - Wrote `shared/inference.py`, `shared/zero_shot.py`, the `training/` package, `scripts/feasibility_memory.py`, `docs/ZERO_SHOT_PROVENANCE.md`, `results/feasibility/*`, `tests/test_metrics_core.py` and `tests/test_inference_scorers.py`.
  - Chose the zero-shot model and checked its training history: two candidates were rejected because their training data includes this SMS spam dataset.
  - Ran the memory measurements and trained the first runs (see below).
- **C, API:**
  - Wrote `api/main.py`, `api/db.py`, `api/models.py`, `api/settings.py`, `tests/conftest.py`, `tests/test_api_*.py`, `tests/test_db_store.py`, `tests/test_behavioral_fine_tuned_beats_zero_shot.py` and `tests/test_supabase_roundtrip_live.py`.
  - Removed four template tests that no longer applied.
- **D, dashboard:** wrote the 6B Streamlit dashboard under `ui/` and `tests/test_ui_*.py`.

### Where AI guidance was followed and where Emma overrode it
- **Overrides by Emma:**
  - The contract corrections in prompt 2 replaced parts of Claude's first plan: safe summaries only for the anon key, 503 when logging fails, validation-only model selection, paired bootstrap, and separate source and group hashes.
  - She told Claude not to change the zero-shot baseline after a single example scored poorly. A validation-tuned threshold may only appear as a separate, labelled diagnostic.
  - She moved all command execution to herself (prompt 6).
- **Claude choices Emma accepted:**
  - the dataset checkpoint;
  - the migration, which she then applied.

### What I learned
*(Emma writes this section herself. Claude must not fill it in.)*

## Validation actually run

Unless noted otherwise, everything below ran locally on Emma's Mac (Apple M2, Python 3.11).

| Check | Result | What is real vs mocked |
|---|---|---|
| Dataset tests, `tests/test_data_*.py` | **17 passed** | Real: the downloaded UCI file and the real split. In a clean copy of commit `e6ee947`, without the git-ignored raw download: 8 passed, 9 skipped by design |
| API tests, workstream C's report | **57 passed, 3 skipped** | **Mocked:** models are fake scorers (`FTF_FAKE_MODELS`, test-only; the API refuses it on Render); the database is an in-memory fake store, plus a deliberately failing store to test the 503 path. **Skipped:** 1 live Supabase round trip (needs `FTF_ALLOW_LIVE_DB=1`); 2 behavioral tests that the fine-tuned model beats zero-shot, which need `results/experiments/experiments.json` (not produced yet) |
| Dashboard tests, `tests/test_ui_*.py` | **77 passed** | **Mocked:** mock data and stubbed HTTP. One test checks that `ui/` contains no service key, torch or SQL |
| Metrics and inference tests (B) | **18 + 5 passed** | Real: the metric and bootstrap code. Inference uses tiny, randomly initialised BERT models. One test loads the real cached zero-shot model offline |
| Whole suite, last run by Claude before prompt 6 | **174 passed, 3 skipped** | The same 3 skips as above |
| Loader `--apply`, run twice (live Supabase) | 1 dataset version, 5574 documents; ids unchanged on the rerun; database split counts equal local counts | **Real database.** Run by Claude at Emma's request |
| Anon-key access checks (live Supabase REST) | `dataset_versions` readable (1 row); `experiments`, `evaluation_results` and `model_comparisons` readable (0 rows); `documents` and `predictions` refused with **401, code 42501** | **Real database**, read-only |
| Commit `e6ee947` in a clean copy | Data tests pass. `tests/test_ui_*.py` fail to collect because the `ui/` code was not in that commit | Real |

## Work status when this log was first written (superseded; see "Later work")

| Item | Status |
|---|---|
| Dataset, split, migration, loader | Done and committed (Emma) |
| Zero-shot baseline `typeform/mobilebert-uncased-mnli` | Method fixed before the corpus was read; manifest frozen. Not yet scored on validation or test |
| Fine-tuned `ft_bertmini_baseline_s42` | Done. Best validation spam F1 **0.9574** (epoch 2 of 4) |
| Fine-tuned `ft_bertmini_lr3e-4_s42` | Done. Best validation spam F1 **0.9733** (epoch 3 of 4) |
| Fine-tuned `ft_bertmini_ep8_s42` | **Interrupted** at Emma's request after epoch 1. A checkpoint is kept; no result yet |
| Fine-tuned `ft_bertmini_clsweight_s42` | Not started |
| Validation leaderboard, model selection, single test evaluation | Not run. No model has been selected and the test split is untouched |
| Memory feasibility | **Provisional, macOS only.** bert-mini + mobilebert-mnli peaked at 431 MB, before the web server is loaded. The Linux 512 MB check has not been run |
| API and dashboard against real models and the real database | Not run. Nothing is deployed |

## Later work (after the workflow change in prompt 6)

**Type: summary.** It is written from the session, the commit history (`5265838` to `8ac75d1`)
and the results Emma reported. Commands in this period were run by Emma; Claude wrote code
and documentation and ran only read-only inspection.

### What Claude did
- **DistilBERT plan and configurations:**
  - Wrote `docs/DISTILBERT_PLAN.md` and the three pre-registered configurations in
    `training/configs.py` (learning rate, batch size and epochs).
  - Wrote the `datasets` pipeline (`shared/hf_dataset.py`), `db/load.py`, and the evaluators
    `training/evaluate_distilbert.py` and `training/final_eval_distilbert.py`.
- **Free-tier serving:**
  - Proposed a paid Render instance at first. Emma rejected it ("Hosting must remain entirely
    free").
  - Claude then wrote the int8-weight path (`shared/compression.py`), the pre-registered
    validation gate (`training/compress_eval.py`), the derived manifests and the publishing
    support (`scripts/publish_results.py --compressed`).
- **Deployment fixes:**
  - Diagnosed the Render zero-shot `ImportError` (transformers needs `accelerate` for
    `low_cpu_mem_usage`) and moved `accelerate==0.33.0` into `api/requirements.txt`.
  - Corrected the configuration references after the zero-shot int8 candidates failed the
    gate.
- **Tests and CI:**
  - Wrote the frozen-input regression test and its recorder, the live `/predict` join test,
    and the `served_manifest_paths` and `weights_dir` helpers.
  - Wrote `.github/workflows/ci.yml`.
- **Dashboard content:** wrote the sourced cost assumptions and the model card text.
- **Documentation:** drafted the README, `MODEL_CARD.md`, `DATASET_CARD.md`,
  `docs/DEPLOYMENT.md`, `docs/COMPRESSION.md`, `docs/VERIFICATION.md`, `docs/COMPLIANCE.md`,
  Emma's engineering report and the FleetDeck reflection. Claude drafted both without personal
  experiences; Emma then reviewed and edited them, and the personal statements in them are
  hers. Emma was the sole contributor to the project.

### What Emma did
- **Training and evaluation:** ran the DistilBERT training and validation, the final test
  evaluation and the compression gate.
- **Publishing:** published the results to Supabase.
- **Packaging:** built and uploaded the release bundle `model-v2-distilbert`.
- **Deployment:** deployed the Render service and the Streamlit app, and ran the cloud batch.
- **Tests:** ran the regression, deployment and live Supabase tests.
- **Commits:** committed and pushed all work.
- **Decisions:**
  - She supplied the frontier price assumptions (gpt-6.2-sol, $2/$10 per MTok, checked
    2026-12-07).
  - She decided not to apply `003_brief_views.sql`.

### Where Emma overrode or constrained Claude
- She kept hosting entirely free, replacing Claude's paid-instance suggestion.
- She required disclosure of the earlier BERT-Mini test use, and banned calling the
  DistilBERT test the first untouched evaluation.
- She required that the compressed variant never be credited with the original's test
  results.
- She required that skipped CI tests never be called verified, and that results never be
  fabricated.

### Validation reported by Emma (this period)
| Check | Result |
|---|---|
| DistilBERT validation and selection | 0.9681 / 0.9622 / 0.9681 spam F1. An exact tie was resolved by the pre-registered order |
| DistilBERT test (second, pre-registered use) | F1 0.9368 [0.8980, 0.9706]; Δ vs zero-shot +0.4249 [0.3559, 0.4974] |
| Compression gate (validation only) | DistilBERT: 0 disagreements, so it is served as int8. Zero-shot: 15 and 11 disagreements, so it is served unchanged |
| Regression and deployment tests (local, real served model) | 39 passed |
| Live Supabase `/predict` join test | 1 passed, cleanup completed |
| CI | Green: https://github.com/emmabellerogo/finetunefleet/actions/runs/48001250708 |
| Render fixed batch | 1,758.1 ms vs 439.9 ms per message; round trip 44,133 ms |
| Render memory | RSS 758.4 MB against 512 MB advertised: unresolved |
