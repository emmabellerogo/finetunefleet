# FineTuneFleet: shared contracts and file ownership

Customer: a small communications team with a public **inbound-SMS form**, which
needs incoming messages triaged as `spam` or `ham`. Primary metric:
**spam-class F1**. We also report precision, recall and accuracy on the spam
class, each with a 95% bootstrap CI.

Code contracts: [`shared/contracts.py`](../shared/contracts.py) (constants,
hashing, record shapes) and [`shared/schemas.py`](../shared/schemas.py) (HTTP).
Database: [`db/migrations/002_finetunefleet.sql`](../db/migrations/002_finetunefleet.sql)
(additive, **not applied** by tooling).

## Non-negotiable rules

1. **Selection.** Both checkpoint selection and configuration selection use
   **validation** spam F1 only. The test split is scored once, after the choice
   is frozen in `results/selection.json`, and only for the selected fine-tuned
   run and the zero-shot baseline.
2. **Validation and test stay separate.** Validation rows form the leaderboard.
   Test rows are the final held-out report. Never merge or relabel them.
3. **Differences between models** use a **paired** bootstrap (the same
   resampled indices for both models). A CI that contains 0 means "no
   detectable difference". It never means "equivalent".
4. **Three different hashes.** `source_sha256` hashes the exact source row.
   `group_sha256` hashes the normalized text and keys the duplicate group.
   `input_hash` is an HMAC of user input under `PREDICTION_HASH_KEY`.
5. **User-submitted text** is never written to the database, to log files,
   to exception messages, or into 422 error bodies.
6. **Every successful prediction is logged** to `predictions` with its serving
   `experiment_id`. If the log write fails, the API returns **503
   `logging_unavailable`** and no prediction.
7. **Both endpoints run live inference** on new input. Precomputed outputs never
   stand in for a model call.
8. **Anon access.** Anon may read `dataset_versions`, `experiments`,
   `evaluation_results` and `model_comparisons`. Anon gets nothing from
   `documents` or `predictions`. No privileged key in `ui/`.
9. **Memory measurements on a Mac are provisional.** Deployment feasibility
   stays unproven until it is measured on Linux under Render-like limits.
10. **Nothing is committed, pushed, deployed or migrated** by agents. Weights,
    raw data, `.venv` and caches stay git-ignored. Small Trainer logs, manifests
    and result JSON are kept for the user to review and commit.
11. **`is_selected` and `is_deployed` mean different things.** `is_selected`
    marks the validation winner and is published with the results.
    `is_deployed` is **never** set by publishing results; the publisher always
    writes `false`. It is set in a separate manual step, and only after checking
    that the live API serves that exact artifact:
    - `GET /version` and `GET /healthz` report its `run_name` and `experiment_id`;
    - the deployed manifest's file sha256s match the published artifact.

## File ownership (no one edits another stream's files)

| Owner | Paths |
|---|---|
| **Integrator** | `shared/contracts.py`, `shared/schemas.py`, `db/migrations/*`, `docs/CONTRACTS.md`, `.gitignore`, `requirements*.txt`, `api/requirements.txt`, `ui/requirements.txt`, `render.yaml`, `README.md`, `MODEL_CARD.md`, `DATASET_CARD.md`, `ai_documentation/**`, `scripts/publish_results.py`, `tests/test_publish_results.py`, `docs/FLEETDECK_README.md`, `docs/DEPLOYMENT.md`, `docs/RUN_PROVENANCE.md`, `scripts/deploy_artifacts.py`, `scripts/linux_memory_check.py`, `scripts/make_ui_secrets.py`, `deploy/**`, `.dockerignore`, `docs/COMPLIANCE.md`, `docs/DISTILBERT_PLAN.md`, `docs/briefs/**`, `db/load.py`, `db/migrations/003_brief_views.sql`, `shared/hf_dataset.py`, `scripts/make_regression_reference.py`, `tests/fixtures/**`, `tests/test_hf_dataset.py`, `tests/test_regression_frozen_input.py`, `tests/test_supabase_predict_live.py`, `tests/test_deploy_artifacts.py`, `.github/workflows/**` (not `.github/modernize/**`), `shared/compression.py`, `docs/COMPRESSION.md`, `tests/test_compression.py`, `tests/test_publish_compressed.py`; also `ui/**` and `tests/test_ui_*.py` since D stopped |
| **A: data** | `shared/sms_data.py`, `scripts/load_sms.py`, `data/README.md`, `data/splits/**`, `results/dataset/**`, `tests/test_data_*.py` |
| **B: training/eval** | `shared/inference.py`, `shared/zero_shot.py`, `training/**`, `scripts/feasibility_memory.py`, `artifacts/**` (manifests only committed), `logs/trainer/**`, `results/experiments/**`, `results/feasibility/**`, `docs/ZERO_SHOT_PROVENANCE.md`, `tests/test_metrics_*.py`, `tests/test_inference_*.py` |
| **C: API** | `api/**` (except `api/requirements.txt`), `tests/conftest.py`, `tests/test_api_*.py`, `tests/test_db_*.py`, `tests/test_behavioral_*.py`, `tests/test_supabase_*.py`; may delete the obsolete template tests `tests/test_training.py`, `tests/test_schema.py`, `tests/test_healthz.py`, `tests/test_supabase_roundtrip.py` |
| **D: UI** | `ui/**` (except `ui/requirements.txt`), `tests/test_ui_*.py` |

Template leftovers (`shared/data.py`, `api/training.py`, `db/seed.py`,
`001_init.sql`) stay where they are until the integrator decides what to do
with them.

## Interfaces between streams

- **A to B.** `shared.sms_data.load_records(dataset_version=None) -> list[DocumentRecord]`
  reads `data/raw/` (and works offline once the file is downloaded).
  `shared.sms_data.split_texts(records, split) -> (texts, labels)` returns the
  group representatives only. `shared.sms_data.dataset_version_info() -> DatasetVersion`.
  Split assignments are written to `data/splits/<version>.csv`, which holds no
  text: `source_line, source_sha256, group_sha256, label, split, is_group_representative, exclusion_reason`.
- **B to C.** `shared.inference.load_scorer(manifest_path) -> SpamScorer` with
  `.run_name`, `.model_id`, `.kind` and `.spam_probabilities(list[str]) -> list[float]`.
  The label is `spam` iff probability >= `manifest.decision_threshold`.
  Manifests go in `artifacts/<run_name>/manifest.json`, following `ModelManifest`.
- **B to publisher.** `results/experiments/experiments.json` (a list of
  `ExperimentRecord`), `evaluations.json` (`EvaluationRecord`),
  `comparisons.json` (`ComparisonRecord`) and `selection.json`.
- **C to D.** The HTTP shapes in `shared/schemas.py`. The UI reads the
  leaderboard directly from Supabase with the anon key (tables listed above),
  and falls back to labelled **MOCK** data when it isn't configured.

## Environment

- Python: `.venv/bin/python`, which is 3.11 with torch 2.4.1 and transformers 4.44.2.
- Don't install packages. Ask the integrator.
- Run only your own tests: `.venv/bin/python -m pytest tests/test_<yours>*.py`.
