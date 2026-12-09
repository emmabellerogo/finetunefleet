# Verification record

Results Emma ran and reported. Nothing on this page is cloud-verified unless it says so.
A test that CI skips is not verified by CI.

## Required tests (Product 6, "Pytest Tests")
| Requirement | Test | Result | Where it ran |
|---|---|---|---|
| Frozen reference input gives a stable output | `tests/test_regression_frozen_input.py` | **Passed** (in a run of 39 passed together with `tests/test_deploy_artifacts.py`, 2026-12-07) | Local (macOS), with the real served model `ft_distilbert_lr5e-5_bs32_ep3_s42__int8` |
| `/predict` writes a predictions row joined to an experiments row | `tests/test_supabase_predict_live.py` | **1 passed**, cleanup completed without a reported error (2026-12-07) | Local app and model, against the **live Supabase project** (`FTF_ALLOW_LIVE_DB=1`) |
| Deployment artifact integrity | `tests/test_deploy_artifacts.py` | **Passed** (same run of 39) | Local |
| Schema validation for `/predict` | `tests/test_api_privacy_validation.py`, `tests/test_api_predict.py` | **Passed in CI** (green run below) | GitHub Actions |
| Fine-tuned strictly beats zero-shot on the held-out set | `tests/test_behavioral_fine_tuned_beats_zero_shot.py` | **Passed in CI**, on the committed test results | GitHub Actions |
| Supabase outage path: 503 and no prediction | `tests/test_api_predict.py`, `tests/test_api_batch.py`, `tests/test_db_store.py` | **Passed in CI** (simulated outage) | GitHub Actions |

### Regression reference
`tests/fixtures/regression_reference.json` was recorded by `scripts/make_regression_reference.py`, from a real run of the served `/predict` model, at 2026-12-08T06:13:25Z (UTC):
- **Model:** `ft_distilbert_lr5e-5_bs32_ep3_s42__int8`, an int8-weight variant built from the evaluated DistilBERT weights; its state fingerprint was checked.
- **Manifest:** sha256 `b47517ce…`.
- **Environment:** torch 2.4.1, transformers 4.44.2, 1 thread.
- **Inputs:** the 8 synthetic messages in `tests/fixtures/regression_inputs.json`, sha256 `9e366eff…`.
- **Recorded labels:** 3 spam, 5 ham.
- **Tolerance:** 1e-4 on probability; labels must match exactly.
- **Evaluation results:** were not changed.

### Live Supabase test
- **What it did:** one synthetic message (`source='test'`) went through the real app and the real served model.
- **What it checked:** the row read back through a PostgREST join to `experiments` (id, run name, kind `fine_tuned`).
- **Cleanup:** the row was deleted after the test.
- **Text stored:** none; the row holds only a keyed hash and the message length.

## CI (`.github/workflows/ci.yml`)
- **Status: green on GitHub Actions** (reported by Emma, 2026-12-07):
  https://github.com/emmabellerogo/finetunefleet/actions/runs/48001250708
- **What it verifies:** the offline suite on a fresh clone with Python 3.11. That covers
  schema validation, the behavioural fine-tuned-beats-zero-shot test on the committed test
  results, the simulated Supabase-outage paths, the dashboard boundary tests, and the
  regression reference's consistency with the committed inputs and served manifest.
- **What it doesn't verify:** in CI the real-model regression comparison, the live Supabase
  tests, the raw-corpus checks and the pinned zero-shot check **skip** (no weights, data or
  credentials), and the run log lists each skip. CI does not verify them; the local results
  above do.

## Cloud (reported by Emma, 2026-12-07; details in `docs/DEPLOYMENT.md`, "Cloud evidence")
| Item | Value |
|---|---|
| Render API | https://finetunefleet-api-rg8c.onrender.com |
| Streamlit (FleetDeck) | https://finetunefleet-eddusrjp6wwepjh79cpuus.streamlit.app/ (branch `emma-fleetdeck`) |
| Supabase project reference | `wjlzufgdhojpxxlgafyx` |
| Served models | `/predict`: `ft_distilbert_lr5e-5_bs32_ep3_s42__int8` (experiment 10); `/predict_zero_shot`: `zero_shot_mobilebert_mnli` (experiment 5), unchanged |
| Fixed batch, 20 messages per model | mean 1,758.1 ms vs 439.9 ms per message; round trip 44,133 ms |
| Deployed `/version` | **Verified** (reported by Emma): names the compressed DistilBERT `…__int8` and the original zero-shot, with Supabase reference `wjlzufgdhojpxxlgafyx` |
| Deployed `/experiments` | **Verified** (reported by Emma): 10 validation experiment rows with metric confidence intervals, and 6 comparisons |
| `is_deployed` | **Set** by Emma's Supabase update, which returned experiments 5 and 10 with `is_deployed=true` |
| Deployed `/healthz` | **Verified** (reported by Emma): status `ok`, Supabase true; `/predict` = experiment 10 (compressed DistilBERT), `/predict_zero_shot` = experiment 5 (original zero-shot) |
| Process memory | `/metrics` RSS 758.4 MB against the 512 MB advertised: **unresolved**. Peak memory **not measured**: Render Free hides memory graphs behind paid compute |
| Deployed dashboard mode | Live, no MOCK banner |
| Try It, side by side | Both models answered and both calls were logged: predictions 47 and 48 |

- **Quality claims:** the test results (F1 0.9368, Δ +0.4249 [0.3559, 0.4974]) belong to the
  original float32 run, experiment 7. The served int8 variant was checked on validation only,
  with 0 label disagreements.
- **Pending:** a cold-start message followed by recovery without a reload.
- **Not recorded:** the final deployed leaderboard's rows and intervals on the Streamlit app, and any out-of-memory events. There is no peak-memory measurement and none is available on Render Free.
