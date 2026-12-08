# Verification record

Results Emma ran and reported. Nothing on this page is cloud-verified unless the row says so.
A test that CI skips is not verified by CI.

## Required tests (Product 6, "Pytest Tests")
| Requirement | Test | Result | Where it ran |
|---|---|---|---|
| Frozen reference input gives a stable output | `tests/test_regression_frozen_input.py` | **Passed** (in a run of 39 passed together with `tests/test_deploy_artifacts.py`, 2026-12-07) | Local (macOS), with the real served model `ft_distilbert_lr5e-5_bs32_ep3_s42__int8` |
| `/predict` writes a predictions row joined to an experiments row | `tests/test_supabase_predict_live.py` | **1 passed**, cleanup completed without a reported error (2026-12-07) | Local app and model, against the **live Supabase project** (`FTF_ALLOW_LIVE_DB=1`) |
| Deployment artifact integrity | `tests/test_deploy_artifacts.py` | **Passed** (same run of 39) | Local |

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
- **Status: written, not yet run on GitHub.** The evidence will be the URL of a green run after a push.
- **What it doesn't verify:** in CI the real-model regression comparison, the live Supabase tests, the raw-corpus checks and the pinned zero-shot check **skip** (no weights, data or credentials). CI does not verify them; the local results above do.

## Cloud
Render and Streamlit evidence, including the unresolved memory reading, is in `docs/DEPLOYMENT.md` under "Cloud evidence".
