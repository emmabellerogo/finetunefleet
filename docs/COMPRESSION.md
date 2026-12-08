# Serving on Render Free: int8-weight variants of the evaluated models

> **Status: validation fidelity run on committed code (`8334525`). The DistilBERT int8 variant is deployed on Render Free with the original zero-shot model. `/metrics` reported RSS 758.4 MB, so memory is UNRESOLVED (`docs/DEPLOYMENT.md`, "Cloud evidence").**
> Memory on Linux is **unverified**. macOS numbers don't prove the 512 MB limit.

## Results (validation, 774 examples; `results/experiments/compression/`)
| Model | Candidate | Label disagreements | Δ spam F1 [95% CI] | max \|Δp\| | int8 / fp32 tensor bytes | Gate |
|---|---|---|---|---|---|---|
| DistilBERT winner | linear+embedding | 0 | 0.0000 [0.0000, 0.0000] | 2.2e-2 | 66.9 MB / 0.5 MB | **pass → served** |
| DistilBERT winner | linear | 0 | 0.0000 [0.0000, 0.0000] | 1.4e-2 | 43.1 MB / 95.8 MB | pass |
| Zero-shot MobileBERT | linear+embedding | 15 | −0.0084 [−0.0289, +0.0091] | 4.7e-2 | 24.4 MB / 1.1 MB | fail |
| Zero-shot MobileBERT | linear | 11 | −0.0015 [−0.0172, +0.0113] | 4.5e-2 | 20.3 MB / 17.7 MB | fail |

- **DistilBERT:** under the pre-registered rule, the first passing candidate (`linear+embedding`) is served as `ft_distilbert_lr5e-5_bs32_ep3_s42__int8`. Its fingerprint is `e4aefe21…57c28`.
- **Zero-shot:** both candidates fail on label disagreements (more than 3), so the zero-shot endpoint serves the ORIGINAL fp32 model with unchanged scoring. No `zero_shot_mobilebert_mnli__int8` manifest exists.
- **Served-pair estimate:** about 470–540 MB, at or above 512 MB. The estimates in the next section assumed both models compressed; see `docs/DEPLOYMENT.md` for the served pair.

## Why
Render Free gives one process 512 MB and 0.1 CPU. Both endpoints load at startup. From the macOS measurements in `results/feasibility/SUMMARY.md`:

| Component | fp32 (evaluated) | int8 weights (this plan) | Basis |
|---|---|---|---|
| Python + torch + transformers | 211 | 211 | measured import |
| MobileBERT-MNLI (24.6M parameters), loaded and used | ≈156 | ≈80 | measured 156; weights 98 MB → ≈25 MB |
| DistilBERT winner (67M parameters), loaded and used | ≈265 | ≈70–100 | weights 268 MB → ≈68 MB (linear+embedding) or ≈138 MB (linear only) |
| FastAPI, uvicorn, Supabase client | 30–70 | 30–70 | not measured |
| **Steady state, estimated** | **≈660–700** | **≈390–460** | |
| Load-time peak, estimated | | ≈360 while the zero-shot model is briefly fp32 (loaded first) | |

- The fp32 pair cannot fit.
- The int8 pair *may* fit, with an estimated 50–120 MB margin. This is an estimate, not a measurement.
- The largest single cost, the 211 MB torch and transformers import, is not reduced by compression.

## What changes, and what doesn't
- **Unchanged:**
  - every evaluated file: weights, manifests, scores and results;
  - the published experiments and their test results;
  - the GitHub Release bundle;
  - the scoring code: tokenisation, batching, softmax, threshold 0.5, and the zero-shot prompt and verbalizers.
- **New, at load time only:** `shared/compression.py`.
  - Each weight row is stored as int8 with one float32 scale per row (symmetric, per output channel, max-abs / 127).
  - Arithmetic stays float32: the weight is rebuilt as `q × scale` and the original float32 operation runs on it. Activations are never quantized, so no platform-specific quantized kernel is involved, and the stored int8 values are identical on macOS and Linux.
  - The final `classifier` layer, biases and LayerNorms stay float32.
- **No fp32 detour for DistilBERT:** the skeleton is built on the `meta` device, and `model.safetensors` is read one tensor at a time, compressing each target weight as it is read. Peak is about the compressed model plus one tensor.
- **The zero-shot model** (about 98 MB fp32) is loaded normally, then converted module by module. The API now loads it first, so that transient happens before DistilBERT is resident. `MALLOC_MMAP_THRESHOLD_=131072` makes the freed fp32 memory return to the OS.
- **Records:** each served variant gets a derived manifest, `artifacts/<run>__int8/manifest.json`. It is a copy of the evaluated manifest with:
  - a new `run_name`;
  - `hyperparams.runtime_compression`: method, scope, parent run, parent manifest sha256, state fingerprint, and the pre-registration commit.

  At startup the API rebuilds the model from the parent's verified files and refuses to serve unless the state fingerprint equals the validated one.
- **Experiment rows:** each variant gets its own row (`publish_results --distilbert --compressed`), with `is_selected=false` and `is_deployed=false`, so predictions are logged against the model actually served. Experiment 7 stays the evaluated, selected run.

## Pre-registration (fixed in `training/compress_eval.py` before any compressed output exists)
- **Candidates, in order:** `linear+embedding`, then `linear`.
- **Gate:** on the 774 validation examples, comparing against the original fp32 model scored in the same run:
  - at most 3 label disagreements;
  - |Δ spam F1| ≤ 0.01;
  - the paired-bootstrap 95% CI of the Δ contains 0.
- **Rule:** for each model, serve the first candidate that passes. If none passes, that model is not compressed, and the free-tier plan is reported infeasible.
- **Guards:** the script refuses to run unless `training/compress_eval.py` and `shared/compression.py` are committed and unmodified. It also checks that the fresh fp32 scores reproduce the published validation confusion.
- **Test split:** not used. Scoring a compressed variant on test would be a third use of the split, and needs a separate, explicit decision.

## How final reporting must describe it
- **Selection and test results:** these belong to the evaluated fp32 runs. That means experiment 7 (test F1 0.9368, Δ +0.4249 [0.3559, 0.4974] vs zero-shot) and the fp32 zero-shot baseline.
- **Served models:** the deployed endpoints serve int8-weight variants (`…__int8`) of those runs. Their fidelity was checked on validation only: disagreements, Δ F1 with paired CI, and max |Δp|. They were not scored on test.
- **Test-split history:** the split was first scored on 2026-12-07 for BERT-Mini. The DistilBERT test result is a second, pre-registered use. No compressed model was scored on test.
- **Logging:** live predictions are logged against the variant's own experiment row.

## Commands (Emma runs each one)
1. **Focused offline tests:** `.venv/bin/python -m pytest -q tests/test_compression.py tests/test_publish_compressed.py tests/test_deploy_artifacts.py tests/test_api_read_endpoints.py -k "not committed"`
2. **Commit the pre-registration** (code and tests) before scoring. The commit list is in the handoff.
3. **Validation fidelity and choice** (local; validation split only): `.venv/bin/python -m training.compress_eval`
4. **Commit its outputs:** `results/experiments/compression/**` and `artifacts/*__int8/manifest.json`.
5. **Publish dry run:** `.venv/bin/python -m scripts.publish_results --distilbert --compressed`. Then run it with `--apply`, so the variants have experiment rows; the API needs them to link predictions.
6. **Memory under the Linux limit:** Render Free itself, after deploying. Read Metrics → Memory peak and check Events for any out-of-memory restart, while the dashboard sends one 20-message batch to both endpoints. The Docker check in `docs/DEPLOYMENT.md` (512 MB, 0.1 CPU) is the local alternative if Docker is installed.

## Honest feasibility
- If the Render peak is at or near 512 MB even with both variants, the remaining free options are:
  - load models on demand instead of keeping both resident, which makes each first request slow;
  - move the zero-shot endpoint to a second free service, if the DistilBERT variant alone fits.

  Neither is implemented.
- Latency on 0.1 CPU is pending until measured. Rebuilding weights on each forward pass adds CPU time.
