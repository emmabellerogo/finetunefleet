# Deploying FineTuneFleet: API on Render Free, FleetDeck on Streamlit Community Cloud

> **Status: deployed on Render Free and Streamlit Community Cloud (2026-12-07). Memory fit UNRESOLVED; see "Cloud evidence".**
> - **Served pair**, as chosen in `results/experiments/compression/selection_compression.json` (validation only):
>   - `/predict` serves `ft_distilbert_lr5e-5_bs32_ep3_s42__int8`. It is the int8-weight variant (scope `linear+embedding`) of the evaluated DistilBERT winner (experiment 7), built at startup from the unchanged bundle. It passed the gate with 0 label disagreements.
>   - `/predict_zero_shot` serves the ORIGINAL `zero_shot_mobilebert_mnli` (fp32, unchanged scoring). Both int8 candidates failed the gate, so it is not compressed.
> - The bundle is `ft_distilbert_lr5e-5_bs32_ep3_s42.tar.gz` (247,310,269 bytes, sha256 `0935fb1d…c54c1`), the evaluated weights byte for byte. The BERT-Mini release `model-v1` stays published and stays recorded under `history` in `deploy/artifact_lock.json`.
> - **Memory on Render is UNVERIFIED.** The estimate is about 470–540 MB, at or above the 512 MB limit (see "Memory").
> - Emma runs every command and handles every upload and deployment.

## Cloud evidence (reported by Emma, 2026-12-07)
| Item | Value |
|---|---|
| Render API | https://finetunefleet-api-rg8c.onrender.com (Free web service) |
| Streamlit dashboard | https://finetunefleet-eddusrjp6wwepjh79cpuus.streamlit.app/ |
| Models served | `/predict`: `ft_distilbert_lr5e-5_bs32_ep3_s42__int8`; `/predict_zero_shot`: `zero_shot_mobilebert_mnli` (original) |
| Fixed batch (20 synthetic messages per model) | mean server time per message: **1,758.1 ms** DistilBERT int8 vs **439.9 ms** zero-shot; dashboard round trip for the whole batch **44,133 ms** |
| Quality of the served variant | Original DistilBERT test spam F1 **0.9368**. The deployed int8 variant was checked on **validation only**: 0 label disagreements and spam F1 difference 0.0000 vs the original. It was not scored on test |
| Process memory | `/metrics` reported RSS **758.4 MB**, above the advertised 512 MB of the Free instance. Peak memory was **not measured**: Render Free hides memory graphs behind paid compute |
| Deployed `/version` and `/experiments` | `/version` names `…__int8` and the original zero-shot with Supabase reference `wjlzufgdhojpxxlgafyx`; `/experiments` returned 10 validation rows with confidence intervals and 6 comparisons |
| `is_deployed` | Set for experiments 5 and 10 (Supabase update, reported by Emma) |
| Deployed `/healthz` | status `ok`, Supabase reachable (true); `/predict` slot: experiment 10 (`…__int8`); `/predict_zero_shot` slot: experiment 5 (original zero-shot) |

**Memory is UNRESOLVED, not a proven fit.** RSS above the advertised limit without a recorded restart contradicts the 512 MB figure, and the cause hasn't been established. RSS counts shared library and memory-mapped file pages, which a container limit may account for differently; that is a possible explanation, not a verified one. Render Free hides its memory graphs behind paid compute, so a peak-memory measurement is not available there, and none is claimed. The only memory figure is the `/metrics` RSS reading above. If Render's Events ever show an out-of-memory restart, record it. Until then the deployment may still be killed for memory, and the zero-shot split remains the fallback.

**Latency.** The fine-tuned model was slower than zero-shot per message on 0.1 CPU. The int8 variant rebuilds its weights on every forward pass, which may contribute; that hasn't been measured separately. The round trip includes network time and any wake-up time.

## What gets served
| Endpoint | Run | Files |
|---|---|---|
| `/predict` | `ft_distilbert_lr5e-5_bs32_ep3_s42__int8` | Release asset, checked against the lock and the evaluated manifest. The int8 model is rebuilt at startup, and its state fingerprint must equal the validated `e4aefe21…` |
| `/predict_zero_shot` | `zero_shot_mobilebert_mnli` | Hugging Face `typeform/mobilebert-uncased-mnli` at the pinned commit `7bde1575…`, downloaded at build time |

No fake models and no precomputed or cached predictions. The API refuses `FTF_FAKE_MODELS` on Render.

## Memory
These are estimates from the macOS numbers (`results/feasibility/SUMMARY.md`). They don't prove the Linux limit.

| Component | ≈ MB |
|---|---|
| Python + torch + transformers | 211 (measured) |
| Original zero-shot model, loaded and used | 156 (measured) |
| DistilBERT int8 variant (66.9 MB int8 + 0.5 MB fp32 tensors), loaded and used | 70–100 |
| FastAPI, uvicorn, Supabase client | 30–70 (not measured) |
| **Total** | **≈470–540** |

- **Load order:** the API loads zero-shot first, then reads DistilBERT one tensor at a time, so no full fp32 DistilBERT is ever resident.
- **Peak memory can't be read on Render Free** (the graphs need paid compute). The `/metrics` RSS reading is the only figure. An out-of-memory event in Render's Events would be a definite failure.
- **If it fails,** see "Fallback: zero-shot in a second free service".

## Checklist (Emma runs each step)
1. **Focused offline tests:**
   `.venv/bin/python -m pytest -q tests/test_deploy_artifacts.py tests/test_compression.py tests/test_publish_compressed.py tests/test_api_read_endpoints.py`
2. **Commit** the compression results and this configuration fix (file list in the handoff), then push.
3. **Publish dry run:** `.venv/bin/python -m scripts.publish_results --distilbert --compressed`
4. **Publish:** `.venv/bin/python -m scripts.publish_results --distilbert --compressed --apply`
   - This adds the `ft_distilbert_lr5e-5_bs32_ep3_s42__int8` experiment row, with `is_selected=false` and `is_deployed=false`, plus its validation row and the paired variant-vs-original comparison.
   - `/predict` answers 503 until this row exists.
5. **GitHub Release:** repository page → Releases → Draft a new release.
   - Choose a tag → type `model-v2-distilbert` → Create new tag on publish. Target: `main`.
   - Title: `model-v2-distilbert`.
   - Attach `dist/ft_distilbert_lr5e-5_bs32_ep3_s42.tar.gz` and wait for the upload to finish.
   - Publish release. Leave `model-v1` as it is.
6. **Check the upload** (prints the sha256, which must equal `dist/ft_distilbert_lr5e-5_bs32_ep3_s42.tar.gz.sha256`):
   `curl -sL https://github.com/emmabellerogo/finetunefleet/releases/download/model-v2-distilbert/ft_distilbert_lr5e-5_bs32_ep3_s42.tar.gz | shasum -a 256`
7. **Render:** New → Web Service (manual; `render.yaml` is not applied). Settings are below.
8. **After the deploy is live:**
   - `GET /healthz`: both slots loaded. `/predict` names `ft_distilbert_lr5e-5_bs32_ep3_s42__int8` with its own `experiment_id`; `/predict_zero_shot` names `zero_shot_mobilebert_mnli`.
   - `GET /version` names both runs.
   - Point FleetDeck at the API, send one prediction to each endpoint, then one 20-message batch.
   - Record the `/metrics` RSS reading and any "out of memory" entry in Render's Events, with the date. Render Free offers no memory graph, so no peak is recorded.
   - Only after all of this, set `is_deployed` on the two served rows (`docs/CONTRACTS.md`, rule 11).

## Render: New → Web Service (manual settings)
| Field | Value |
|---|---|
| Source | GitHub → `emmabellerogo/finetunefleet` |
| Name | `finetunefleet-api` |
| Language | Python 3 |
| Branch | `main` |
| Region | any; the closest to you |
| Root Directory | (blank) |
| Build Command | `pip install -r api/requirements.txt && HF_HUB_OFFLINE=0 python -m scripts.deploy_artifacts fetch` |
| Start Command | `uvicorn api.main:app --host 0.0.0.0 --port $PORT --workers 1` |
| Instance Type | **Free** |
| Advanced → Health Check Path | `/healthz` |
| Advanced → Auto-Deploy | your choice. "On Commit" redeploys on every push to `main` |

**Environment variables (Advanced → Add Environment Variable):**

| Key | Value |
|---|---|
| `PYTHON_VERSION` | `3.11.9` |
| `FINE_TUNED_MANIFEST` | `artifacts/ft_distilbert_lr5e-5_bs32_ep3_s42__int8/manifest.json` |
| `ZERO_SHOT_MANIFEST` | `artifacts/zero_shot_mobilebert_mnli/manifest.json` |
| `HF_HOME` | `/opt/render/project/src/.hf-cache` |
| `HF_HUB_OFFLINE` | `1` |
| `OMP_NUM_THREADS` | `1` |
| `MKL_NUM_THREADS` | `1` |
| `TOKENIZERS_PARALLELISM` | `false` |
| `MALLOC_ARENA_MAX` | `2` |
| `MALLOC_MMAP_THRESHOLD_` | `131072` (note the trailing underscore) |
| `SUPABASE_TIMEOUT_S` | `10` |
| `ALLOWED_ORIGINS` | `*` |
| `SUPABASE_URL` | secret: your project URL |
| `SUPABASE_SERVICE_KEY` | secret: the service-role key (Render only, never Streamlit) |
| `PREDICTION_HASH_KEY` | secret: the same value as in your local `.env` |

- **Don't add** `ARTIFACT_TOKEN`, `FINE_TUNED_BUNDLE_URL` or `FTF_FAKE_MODELS`. The bundle URL is in the committed lock.
- **Why these values:** `HF_HUB_OFFLINE=0` is set inside the build command, so only the build downloads. At run time the variable is `1`.

## Streamlit Community Cloud (FleetDeck)
- Create app → Deploy a public app from GitHub → `emmabellerogo/finetunefleet`
- **Branch:** `main` (or your individual FleetDeck branch once it exists)
- **Main file path:** `ui/app.py`
- **Requirements:** `ui/requirements.txt`, found automatically next to the entry point. No torch.
- **Advanced settings → Python:** 3.11
- **Advanced settings → Secrets:** `API_URL` (the Render URL, no trailing slash), `SUPABASE_URL`, `SUPABASE_ANON_KEY`. Never the service-role key.

## Fallback: zero-shot in a second free service (not implemented yet)
Use this only if step 8 shows an out-of-memory event or a peak at the limit. The design keeps both endpoints live and both models unchanged:
- **Service 2, `finetunefleet-zs`** (Free): loads only the original zero-shot manifest.
  - It exposes one internal scoring route, returning spam probabilities for a batch of texts.
  - It requires a shared secret header, logs nothing, stores nothing and has no Supabase access.
- **Main API:** `/predict_zero_shot` calls service 2 over HTTPS with that secret, then applies the same threshold and logs the prediction against the same `zero_shot_mobilebert_mnli` experiment row, as now.
  - At startup, the main API checks that service 2 reports the same run name and manifest sha256.
  - Every response is live inference. There are no cached predictions.
- **Costs:**
  - two cold starts after idle spin-down;
  - message text crosses one more HTTPS hop (it is never stored);
  - a second free service shares the account's free monthly hours.

## Reference: local Docker memory check (optional; Docker not installed)
- `docker build --platform linux/amd64 -f deploy/linux-check/Dockerfile -t ftf-memcheck .`
- `docker run --rm --platform linux/amd64 --memory=512m --memory-swap=512m --cpus=0.1 --env-file .env -v "$PWD/results/feasibility:/out" ftf-memcheck`
- It serves the same pair as Render, needs step 4 done, and logs about 40 real predictions with `source="test"`.

## Known risks
1. **Memory:** see above.
2. **Latency:** at 0.1 CPU, startup loads torch and two models, which can take minutes. The first request after a spin-down is slow. Cloud latency is pending until measured.
3. **Degraded health:** `/healthz` returns 200 even when a model failed to load. Check its body after every deploy.
4. **Build downloads:** about 247 MB from GitHub and about 100 MB from Hugging Face, streamed to disk.
5. **Provenance:** training runs used uncommitted code (`docs/RUN_PROVENANCE.md`). The compression validation ran on committed code (`8334525`).
