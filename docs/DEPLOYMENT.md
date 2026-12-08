# Deploying FineTuneFleet: API on Render, FleetDeck on Streamlit Community Cloud

> **Status: DistilBERT packaging prepared, not packaged, uploaded or deployed.**
> - Hosting stays on **Render Free**. Both endpoints serve **int8-weight variants** (`…__int8`) built at startup from the unchanged evaluated files. They are validated on the validation split only. See `docs/COMPRESSION.md`.
> - The bundle holds the evaluated DistilBERT winner, `ft_distilbert_lr5e-5_bs32_ep3_s42` (experiment 7), byte for byte.
> - The earlier BERT-Mini bundle (GitHub Release `model-v1`) stays published and stays recorded under `history` in `deploy/artifact_lock.json`. It is historical and not served.
> - **Memory on Render is UNVERIFIED.** fp32 is estimated over 512 MB; the int8 pair is estimated at about 390–460 MB (see `docs/COMPRESSION.md`).
> - Emma runs every command and handles every upload and deployment.

## What gets served
| Endpoint | Run | Model files come from |
|---|---|---|
| `/predict` | `ft_distilbert_lr5e-5_bs32_ep3_s42__int8`, the int8-weight variant of `deployment_intent.predict` in `results/experiments/distilbert/selection_distilbert.json` | Release asset `ft_distilbert_lr5e-5_bs32_ep3_s42.tar.gz` (tag `model-v2-distilbert`), checked at build time against `deploy/artifact_lock.json` and the committed manifest |
| `/predict_zero_shot` | `zero_shot_mobilebert_mnli__int8`, the int8-weight variant of the primary baseline (same prompt, verbalizers and threshold 0.5) | Hugging Face `typeform/mobilebert-uncased-mnli` at the pinned commit `7bde1575…` |

- `results/experiments/selection.json` (BERT-Mini) is historical evidence. The packager never reads it.
- No fake models and no precomputed predictions. The API refuses `FTF_FAKE_MODELS` when Render's `RENDER` variable is set.

## Memory
- **fp32 doesn't fit Free:** the fp32 pair is estimated at about 660–700 MB, over 512 MB. Two Free services don't help either, since DistilBERT fp32 alone is estimated at about 510–550 MB.
- **Plan:** int8 weights, float32 arithmetic, validated on validation only. The int8 pair is estimated at about 390–460 MB, with a load-time peak of about 360 MB. Method, gate and disclosure are in `docs/COMPRESSION.md`.
- **`render.yaml` stays on `plan: free`.**
- **Unverified:** memory stays unverified until Render's Metrics → Memory peak is recorded (step 8).

## Steps (Emma runs each one)
1. **Package (local):**
   `.venv/bin/python -m scripts.deploy_artifacts package --run ft_distilbert_lr5e-5_bs32_ep3_s42 --url https://github.com/emmabellerogo/finetunefleet/releases/download/model-v2-distilbert/ft_distilbert_lr5e-5_bs32_ep3_s42.tar.gz`
   - It refuses any run but the active selection's. It writes `dist/…tar.gz` and `.sha256` (git-ignored) and rewrites `deploy/artifact_lock.json`, moving the BERT-Mini entry, unchanged, into `history`.
2. **GitHub Release:** tag `model-v2-distilbert`, target `main`. Attach `dist/ft_distilbert_lr5e-5_bs32_ep3_s42.tar.gz` and publish. Leave `model-v1` alone.
3. **Check the upload:** download it and compare its SHA-256 with the `.sha256` file.
4. **Compression validation (validation split only):** `.venv/bin/python -m training.compress_eval`. Commit the code first: the script refuses uncommitted pre-registration.
5. **Publish the variants' rows:** `.venv/bin/python -m scripts.publish_results --distilbert --compressed`, then the same with `--apply`.
6. **Commit and push** the deployment files, the compression outputs and the derived manifests.
7. **Render:** see "Render settings".
8. **After deploying:**
   - `/healthz` shows both variants loaded and linked to their own experiment rows.
   - Send one 20-message batch from FleetDeck, then record the Metrics → Memory peak and any out-of-memory restart in Events, with the date and a screenshot, under `results/feasibility/`.
   - Only then set `is_deployed` on the served variants' rows (`docs/CONTRACTS.md`, rule 11).

## Render settings
- **Build command:** `pip install -r api/requirements.txt && HF_HUB_OFFLINE=0 python -m scripts.deploy_artifacts fetch`
- **Start command:** `uvicorn api.main:app --host 0.0.0.0 --port $PORT --workers 1`
- **Health check path:** `/healthz`
- **Secrets (enter in the dashboard):** `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`, `PREDICTION_HASH_KEY`
- **Leave empty:** `ARTIFACT_TOKEN`, `FINE_TUNED_BUNDLE_URL` (the release is public and its URL is in the lock)
- **Set by the blueprint:** `PYTHON_VERSION=3.11.9`, `FINE_TUNED_MANIFEST=artifacts/ft_distilbert_lr5e-5_bs32_ep3_s42__int8/manifest.json`, `ZERO_SHOT_MANIFEST=artifacts/zero_shot_mobilebert_mnli__int8/manifest.json`, `HF_HOME=/opt/render/project/src/.hf-cache`, `HF_HUB_OFFLINE=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `TOKENIZERS_PARALLELISM=false`, `MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=131072`, `SUPABASE_TIMEOUT_S=10`, `ALLOWED_ORIGINS=*`

## Streamlit Community Cloud settings (FleetDeck)
- Create app → Deploy a public app from GitHub → repository `emmabellerogo/finetunefleet`.
- **Branch:** `main`, or Emma's individual FleetDeck branch once it exists.
- **Main file path:** `ui/app.py`
- **Requirements:** `ui/requirements.txt`. Streamlit Cloud uses the requirements file in the entry point's folder; no torch is installed.
- **Advanced settings → Python version:** 3.11
- **Advanced settings → Secrets:** exactly `API_URL` (the Render URL), `SUPABASE_URL` and `SUPABASE_ANON_KEY`. Never the service-role key.

## Known risks
1. **Memory:** unverified. The int8 estimate leaves a thin margin; see `docs/COMPRESSION.md`, "Honest feasibility".
2. **CPU and latency:** a small instance is far slower than a Mac core. Startup loads torch and two models, and the first request after an idle spin-down (Free only) is slow. Cloud latency is pending until measured.
3. **Health check passes while degraded:** `/healthz` returns 200 even if a model failed to load. Check its body after every deploy.
4. **Build:** the build downloads about 255 MB from GitHub and about 100 MB from Hugging Face. Download and extraction stream to disk, so build memory stays small. Run time is offline.
5. **Provenance:** runs used uncommitted code (`docs/RUN_PROVENANCE.md`). The served artifact is identified by hash.

## Reference: local Docker memory check (deferred, not run)
- `docker build --platform linux/amd64 -f deploy/linux-check/Dockerfile -t ftf-memcheck .`
- `docker run --rm --platform linux/amd64 --memory=512m --memory-swap=512m --cpus=0.1 --env-file .env -v "$PWD/results/feasibility:/out" ftf-memcheck`
- It logs about 40 real predictions with `source="test"`, and measures the int8 variants under a 512 MB / 0.1 CPU cgroup. It needs steps 4–5 done first.
