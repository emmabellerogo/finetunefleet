# Linux / Render-like feasibility check (NOT yet run)

> **Status (2026-12-07): Linux memory feasibility is UNVERIFIED.**
> - Docker is not installed, so neither this check nor `deploy/linux-check/` was run.
> - The decision is to measure on Render itself after the first deploy (`docs/DEPLOYMENT.md`, step 7).
> - Until that measurement is recorded here, no document should say the API fits in 512 MB.
> - The current API memory check is `deploy/linux-check/Dockerfile` with `scripts/linux_memory_check.py`. The Dockerfile below is the earlier per-model check.

The macOS numbers in `mac_2026-12-07.json` are **provisional**. Deployment
feasibility stays unproven until this check (or an equivalent measurement on
Render itself) is run on Linux under a 512 MB / 0.1 CPU limit. Nothing here was
executed by workstream B; Docker and GitHub Actions were deliberately not run.

## 1. Dockerfile (save as `Dockerfile.feasibility` in the repo root)

```dockerfile
FROM python:3.11-slim
ENV PIP_NO_CACHE_DIR=1 HF_HOME=/hf TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1 \
 && pip install transformers==4.44.2 accelerate==0.33.0 numpy==1.26.4 psutil==6.0.0 pydantic==2.9.2
WORKDIR /app
COPY shared/ shared/
COPY scripts/ scripts/
# Pre-download the pinned revisions at build time (no network needed at run time).
RUN python - <<'PY'
from huggingface_hub import snapshot_download
for repo, rev in [
    ("google/bert_uncased_L-4_H-256_A-4", "387825ce42dbb39b87911cdf8e383ee3b25184f8"),
    ("google/bert_uncased_L-4_H-512_A-8", "606e4d55252882ac25ba1f1d1a182075830f5a90"),
    ("typeform/mobilebert-uncased-mnli", "7bde1575aeaec3819a2ed901a35f114faf4a5318"),
    ("typeform/distilbert-base-uncased-mnli", "cfa538a0fddbbd978fefe8966c1aeff7ad409c90"),
]:
    snapshot_download(repo, revision=rev,
                      allow_patterns=["*.json", "vocab.txt", "model.safetensors", "pytorch_model.bin"])
PY
ENV HF_HUB_OFFLINE=1
CMD ["python", "-m", "scripts.feasibility_memory", "--out", "/out/linux.json"]
```

## 2. Run under Render-Free-like limits

```bash
docker build -f Dockerfile.feasibility -t ftf-feasibility .
mkdir -p results/feasibility/linux
docker run --rm --memory=512m --memory-swap=512m --cpus=0.1 \
  -v "$PWD/results/feasibility/linux:/out" ftf-feasibility
# Container killed with exit code 137 => OOM => that scenario does NOT fit.
```

Each scenario runs in its own subprocess, so one OOM-killed scenario is recorded
as an `error` entry; check `docker inspect` / `dmesg` too if the whole run dies.

## 3. Check the trained artifact (after training)

Mount the trained run directory (weights are git-ignored, so copy them in):

```bash
docker run --rm --memory=512m --memory-swap=512m --cpus=0.1 \
  -v "$PWD/artifacts:/app/artifacts:ro" -v "$PWD/results/feasibility/linux:/out" \
  ftf-feasibility python -m scripts.feasibility_memory \
  --scenarios pair_mini_mobilebert --ft-manifest artifacts/<run_name>/manifest.json \
  --out /out/linux_trained.json
```

## 4. What still is NOT covered

* The real API also imports FastAPI, uvicorn, supabase and pydantic; add their
  RSS (measure `python -c "import api.main"` in the same container).
* `--cpus=0.1` approximates Render's quota; latency p95 under it is the number to
  compare with the API timeout.
* Pass criterion suggestion: peak cgroup memory (`cat /sys/fs/cgroup/memory.peak`
  inside the container, or `docker stats`) <= ~450 MB, leaving headroom for the
  web framework and request buffers.
