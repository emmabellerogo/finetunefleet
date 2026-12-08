# Linux memory check of the REAL FineTuneFleet API under Render-Free-like limits.
# Mirrors the Render build (render.yaml): same Python, same pinned API requirements, same
# artifact fetch/verify step, same start command. See docs/DEPLOYMENT.md.
#
# Build (from the repo root; needs deploy/artifact_lock.json from `deploy_artifacts package`
# and the local fine-tuned weights, which .dockerignore lets in for the served run only):
#   docker build --platform linux/amd64 -f deploy/linux-check/Dockerfile -t ftf-memcheck .
# Run (secrets come from .env at run time; they are never baked into the image):
#   docker run --rm --platform linux/amd64 --memory=512m --memory-swap=512m --cpus=0.1 \
#     --env-file .env -v "$PWD/results/feasibility:/out" ftf-memcheck
FROM python:3.11.9-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf-cache \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    MALLOC_ARENA_MAX=2 \
    MALLOC_MMAP_THRESHOLD_=131072 \
    SUPABASE_TIMEOUT_S=10 \
    FINE_TUNED_MANIFEST=artifacts/ft_distilbert_lr5e-5_bs32_ep3_s42__int8/manifest.json \
    ZERO_SHOT_MANIFEST=artifacts/zero_shot_mobilebert_mnli__int8/manifest.json

WORKDIR /app
COPY api/requirements.txt api/requirements.txt
RUN pip install -r api/requirements.txt

COPY . .
# Same step as the Render build. The fine-tuned files are already present (copied above) and
# are verified against the committed manifest; the zero-shot model is downloaded at its
# pinned commit. Any mismatch fails the build.
RUN HF_HUB_OFFLINE=0 python -m scripts.deploy_artifacts fetch

ENV HF_HUB_OFFLINE=1 FTF_FAKE_MODELS=0
CMD ["python", "-m", "scripts.linux_memory_check", "--out-dir", "/out"]
