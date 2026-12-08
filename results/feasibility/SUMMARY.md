# Feasibility summary (PROVISIONAL, macOS arm64, 2026-12-07)

> **Linux / Render memory: UNRESOLVED.** On Render Free (2026-12-07), `/metrics` reported RSS 758.4 MB for the served pair (DistilBERT int8 + original zero-shot), above the advertised 512 MB. This is not a proven fit; see `docs/DEPLOYMENT.md`, "Cloud evidence".

> **Served pair changed (2026-12-08):** `/predict` now serves DistilBERT (`ft_distilbert_lr5e-5_bs32_ep3_s42`), not bert-mini. The DistilBERT + MobileBERT-MNLI pair was **not measured**. Estimated from the rows below at about 660–700 MB, above 512 MB; the free-tier plan serves int8-weight variants instead; see `docs/COMPRESSION.md` (also unmeasured).

**These are macOS numbers. They do not prove Linux / Render Free (512 MB, 0.1 CPU)
compatibility.** macOS RSS accounting differs from Linux cgroup accounting and the
0.1 CPU quota was not simulated. See `LINUX_CHECK.md` for the ready-to-run Linux check.

Raw data: `mac_2026-12-07.json` (script: `scripts/feasibility_memory.py`).
Method: fresh subprocess per scenario, CPU, `torch.set_num_threads(1)`, fp32,
1 warm-up + 30 alternating single-text inferences (synthetic texts, 2/3 short,
1/3 ~1000 chars). Fine-tuned candidates carry an untrained 2-label head.

| Scenario | after import | both resident | peak RSS | FT p50/p95 ms | ZS p50/p95 ms |
|---|---|---|---|---|---|
| import only (torch + transformers) | 211 | – | 211 | – | – |
| bert-mini (11M) + mobilebert-mnli (25M) | 212 | 341 | **431** | 2.1 / 4.7 | 14.6 / 41.3 |
| bert-small (29M) + mobilebert-mnli | 211 | 439 | **529** | 5.9 / 11.5 | 14.8 / 42.1 |
| bert-mini + distilbert-mnli (67M) | 211 | 326 | **538** | 2.1 / 4.7 | 17.7 / 68.4 |
| mobilebert-mnli only | 211 | – | 367 | – | 14.6 / 46.1 |

Notes
* "both resident" understates safetensors models: they are memory-mapped and only
  become resident when touched, so **peak RSS after inference is the number to use**.
  The google BERT miniatures ship only `pytorch_model.bin` (pickle load; heavier at load).
  Trained artifacts are saved as safetensors.
* Only **bert-mini + mobilebert-mnli** stays under 512 MB here (431 MB peak, ~81 MB
  margin), before FastAPI/uvicorn/supabase imports. That margin is thin and
  unverified on Linux. bert-small and distilbert-mnli pairs exceed 512 MB on this
  Mac, so they are not deployable candidates and are not swept.
* Latencies are on an Apple-silicon core; at 0.1 CPU expect roughly 10x or more.
