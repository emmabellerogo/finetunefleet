"""Memory / latency feasibility probe for holding BOTH models in one API process.

Each scenario runs in a FRESH subprocess (so import costs and allocator state do not
leak between scenarios), on CPU, with torch pinned to one thread. It records process
RSS (psutil) at each stage, the process peak RSS (getrusage ru_maxrss), and per-model
single-example latency p50/p95 over ~30 alternating live inferences on newly written,
varied texts (short and ~1000 chars). Texts are synthetic, NOT from the SMS corpus.

    .venv/bin/python -m scripts.feasibility_memory            # all scenarios
    .venv/bin/python -m scripts.feasibility_memory --child pair_mini_mobilebert

Numbers from macOS are PROVISIONAL: macOS RSS accounting differs from Linux cgroup
memory accounting and 0.1 CPU is not simulated. See results/feasibility/LINUX_CHECK.md.

Fine-tuned candidates are loaded with an UNTRAINED 2-label head (same parameter count
and memory as the trained model). If a trained artifacts/<run>/manifest.json is passed
via --ft-manifest, it is used instead.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import resource
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "feasibility"

FT = {
    "bert-mini": ("google/bert_uncased_L-4_H-256_A-4", "387825ce42dbb39b87911cdf8e383ee3b25184f8"),
    "bert-small": ("google/bert_uncased_L-4_H-512_A-8", "606e4d55252882ac25ba1f1d1a182075830f5a90"),
}
ZS = {
    "mobilebert-mnli": ("typeform/mobilebert-uncased-mnli", "7bde1575aeaec3819a2ed901a35f114faf4a5318"),
    "distilbert-mnli": ("typeform/distilbert-base-uncased-mnli",
                        "cfa538a0fddbbd978fefe8966c1aeff7ad409c90"),
}
SCENARIOS = {
    "import_only": (None, None),
    "pair_mini_mobilebert": ("bert-mini", "mobilebert-mnli"),
    "pair_small_mobilebert": ("bert-small", "mobilebert-mnli"),
    "pair_mini_distilbert": ("bert-mini", "distilbert-mnli"),
    "only_mobilebert": (None, "mobilebert-mnli"),
}
N_INFER = 30
FT_MAX_LENGTH = 128
ZS_MAX_LENGTH = 256


def _mb(x: float) -> float:
    return round(x / (1024 * 1024), 1)


def _peak_rss_bytes() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024  # Linux reports KiB


def make_texts(n: int, seed: int = 7) -> list[str]:
    """Deterministic, invented, varied texts (short and ~1000 chars)."""
    rng = random.Random(seed)
    short = [
        "Are you free for a call at 3?", "Your parcel is waiting, confirm delivery fee here",
        "lol that was hilarious, see u tmrw", "Reminder: dentist appointment Tuesday 9am",
        "Claim your reward now, limited time only!!", "Can u send me the slides pls",
        "Thanks for your donation, receipt attached", "Ok see you at the station",
        "Final notice: unpaid toll, pay within 24h", "Happy anniversary to you both",
    ]
    words = ("meeting project offer free call tomorrow update team budget prize office "
             "weekend message account schedule review discount delivery urgent family "
             "dinner report verify ticket invoice holiday").split()
    out = []
    for i in range(n):
        if i % 3 == 2:
            body = " ".join(rng.choice(words) for _ in range(170))
            out.append((body + ". ")[:1000])
        else:
            out.append(rng.choice(short) + f" #{rng.randint(1, 999)}")
    return out


def _pct(xs: list[float], q: float) -> float:
    import numpy as np

    return round(float(np.percentile(np.asarray(xs), q)), 2) if xs else None


def child(scenario: str, ft_manifest: str | None) -> dict:
    import psutil

    proc = psutil.Process()
    rss = lambda: _mb(proc.memory_info().rss)  # noqa: E731
    stages = {"python_start": rss()}
    import torch
    import transformers  # noqa: F401
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(1)
    from shared.contracts import ModelManifest
    from shared.zero_shot import ZERO_SHOT_METHOD, ZeroShotNLIScorer

    stages["after_import"] = rss()
    ft_key, zs_key = SCENARIOS[scenario]
    ft_score = zs = None
    info: dict = {"ft": None, "zs": None}

    if ft_key:
        if ft_manifest:
            from shared.inference import load_scorer

            s = load_scorer(ft_manifest)
            ft_score = s.spam_probabilities
            info["ft"] = {"source": ft_manifest}
        else:
            name, rev = FT[ft_key]
            tok = AutoTokenizer.from_pretrained(name, revision=rev, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                name, revision=rev, num_labels=2, local_files_only=True,
                low_cpu_mem_usage=True).eval()

            def ft_score(texts, tok=tok, model=model):
                with torch.inference_mode():
                    enc = tok(texts, truncation=True, max_length=FT_MAX_LENGTH,
                              padding=True, return_tensors="pt")
                    return torch.softmax(model(**enc).logits, -1)[:, 1].tolist()
            n_params = sum(p.numel() for p in model.parameters())
            info["ft"] = {"model": name, "revision": rev, "params": n_params,
                          "head": "untrained 2-label", "max_length": FT_MAX_LENGTH}
        stages["after_load_finetuned"] = rss()

    if zs_key:
        name, rev = ZS[zs_key]
        m = ModelManifest(run_name=f"probe_{zs_key}", kind="zero_shot", base_model=name,
                          base_model_revision=rev, max_length=ZS_MAX_LENGTH,
                          prompt_template="This is {}.",
                          verbalizers={"spam": "an advertisement",
                                       "ham": "a conversation between friends"},
                          zero_shot_method=ZERO_SHOT_METHOD, torch_version=torch.__version__,
                          transformers_version=transformers.__version__,
                          created_at="2026-12-07T00:00:00Z")
        zs = ZeroShotNLIScorer(m, batch_size=1)
        info["zs"] = {"model": name, "revision": rev,
                      "params": sum(p.numel() for p in zs.model.parameters()),
                      "max_length": ZS_MAX_LENGTH}
        stages["after_load_zero_shot"] = rss()
    if ft_key and zs_key:
        stages["both_resident"] = rss()

    lat = {"ft": [], "zs": []}
    texts = make_texts(N_INFER)
    if ft_key or zs_key:
        # one warm-up call each (first-call allocations count toward the peak)
        if ft_score:
            ft_score(["warm up"])
        if zs:
            zs.spam_probabilities(["warm up"])
        for i, t in enumerate(texts):
            use_ft = ft_score is not None and (zs is None or i % 2 == 0)
            t0 = time.perf_counter()
            (ft_score if use_ft else zs.spam_probabilities)([t])
            lat["ft" if use_ft else "zs"].append((time.perf_counter() - t0) * 1000)
        stages["after_inferences"] = rss()

    return {
        "scenario": scenario,
        "models": info,
        "rss_mb": stages,
        "peak_rss_mb": _mb(_peak_rss_bytes()),
        "n_inferences": len(lat["ft"]) + len(lat["zs"]),
        "text_lengths_chars": sorted({len(t) for t in texts})[:1] + [max(len(t) for t in texts)],
        "latency_ms": {
            k: {"n": len(v), "p50": _pct(v, 50), "p95": _pct(v, 95)} for k, v in lat.items() if v
        },
        "torch_threads": torch.get_num_threads(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", choices=sorted(SCENARIOS))
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    ap.add_argument("--ft-manifest", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.child:
        print(json.dumps(child(args.child, args.ft_manifest)))
        return

    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    results = []
    for sc in args.scenarios:
        cmd = [sys.executable, "-m", "scripts.feasibility_memory", "--child", sc]
        if args.ft_manifest:
            cmd += ["--ft-manifest", args.ft_manifest]
        out = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        if out.returncode != 0:
            results.append({"scenario": sc, "error": out.stderr.strip().splitlines()[-1:]})
            continue
        results.append(json.loads(out.stdout.strip().splitlines()[-1]))
        print(sc, results[-1]["peak_rss_mb"], "MB peak", file=sys.stderr)

    import psutil
    import torch
    import transformers

    report = {
        "status": "PROVISIONAL",
        "caveat": ("macOS arm64 measurements. They do NOT prove Linux/Render 512 MB "
                   "compatibility: macOS RSS accounting (compressed/shared pages) differs from "
                   "Linux cgroup memory accounting, wheels differ (Linux CPU torch), and the "
                   "Render 0.1 CPU quota is not simulated (latency here is far lower than on "
                   "Render). Run results/feasibility/LINUX_CHECK.md before deploying."),
        "date": date.today().isoformat(),
        "platform": {"system": platform.system(), "machine": platform.machine(),
                     "release": platform.release(), "python": platform.python_version(),
                     "torch": torch.__version__, "transformers": transformers.__version__,
                     "psutil": psutil.__version__,
                     "cpu_count_logical": os.cpu_count()},
        "method": ("fresh subprocess per scenario; CPU; torch.set_num_threads(1); RSS via "
                   "psutil after each stage; peak = getrusage ru_maxrss; 1 warm-up call per "
                   f"model then {N_INFER} alternating single-text inferences on synthetic "
                   "texts (2/3 short, 1/3 ~1000 chars); fp32 weights; zero-shot = 2 NLI pairs "
                   "per text."),
        "budget_mb": 512,
        "scenarios": results,
    }
    out_path = Path(args.out) if args.out else OUT_DIR / f"mac_{date.today().isoformat()}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
