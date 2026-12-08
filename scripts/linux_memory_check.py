"""Linux memory check of the REAL API under Render-Free-like limits (run inside Docker).

Built and run by Emma (see docs/DEPLOYMENT.md); never run by agents:

    docker build --platform linux/amd64 -f deploy/linux-check/Dockerfile -t ftf-memcheck .
    docker run --rm --platform linux/amd64 --memory=512m --memory-swap=512m --cpus=0.1 \
        --env-file .env -v "$PWD/results/feasibility:/out" ftf-memcheck

What it does, inside the 512 MB / 0.1 CPU container:
  1. Starts the real API exactly as Render does: ``uvicorn api.main:app --workers 1`` with the
     selected fine-tuned manifest and the zero-shot manifest. FTF_FAKE_MODELS is forced off.
  2. Samples the container's cgroup memory every 0.25 s for the whole run.
  3. Waits for /healthz to report BOTH models loaded and linked to their experiment rows.
  4. Sends live requests: 10 x /predict and 10 x /predict_zero_shot (short and ~1000-character
     synthetic messages), then one /predict_batch of 20 synthetic messages to both models.
     Every request is real inference and is LOGGED to Supabase with source="test".
  5. Writes results/feasibility/linux_<UTC timestamp>.json and prints a PASS/FAIL summary.

PASS means: no OOM kill, the API process survived, every request answered 200 with
logged=true, and the cgroup peak stayed under 512 MiB. The peak includes this checker
process (~20-30 MB), so it slightly overstates the API alone.

Limits: Docker Desktop runs a Linux VM; with --platform linux/amd64 on Apple silicon the
x86 binaries are emulated, which adds CPU time and may add some memory. This is a Linux
cgroup measurement under the same limits, not a measurement on Render itself. Confirm on
Render with its memory graph after deploying.

Privacy: the messages are synthetic and are never printed. No secret is printed. The
predictions table stores only keyed hashes (never text).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

LIMIT_BYTES = 512 * 1024 * 1024
PORT = 8000
BASE = f"http://127.0.0.1:{PORT}"

SHORT = [
    "Hi, is the community room free on Thursday evening?",
    "Congratulations! You have been selected for a cash reward. Reply YES to claim now.",
    "Running ten minutes late, save me a seat please.",
    "URGENT: your parcel is held. Pay the delivery fee at the link to release it.",
    "Thanks for the flyers, they look great.",
]
LONG = [("Hello, I am writing on behalf of our neighbourhood association about the spring "
         "clean-up day. We would like to know whether volunteers can collect gloves and bags "
         "from your office in advance, and whether the hall is available afterwards for a "
         "short meeting. ") * 4,
        ("FINAL NOTICE: you have won an exclusive prize draw entry. To confirm your eligibility "
         "text WIN to the number below or call now. Limited time only, terms apply, standard "
         "rates may be charged, unsubscribe by replying STOP at any time. ") * 4]
LONG = [t[:1000] for t in LONG]
BATCH = (SHORT * 4)[:20]


# --------------------------------------------------------------------------- cgroup
def _read_int(path: str) -> Optional[int]:
    try:
        with open(path, encoding="ascii") as fh:
            v = fh.read().strip()
        return None if v == "max" else int(v)
    except (OSError, ValueError):
        return None


def cgroup_current() -> Optional[int]:
    return _read_int("/sys/fs/cgroup/memory.current") or \
        _read_int("/sys/fs/cgroup/memory/memory.usage_in_bytes")


def cgroup_peak() -> Optional[int]:
    return _read_int("/sys/fs/cgroup/memory.peak") or \
        _read_int("/sys/fs/cgroup/memory/memory.max_usage_in_bytes")


def cgroup_limit() -> Optional[int]:
    return _read_int("/sys/fs/cgroup/memory.max") or \
        _read_int("/sys/fs/cgroup/memory/memory.limit_in_bytes")


def oom_kills() -> Optional[int]:
    try:
        with open("/sys/fs/cgroup/memory.events", encoding="ascii") as fh:
            for line in fh:
                k, v = line.split()
                if k == "oom_kill":
                    return int(v)
    except (OSError, ValueError):
        return None
    return None


class Sampler(threading.Thread):
    def __init__(self, interval: float = 0.25):
        super().__init__(daemon=True)
        self.interval, self.max_seen, self.stop_flag = interval, 0, threading.Event()
        self.timeline: List[tuple] = []
        self.marks: Dict[str, int] = {}

    def run(self) -> None:
        t0 = time.monotonic()
        while not self.stop_flag.is_set():
            cur = cgroup_current()
            if cur is not None:
                self.max_seen = max(self.max_seen, cur)
                if not self.timeline or time.monotonic() - t0 - self.timeline[-1][0] >= 5:
                    self.timeline.append((round(time.monotonic() - t0, 1), cur))
            time.sleep(self.interval)

    def mark(self, name: str) -> None:
        self.marks[name] = cgroup_current() or 0


# --------------------------------------------------------------------------- http
def call(method: str, path: str, body: Optional[dict] = None, timeout: float = 120.0):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, payload = resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        status = exc.code
        try:
            payload = json.loads(exc.read() or b"{}")
        except ValueError:
            payload = {}
    except Exception as exc:  # connection refused, timeout, process died
        return None, {"transport_error": type(exc).__name__}, (time.perf_counter() - t0) * 1000
    return status, payload, (time.perf_counter() - t0) * 1000


def wait_healthy(proc: subprocess.Popen, deadline_s: float) -> dict:
    t0 = time.monotonic()
    last: dict = {}
    while time.monotonic() - t0 < deadline_s:
        if proc.poll() is not None:
            return {"api_exited": proc.returncode, "last_health": last}
        status, body, _ = call("GET", "/healthz", timeout=15)
        if status == 200:
            last = body
            ft, zs = body.get("fine_tuned", {}), body.get("zero_shot", {})
            if ft.get("loaded") and zs.get("loaded") and ft.get("experiment_id") and zs.get("experiment_id"):
                return {"ready_after_s": round(time.monotonic() - t0, 1), "health": body}
            if "load failed" in str(ft.get("error")) or "load failed" in str(zs.get("error")):
                return {"load_failed": True, "health": body}
        time.sleep(2)
    return {"timeout_s": deadline_s, "last_health": last}


def pct(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 1)


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default="/out")
    ap.add_argument("--load-timeout-s", type=float, default=1200.0)
    a = ap.parse_args(argv)

    missing = [k for k in ("SUPABASE_URL", "SUPABASE_SERVICE_KEY", "PREDICTION_HASH_KEY",
                           "FINE_TUNED_MANIFEST", "ZERO_SHOT_MANIFEST") if not os.environ.get(k)]
    if missing:
        print(f"ERROR: missing env vars: {', '.join(missing)} (values are never printed)", file=sys.stderr)
        return 2

    env = dict(os.environ, FTF_FAKE_MODELS="0", HF_HUB_OFFLINE="1")
    sampler = Sampler()
    sampler.start()
    sampler.mark("before_api")
    t_start = time.monotonic()
    # API logs go to a file (a pipe could fill up and block the server). They contain no
    # message text: the API logs only ids, hash prefixes, lengths and latencies.
    api_log_path = Path("/tmp/ftf_api_stderr.log")
    api_log = api_log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1",
         "--port", str(PORT), "--workers", "1", "--log-level", "warning"],
        env=env, stdout=subprocess.DEVNULL, stderr=api_log, text=True)

    result: Dict[str, object] = {
        "kind": "linux_memory_check", "created_at": datetime.now(timezone.utc).isoformat(),
        "platform": {"system": platform.system(), "machine": platform.machine(),
                     "python": platform.python_version(), "kernel": platform.release()},
        "cgroup_limit_bytes": cgroup_limit(), "cpu_quota_note": "docker --cpus=0.1 (set by the caller)",
        "fine_tuned_manifest": env["FINE_TUNED_MANIFEST"], "zero_shot_manifest": env["ZERO_SHOT_MANIFEST"],
        "fake_models": False, "requests_logged_with_source": "test",
    }
    ready = wait_healthy(proc, a.load_timeout_s)
    result["startup"] = ready
    sampler.mark("models_loaded")

    lat: Dict[str, List[float]] = {"predict": [], "predict_zero_shot": []}
    failures: List[dict] = []
    if "ready_after_s" in ready:
        texts = SHORT + LONG + SHORT[:3]
        for endpoint in ("predict", "predict_zero_shot"):
            for text in texts[:10]:
                status, body, rtt = call("POST", f"/{endpoint}",
                                         {"text": text, "request_id": str(uuid.uuid4()), "source": "test"})
                if status == 200 and body.get("logged") is True:
                    lat[endpoint].append(float(body["latency_ms"]))
                else:
                    failures.append({"endpoint": endpoint, "status": status,
                                     "error": body.get("error_code") or body.get("transport_error")})
        sampler.mark("after_single_predictions")
        status, body, rtt = call("POST", "/predict_batch",
                                 {"texts": BATCH, "models": "both", "source": "test"}, timeout=900)
        batch = {"status": status, "client_round_trip_ms": round(rtt, 1)}
        if status == 200:
            for key in ("fine_tuned", "zero_shot"):
                s = body.get(key) or {}
                batch[key] = {k: s.get(k) for k in ("n", "mean_latency_ms", "p95_latency_ms")}
            batch["all_logged"] = all(p.get("logged") is True for p in body.get("predictions", []))
        else:
            failures.append({"endpoint": "predict_batch", "status": status,
                             "error": body.get("error_code") or body.get("transport_error")})
        result["batch"] = batch
        sampler.mark("after_batch")
        _, metrics, _ = call("GET", "/metrics", timeout=60)
        result["api_process_rss_mb_reported"] = metrics.get("process_rss_mb")

    api_alive = proc.poll() is None
    if api_alive:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    api_log.close()
    stderr_tail = api_log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
    sampler.stop_flag.set()
    sampler.join(timeout=2)

    peak = cgroup_peak() or sampler.max_seen
    kills = oom_kills()
    result.update({
        "duration_s": round(time.monotonic() - t_start, 1),
        "api_alive_until_end": api_alive,
        "api_exit_code": None if api_alive else proc.returncode,
        "cgroup_peak_bytes": peak,
        "cgroup_peak_mib": round(peak / 2**20, 1) if peak else None,
        "sampled_max_mib": round(sampler.max_seen / 2**20, 1),
        "memory_at_marks_mib": {k: round(v / 2**20, 1) for k, v in sampler.marks.items()},
        "timeline_mib": [(t, round(v / 2**20, 1)) for t, v in sampler.timeline],
        "oom_kill_events": kills,
        "server_latency_ms": {ep: {"n": len(v), "p50": pct(v, 0.5), "p95": pct(v, 0.95),
                                   "mean": round(statistics.fmean(v), 1) if v else None}
                              for ep, v in lat.items()},
        "failures": failures,
        "api_stderr_tail_has_error": "Error" in stderr_tail or "Killed" in stderr_tail,
    })
    passed = bool("ready_after_s" in ready and api_alive and not failures and (kills or 0) == 0
                  and peak and peak < LIMIT_BYTES and result.get("batch", {}).get("status") == 200)
    result["passed"] = passed
    result["headroom_mib"] = round((LIMIT_BYTES - peak) / 2**20, 1) if peak else None

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"linux_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"{'PASS' if passed else 'FAIL'}  peak {result['cgroup_peak_mib']} MiB of 512 "
          f"(headroom {result['headroom_mib']} MiB), OOM kills {kills}, API alive {api_alive}")
    print(f"startup: {json.dumps({k: v for k, v in ready.items() if k != 'health'})}")
    for ep, s in result["server_latency_ms"].items():
        print(f"{ep}: n={s['n']} server p50={s['p50']} ms p95={s['p95']} ms")
    print(f"batch: {json.dumps(result.get('batch'))}")
    print(f"failures: {failures or 'none'}")
    print(f"wrote {out.name}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
