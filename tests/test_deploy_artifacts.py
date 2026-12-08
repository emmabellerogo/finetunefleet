"""Offline tests for scripts/deploy_artifacts.py: bundle integrity and safe extraction.

No network, no model weights, no torch. Every test builds a tiny synthetic run in tmp_path
and points the module at it; ``_download`` is replaced so nothing is fetched. The last
group ("committed_*") checks that the committed deploy/artifact_lock.json agrees with the
committed manifests and the ACTIVE selection, results/experiments/distilbert/
selection_distilbert.json, and that the BERT-Mini release stays recorded (file reads only).
Those pass only after ``package`` has been run for the DistilBERT winner.
"""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts import deploy_artifacts as da
from shared.contracts import ModelManifest

RUN = "ft_tiny_test_s0"
REV = "0" * 40
PAYLOAD = {
    "config.json": b'{"model_type": "bert"}',
    "model.safetensors": b"not-real-weights-" * 64,
    "vocab.txt": b"[PAD]\n[UNK]\nhello\n",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A synthetic fine-tuned run: weights + committed manifest, plus a matching lock and bundle."""
    arts = tmp_path / "artifacts"
    art = arts / RUN
    art.mkdir(parents=True)
    for name, data in PAYLOAD.items():
        (art / name).write_bytes(data)
    m = ModelManifest(
        run_name=RUN, kind="fine_tuned", base_model="test/tiny", base_model_revision=REV,
        max_length=16, torch_version="0", transformers_version="0",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        files=[{"path": n, "sha256": _sha(d), "bytes": len(d)} for n, d in sorted(PAYLOAD.items())],
    )
    manifest_bytes = m.model_dump_json(indent=2).encode()
    (art / "manifest.json").write_bytes(manifest_bytes)
    monkeypatch.setattr(da, "ARTIFACTS_DIR", arts)

    bundle = da.build_bundle(m)
    lock = {"fine_tuned": {
        "run_name": RUN,
        "manifest_sha256": _sha(manifest_bytes),
        "bundle_sha256": _sha(bundle),
        "bundle_bytes": len(bundle),
        "files": sorted(PAYLOAD) + ["manifest.json"],
        "url": "https://example.invalid/bundle.tar.gz",
    }}
    # Simulate a fresh build machine: only the committed manifest is present.
    for name in PAYLOAD:
        (art / name).unlink()
    monkeypatch.delenv("FINE_TUNED_BUNDLE_URL", raising=False)
    monkeypatch.delenv("ARTIFACT_TOKEN", raising=False)
    return {"art": art, "manifest": m, "manifest_bytes": manifest_bytes, "bundle": bundle, "lock": lock}


def _serve(monkeypatch, data: bytes):
    monkeypatch.setattr(da, "_download_to", lambda url, dest, max_bytes: Path(dest).write_bytes(data))


def _weights_absent(art: Path) -> bool:
    return not any((art / n).exists() for n in PAYLOAD)


def _tar_gz(entries) -> bytes:
    """entries: list of (TarInfo, bytes-or-None)."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz") as tar:
        for info, data in entries:
            tar.addfile(info, io.BytesIO(data) if data is not None else None)
    return raw.getvalue()


def _file(name: str, data: bytes = b"x"):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    return info, data


EXPECTED = ["config.json", "manifest.json"]


# --------------------------------------------------------------------------- happy path
def test_good_bundle_is_extracted_and_verified(run, monkeypatch, capsys):
    _serve(monkeypatch, run["bundle"])
    da.fetch_fine_tuned(run["lock"])
    for name, data in PAYLOAD.items():
        assert (run["art"] / name).read_bytes() == data
    # The committed manifest is never overwritten.
    assert (run["art"] / "manifest.json").read_bytes() == run["manifest_bytes"]
    assert da.ft_is_intact(run["manifest"])
    assert "verified" in capsys.readouterr().out


def test_bundle_is_deterministic(run, monkeypatch):
    for name, data in PAYLOAD.items():
        (run["art"] / name).write_bytes(data)
    assert da.build_bundle(run["manifest"]) == run["bundle"]


def test_existing_verified_files_skip_download(run, monkeypatch):
    for name, data in PAYLOAD.items():
        (run["art"] / name).write_bytes(data)

    def boom(url, dest, max_bytes):
        raise AssertionError("must not download when local files verify")

    monkeypatch.setattr(da, "_download_to", boom)
    da.fetch_fine_tuned(run["lock"])


# --------------------------------------------------------------------------- checksum / size
def test_rejects_bad_bundle_checksum(run, monkeypatch):
    run["lock"]["fine_tuned"]["bundle_sha256"] = "f" * 64
    _serve(monkeypatch, run["bundle"])
    with pytest.raises(da.ArtifactError, match="sha256/size"):
        da.fetch_fine_tuned(run["lock"])
    assert _weights_absent(run["art"])


def test_rejects_tampered_bundle_bytes(run, monkeypatch):
    tampered = bytearray(run["bundle"])
    tampered[len(tampered) // 2] ^= 0xFF
    _serve(monkeypatch, bytes(tampered))
    with pytest.raises(da.ArtifactError, match="sha256/size"):
        da.fetch_fine_tuned(run["lock"])
    assert _weights_absent(run["art"])


def test_rejects_wrong_size(run, monkeypatch):
    _serve(monkeypatch, run["bundle"] + b"\0")
    with pytest.raises(da.ArtifactError, match="sha256/size"):
        da.fetch_fine_tuned(run["lock"])


def test_rejects_file_that_differs_from_manifest_even_if_bundle_hash_matches(run, monkeypatch):
    # A bundle whose own hash is in the lock but whose weights differ from the manifest
    # (e.g. the lock was regenerated from the wrong files) is still refused, before writing.
    entries = []
    for name in sorted(PAYLOAD) + ["manifest.json"]:
        data = run["manifest_bytes"] if name == "manifest.json" else PAYLOAD[name]
        if name == "model.safetensors":
            data = b"different-weights"
        entries.append(_file(name, data))
    bad = _tar_gz(entries)
    run["lock"]["fine_tuned"].update(bundle_sha256=_sha(bad), bundle_bytes=len(bad))
    _serve(monkeypatch, bad)
    with pytest.raises(da.ArtifactError, match="model.safetensors"):
        da.fetch_fine_tuned(run["lock"])
    assert _weights_absent(run["art"])
    # The temporary staging directory is removed on failure.
    assert sorted(p.name for p in run["art"].iterdir()) == ["manifest.json"]


def test_rejects_bundled_manifest_that_differs_from_committed(run, monkeypatch):
    entries = [_file(n, PAYLOAD[n]) for n in sorted(PAYLOAD)]
    entries.append(_file("manifest.json", run["manifest_bytes"] + b"\n"))
    bad = _tar_gz(entries)
    run["lock"]["fine_tuned"].update(bundle_sha256=_sha(bad), bundle_bytes=len(bad))
    _serve(monkeypatch, bad)
    with pytest.raises(da.ArtifactError, match="manifest.json differs"):
        da.fetch_fine_tuned(run["lock"])


def test_rejects_committed_manifest_that_differs_from_lock(run, monkeypatch):
    run["lock"]["fine_tuned"]["manifest_sha256"] = "0" * 64
    _serve(monkeypatch, run["bundle"])
    with pytest.raises(da.ArtifactError, match="committed manifest differs"):
        da.fetch_fine_tuned(run["lock"])


def test_rejects_lock_file_list_that_differs_from_manifest(run, monkeypatch):
    run["lock"]["fine_tuned"]["files"] = sorted(PAYLOAD) + ["manifest.json", "../evil.py"]
    _serve(monkeypatch, run["bundle"])
    with pytest.raises(da.ArtifactError, match="file list"):
        da.fetch_fine_tuned(run["lock"])


def test_missing_url_is_an_error(run, monkeypatch):
    run["lock"]["fine_tuned"]["url"] = None
    with pytest.raises(da.ArtifactError, match="no bundle URL"):
        da.fetch_fine_tuned(run["lock"])


# --------------------------------------------------------------------------- unsafe archives
def _extract(tmp_path, bundle: bytes):
    path = tmp_path / "bundle.tar.gz"
    path.write_bytes(bundle)
    staging = tmp_path / "staging"
    staging.mkdir()
    return staging, (lambda: da.safe_extract(path, EXPECTED, staging))


@pytest.mark.parametrize("name", ["../config.json", "/etc/config.json", "sub/config.json",
                                  "./config.json", "evil.py"])
def test_safe_extract_rejects_unexpected_or_unsafe_paths(tmp_path, name):
    staging, go = _extract(tmp_path, _tar_gz([_file(name), _file("manifest.json")]))
    with pytest.raises(da.ArtifactError, match="unexpected entry"):
        go()
    assert list(staging.iterdir()) == []
    assert not (tmp_path / "config.json").exists() and not (tmp_path / "evil.py").exists()


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE])
def test_safe_extract_rejects_links_even_with_expected_name(tmp_path, kind):
    link = tarfile.TarInfo("config.json")
    link.type, link.linkname = kind, "/etc/passwd"
    staging, go = _extract(tmp_path, _tar_gz([(link, None), _file("manifest.json")]))
    with pytest.raises(da.ArtifactError, match="unexpected entry"):
        go()
    assert list(staging.iterdir()) == []


def test_safe_extract_rejects_directory_entry(tmp_path):
    d = tarfile.TarInfo("config.json")
    d.type = tarfile.DIRTYPE
    _, go = _extract(tmp_path, _tar_gz([(d, None), _file("manifest.json")]))
    with pytest.raises(da.ArtifactError, match="unexpected entry"):
        go()


def test_safe_extract_rejects_duplicate_entry(tmp_path):
    _, go = _extract(tmp_path, _tar_gz([_file("config.json", b"a"), _file("config.json", b"b"),
                                        _file("manifest.json")]))
    with pytest.raises(da.ArtifactError, match="unexpected entry"):
        go()


def test_safe_extract_rejects_missing_file(tmp_path):
    _, go = _extract(tmp_path, _tar_gz([_file("manifest.json")]))
    with pytest.raises(da.ArtifactError, match="missing: config.json"):
        go()


def test_safe_extract_writes_only_into_staging_and_returns_hashes(tmp_path):
    staging, go = _extract(tmp_path, _tar_gz([_file("config.json", b"c"), _file("manifest.json", b"m")]))
    assert go() == {"config.json": (_sha(b"c"), 1), "manifest.json": (_sha(b"m"), 1)}
    assert sorted(p.name for p in staging.iterdir()) == ["config.json", "manifest.json"]


# --------------------------------------------------------------------------- download
def test_download_refuses_plain_http(tmp_path):
    with pytest.raises(da.ArtifactError, match="https"):
        da._download_to("http://example.invalid/bundle.tar.gz", tmp_path / "b", 10)


class _Resp:
    """Stateful stream: successive read(n) calls return successive chunks, then b''."""

    def __init__(self, data):
        self.buf = io.BytesIO(data)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n):
        return self.buf.read(n)


def test_download_streams_to_file_and_token_is_not_forwarded_across_redirects(tmp_path, monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout):
        seen["req"] = req
        return _Resp(b"abc")

    monkeypatch.setattr(da.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("ARTIFACT_TOKEN", "test-token-not-a-secret")
    da._download_to("https://example.invalid/b.tar.gz", tmp_path / "b", 10)
    assert (tmp_path / "b").read_bytes() == b"abc"
    req = seen["req"]
    assert req.unredirected_hdrs.get("Authorization") == "Bearer test-token-not-a-secret"
    assert "Authorization" not in req.headers  # urllib copies only these to a redirect


def test_download_streams_in_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(da, "CHUNK", 4)
    monkeypatch.setattr(da.urllib.request, "urlopen", lambda req, timeout: _Resp(b"0123456789"))
    da._download_to("https://example.invalid/b.tar.gz", tmp_path / "b", 10)
    assert (tmp_path / "b").read_bytes() == b"0123456789"


def test_download_rejects_oversized_response(tmp_path, monkeypatch):
    monkeypatch.setattr(da.urllib.request, "urlopen", lambda req, timeout: _Resp(b"x" * 11))
    with pytest.raises(da.ArtifactError, match="larger"):
        da._download_to("https://example.invalid/b.tar.gz", tmp_path / "b", 10)


def test_download_error_does_not_echo_url(tmp_path, monkeypatch):
    def fail(req, timeout):
        raise OSError("https://example.invalid/secret-path?token=abc")

    monkeypatch.setattr(da.urllib.request, "urlopen", fail)
    with pytest.raises(da.ArtifactError) as exc:
        da._download_to("https://example.invalid/secret-path?token=abc", tmp_path / "b", 10)
    assert "secret-path" not in str(exc.value) and "token" not in str(exc.value)


# --------------------------------------------------------------------------- package (synthetic)
@pytest.fixture
def packaging(run, tmp_path, monkeypatch):
    """Point package at the synthetic run, a synthetic active selection and a tmp lock/dist."""
    for name, data in PAYLOAD.items():
        (run["art"] / name).write_bytes(data)
    zs_art = da.ARTIFACTS_DIR / "zs_tiny"
    zs_art.mkdir()
    zs = run["manifest"].model_copy(update={"run_name": "zs_tiny", "kind": "zero_shot", "files": []})
    (zs_art / "manifest.json").write_text(zs.model_dump_json(indent=2))
    sel = tmp_path / "selection_active.json"
    sel.write_text(json.dumps({"selected_fine_tuned_run": RUN, "zero_shot_baseline_run": "zs_tiny",
                               "deployment_intent": {"predict": RUN, "predict_zero_shot": "zs_tiny"}}))
    monkeypatch.setattr(da, "SELECTION", sel)
    monkeypatch.setattr(da, "LOCK_PATH", tmp_path / "deploy" / "artifact_lock.json")
    monkeypatch.setattr(da, "DIST_DIR", tmp_path / "dist")
    return run


OLD_RELEASE = {"run_name": "ft_old_s0", "bundle_file": "ft_old_s0.tar.gz", "bundle_sha256": "a" * 64,
               "bundle_bytes": 5, "url": "https://example.invalid/model-v1/ft_old_s0.tar.gz"}


def test_package_refuses_a_run_other_than_the_selected_one(packaging):
    with pytest.raises(da.ArtifactError, match="only the selected run"):
        da.cmd_package(None, "ft_old_s0")
    assert not da.LOCK_PATH.exists()


def test_package_keeps_previous_release_in_history(packaging, capsys):
    da.LOCK_PATH.parent.mkdir(parents=True)
    da.LOCK_PATH.write_text(json.dumps({"fine_tuned": OLD_RELEASE}))
    url = "https://example.invalid/model-v2/" + RUN + ".tar.gz"
    da.cmd_package(url, RUN)
    lock = json.loads(da.LOCK_PATH.read_text())
    assert lock["fine_tuned"]["run_name"] == RUN and lock["fine_tuned"]["url"] == url
    assert lock["fine_tuned"]["bundle_sha256"] == packaging["lock"]["fine_tuned"]["bundle_sha256"]
    assert len(lock["history"]) == 1
    old = dict(lock["history"][0])
    assert old.pop("status").startswith("superseded")
    assert old == OLD_RELEASE  # recorded unchanged
    # Re-packaging does not duplicate the history entry, and keeps the URL for the same bundle.
    da.cmd_package(None, RUN)
    lock2 = json.loads(da.LOCK_PATH.read_text())
    assert lock2["history"] == lock["history"] and lock2["fine_tuned"]["url"] == url
    assert (da.DIST_DIR / f"{RUN}.tar.gz").read_bytes() == packaging["bundle"]


# --------------------------------------------------------------------------- committed lock file
REPO = Path(__file__).resolve().parents[1]


def _committed_lock() -> dict:
    return json.loads((REPO / "deploy" / "artifact_lock.json").read_text(encoding="utf-8"))


ACTIVE_SELECTION = REPO / "results" / "experiments" / "distilbert" / "selection_distilbert.json"
BERTMINI_RELEASE = {
    "run_name": "ft_bertmini_lr3e-4_s42",
    "bundle_sha256": "6cabd866f12f3cdf9e9a3eecb86dcf5ef7c62d1e31be57ec10f465099b0b38ab",
    "bundle_bytes": 41738600,
    "url": "https://github.com/emmabellerogo/finetunefleet/releases/download/model-v1/ft_bertmini_lr3e-4_s42.tar.gz",
}


def test_packager_reads_the_active_distilbert_selection():
    assert da.SELECTION == ACTIVE_SELECTION
    runs = da.deployment_runs()
    assert runs == {"fine_tuned": "ft_distilbert_lr5e-5_bs32_ep3_s42",
                    "zero_shot": "zero_shot_mobilebert_mnli"}


def test_committed_lock_matches_active_selection_and_manifests():
    lock = _committed_lock()
    sel = json.loads(ACTIVE_SELECTION.read_text(encoding="utf-8"))
    ft, zs = lock["fine_tuned"], lock["zero_shot"]
    assert ft["run_name"] == sel["selected_fine_tuned_run"] == sel["deployment_intent"]["predict"]
    assert zs["run_name"] == sel["zero_shot_baseline_run"] == sel["deployment_intent"]["predict_zero_shot"]
    assert ft["base_model"] == "distilbert/distilbert-base-uncased"

    ft_path = REPO / "artifacts" / ft["run_name"] / "manifest.json"
    assert _sha(ft_path.read_bytes()) == ft["manifest_sha256"]
    ft_m = ModelManifest.model_validate_json(ft_path.read_text(encoding="utf-8"))
    assert sorted(ft["files"]) == sorted([f.path for f in ft_m.files] + ["manifest.json"])

    zs_path = REPO / "artifacts" / zs["run_name"] / "manifest.json"
    assert _sha(zs_path.read_bytes()) == zs["manifest_sha256"]
    zs_m = ModelManifest.model_validate_json(zs_path.read_text(encoding="utf-8"))
    assert (zs["hf_repo"], zs["hf_revision"]) == (zs_m.base_model, zs_m.base_model_revision)
    assert da.REVISION_RE.match(zs["hf_revision"])


def test_committed_lock_url_and_bundle_pin():
    ft = _committed_lock()["fine_tuned"]
    assert ft["url"].startswith("https://") and ft["url"].endswith("/" + ft["bundle_file"])
    assert len(ft["bundle_sha256"]) == 64 and int(ft["bundle_bytes"]) > 0


def test_committed_lock_preserves_bertmini_release():
    history = _committed_lock().get("history", [])
    old = [h for h in history if h.get("run_name") == BERTMINI_RELEASE["run_name"]]
    assert len(old) == 1
    for key, value in BERTMINI_RELEASE.items():
        assert old[0][key] == value


def test_committed_historical_selection_is_unchanged():
    sel = json.loads((REPO / "results" / "experiments" / "selection.json").read_text(encoding="utf-8"))
    assert sel["selected_fine_tuned_run"] == "ft_bertmini_lr3e-4_s42"


def _served_manifest(slot: str, parent: str) -> str:
    """The manifest Render must serve for a slot: the validated int8 variant if
    selection_compression.json chose one, otherwise the original evaluated manifest."""
    sel_path = REPO / "results" / "experiments" / "compression" / "selection_compression.json"
    chosen = json.loads(sel_path.read_text(encoding="utf-8"))["chosen"][slot]
    assert chosen["parent_run"] == parent
    run = chosen["served_run"] or parent
    return f"artifacts/{run}/manifest.json"


def test_committed_render_blueprint_serves_the_locked_runs():
    """Render serves, per slot, what selection_compression.json chose for the locked run."""
    text = (REPO / "render.yaml").read_text(encoding="utf-8")
    lock = _committed_lock()
    assert "plan: free" in text
    for key, slot in (("FINE_TUNED_MANIFEST", "fine_tuned"), ("ZERO_SHOT_MANIFEST", "zero_shot")):
        parent = lock[slot]["run_name"]
        path = _served_manifest(slot, parent)
        assert (REPO / path).is_file(), f"{path} does not exist"
        assert f'{key}\n        value: "{path}"' in text
        served = json.loads((REPO / path).read_text(encoding="utf-8"))
        spec = served["hyperparams"].get("runtime_compression")
        if spec is not None:
            assert spec["parent_run"] == parent
            assert spec["parent_manifest_sha256"] == lock[slot]["manifest_sha256"]
        else:
            assert _sha((REPO / path).read_bytes()) == lock[slot]["manifest_sha256"]
    assert "__int8" in text.split("FINE_TUNED_MANIFEST", 1)[1].split("\n", 2)[1]
    assert "zero_shot_mobilebert_mnli__int8" not in text
    assert "artifacts/ft_bertmini" not in text
    assert "scripts.deploy_artifacts fetch" in text
    assert "FTF_FAKE_MODELS" not in text.split("envVars:", 1)[1]


def test_committed_docker_check_serves_the_same_manifests_as_render():
    render = (REPO / "render.yaml").read_text(encoding="utf-8")
    docker = (REPO / "deploy" / "linux-check" / "Dockerfile").read_text(encoding="utf-8")
    for key in ("FINE_TUNED_MANIFEST", "ZERO_SHOT_MANIFEST"):
        value = render.split(f"{key}\n        value: ", 1)[1].split("\n", 1)[0].strip('"')
        assert f"{key}={value}" in docker
