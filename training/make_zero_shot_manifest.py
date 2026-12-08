"""Write artifacts/zero_shot_mobilebert_mnli/manifest.json (no weights).

The zero-shot configuration below was fixed BEFORE looking at any SMS data and is
never tuned on test (see docs/ZERO_SHOT_PROVENANCE.md).

    .venv/bin/python -m training.make_zero_shot_manifest
"""
from __future__ import annotations

from shared.contracts import ModelManifest
from shared.zero_shot import ZERO_SHOT_METHOD
from training.common import (ARTIFACTS_DIR, ZERO_SHOT_MODEL, ZERO_SHOT_REVISION, git_sha,
                             now_utc, versions, write_json)

RUN_NAME = "zero_shot_mobilebert_mnli"

PROVENANCE_NOTE = (
    "typeform/mobilebert-uncased-mnli = google/mobilebert-uncased (pre-trained on BooksCorpus + "
    "English Wikipedia per MobileBERT paper, arXiv:2004.02984) fine-tuned on MultiNLI only "
    "(model card datasets: multi_nli). No SMS or spam-classification data is listed. Not "
    "independently re-verifiable: Typeform published no training script/logs. Rejected "
    "alternatives with VERIFIED SMS-spam exposure: google/flan-t5-small (Flan 2022 includes NIv2 "
    "task109_smsspamcollection_spamsmsdetection) and MoritzLaurer *-zeroshot-v1.x (sms_spam in "
    "training mix). See docs/ZERO_SHOT_PROVENANCE.md."
)


def build_manifest() -> ModelManifest:
    return ModelManifest(
        run_name=RUN_NAME,
        kind="zero_shot",
        base_model=ZERO_SHOT_MODEL,
        base_model_revision=ZERO_SHOT_REVISION,
        max_length=256,
        decision_threshold=0.5,
        prompt_template="This is {}.",
        verbalizers={"spam": "an advertisement", "ham": "a conversation between friends"},
        zero_shot_method=ZERO_SHOT_METHOD,
        provenance_note=PROVENANCE_NOTE,
        hyperparams={"calibration": "none", "threshold_source": "a priori (0.5)",
                     "truncation": "only_first (premise)",
                     "method_frozen": "2026-12-07, before any SMS corpus row was read; chosen "
                                      "from 7 template/verbalizer variants on 8 invented "
                                      "messages (see docs/ZERO_SHOT_PROVENANCE.md)"},
        files=[],
        artifact_uri=f"hf://{ZERO_SHOT_MODEL}@{ZERO_SHOT_REVISION}",
        git_sha=git_sha(),
        created_at=now_utc(),
        **versions(),
    )


def main() -> None:
    m = build_manifest()
    path = ARTIFACTS_DIR / RUN_NAME / "manifest.json"
    write_json(path, m.model_dump(mode="json"))
    print(f"wrote {path.relative_to(ARTIFACTS_DIR.parent)}")


if __name__ == "__main__":
    main()
