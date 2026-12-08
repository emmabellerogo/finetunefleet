# Run provenance disclosure: training and validation ran on uncommitted code

**Summary:** every training and evaluation run so far was executed while the code that ran it was **not yet committed**. The commit hashes recorded inside run files are what `git rev-parse HEAD` returned at the time. They identify the commit the working tree was based on, not the exact code that ran.

The recorded fields are left exactly as written. This note adds context and corrects nothing in them.

## What the recorded `git_sha` values mean

| Record | Recorded `git_sha` | Created (UTC, from the file) | Code that actually ran |
|---|---|---|---|
| `artifacts/zero_shot_mobilebert_mnli/manifest.json` | `0620a21` | 2026-12-08 02:26:00 | Untracked `shared/zero_shot.py`, `training/make_zero_shot_manifest.py` |
| `logs/trainer/ft_bertmini_baseline_s42/run_config.json` | `e6ee947` | 02:33:22 | Untracked `training/` and `shared/inference.py` |
| `logs/trainer/ft_bertmini_lr3e-4_s42/run_config.json` | `e6ee947` | 02:34:51 | Same as the baseline |
| `logs/trainer/ft_bertmini_ep8_s42/run_config.json` | `e6ee947` | 02:41:47 | Started on the same code as the baseline. Resumed from `checkpoint-113` on a modified `training/train.py` (see below) |
| `logs/trainer/ft_bertmini_clsweight_s42/run_config.json` | `e6ee947` | 02:46:56 | Modified `training/train.py` |
| `artifacts/zero_shot_mobilebert_mnli_valtuned/manifest.json` | `0620a21` | 02:49:58 | Written by `training/evaluate.py --stage validation`. Its `git_sha` was **copied from the base zero-shot manifest**; HEAD at the time was `e6ee947` |
| `results/experiments/selection.json` | `e6ee947` | frozen 02:51:27 | Untracked `training/evaluate.py` |

- `e6ee947` is the dataset commit; `0620a21` is the commit before it.
- `training/`, `shared/inference.py` and `shared/zero_shot.py` were untracked during every run above. They are first committed in the checkpoint that adds this note.

## A known code change between runs
- **What changed:** after the baseline and lr3e-4 runs, and before ep8 resumed, workstream B edited `training/train.py`:
  - it now skips runs that are already complete;
  - it resumes an interrupted run from its newest checkpoint and records `resumed_from_checkpoint`;
  - it adds `--force`.
- **What B reported:** the configurations, model setup, data, metrics and checkpoint selection were not changed.
- **Not independently checked:** no snapshot of the earlier file exists to compare against, so this is B's statement, not a verified diff.
- **Supporting evidence:**
  - The baseline was trained twice: once alone, and once again inside `--all` before the edit. Both runs gave the same best step and validation F1. The weight files were not compared.
  - Re-scoring each saved model with `shared.inference` in `training/evaluate.py --stage validation` reproduced the Trainer's best validation spam F1 for all four runs, to every printed digit. That confirms the saved weights are the recorded best checkpoints. It does not prove the code was identical.

## Other facts recorded in the run files
- **ep8 was interrupted** after epoch 1, at the user's request, and resumed from `checkpoint-113`. Its `train_duration_s` covers only the resumed part.
- **Selection came before test:** `selection.json` was written at 02:51:27 UTC, before any test-split scoring. The checkpoint commit that contains it was made before the test stage ran.

## Going forward
Commit the code before the test stage runs. The test-stage records will then carry a `git_sha` that matches the code that produced them.

## Data pipeline (added 2026-12-07)
- **BERT-Mini runs:** all four `ft_bertmini_*_s42` runs were trained on the in-memory `EncodedDataset` (`torch.utils.data.Dataset`) in `training/train.py`. Their manifests have no `data_pipeline` field. That's the historical record and it isn't edited.
- **New runs:** from this change on, `training/train.py` defaults to `--data-pipeline hf_datasets`. That's the frozen split as a Hugging Face `datasets.Dataset` (`shared/hf_dataset.py`), checked row by row against the same split.
- **Reproducing the earlier runs:** `--data-pipeline torch_dataset` uses the original path.
- **The choice is recorded** in the manifest's `hyperparams.data_pipeline` and in `run_config.json`.

## DistilBERT sweep (2026-12-07)
- **Pre-registered first:** the three configurations and the selection rule (with the tie rule) were committed in `5387988` at 20:33:04 −0700, before any DistilBERT run. All three manifests record `git_sha` `5387988`, and the training code was committed in that state.
- **Evaluator ran uncommitted:** `training/evaluate_distilbert.py` (validation scoring and selection) was run before it was committed. `results/experiments/distilbert/selection_distilbert.json` therefore records `git_sha` `5387988`, which doesn't contain that file. The evaluator is first committed together with its outputs, in the commit that adds this note. Claude (the coding assistant) made no edits to it after Emma ran it. No snapshot exists to prove the file is byte-identical to the version that ran.
- **Exact tie:** `ft_distilbert_lr5e-5_bs32_ep3_s42` and `ft_distilbert_lr5e-5_bs16_ep4_s42` have identical validation confusion counts (F1 0.9680851063829787). The pre-registered order chose the first. Their paired Δ is 0.0 [−0.0164, +0.0159], so the two are not distinguishable on validation.
- **BERT-Mini untouched:** `selection.json` and every BERT-Mini record are unchanged.

## DistilBERT final (test) evaluation (2026-12-08 UTC)
- **Selection committed first:** `selection_distilbert.json` was committed in `87a25e6` (2026-12-08 04:34:01 UTC). The test scoring is stamped `scored_at` 04:34:59 UTC in `final_test_record.json`, which records `selection_commit` `87a25e6` and the selection file's sha256. The evaluator refuses to run unless that file is committed and unmodified.
- **Evaluator ran uncommitted:** `training/final_eval_distilbert.py` was run before it was committed. The test outputs therefore record `git_sha` `87a25e6`, which doesn't contain that file. The evaluator is first committed together with its outputs, in the commit that adds this note. Claude (the coding assistant) made no edits to it after Emma ran it. No snapshot exists to prove the file is byte-identical to the version that ran.
- **Second test-split use:** this is a second, pre-registered use of the test split. The first use was for BERT-Mini on 2026-12-07 (`5265838`). Every output says so, and it must not be described as a first, untouched test.
- **Scored once:** only the selected run, `ft_distilbert_lr5e-5_bs32_ep3_s42`, was scored on test. The zero-shot and BERT-Mini test scores were reused from the files published on 2026-12-07, not re-run.
- **Written after the evaluation:** the DistilBERT publishing support in `scripts/publish_results.py`, `tests/test_publish_distilbert.py` and the rewritten `tests/test_behavioral_fine_tuned_beats_zero_shot.py`. They only read the results files.
- **Not deployed:** nothing in this step marks any run `is_deployed`.
