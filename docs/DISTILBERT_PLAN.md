# Plan: a compliant DistilBERT path (proposal; nothing trained yet)

> **Status: configurations pre-registered in code, 2026-12-07. Nothing trained, scored or published yet.** Emma approves this plan before any step runs and runs every command herself.

## Why
- The Product 6 brief, variant (A), says "SMS spam classification fine-tuned from distilbert-base-uncased" (`docs/briefs/product6.md`).
- Every fine-tuned run so far uses BERT-Mini (`google/bert_uncased_L-4_H-256_A-4`).
- Nobody has approved that substitution, so this plan does **not** assume approval.
- Emma may still ask the instructor. Whatever the answer, it should be recorded in `docs/COMPLIANCE.md`.

## Rules that do not change
1. **Keep all existing work.**
   - The four `ft_bertmini_*_s42` runs, their manifests, Trainer logs and published rows stay as they are, with no renames or deletes.
   - The `selection.json` frozen at 2026-12-08T02:51:27Z is not edited.
   - Published results are not changed.
2. **Same frozen split:** `uci-sms-v1-s42-0eca4351`.
   - That's 3,611 train, 774 validation and 774 test examples (group representatives).
   - DistilBERT runs read it through Hugging Face `datasets` (`shared/hf_dataset.py`), which refuses to proceed if the view differs from the frozen split CSV.
3. **Validation only for every choice.**
   - Per-epoch checkpoint selection and the choice between configurations both use validation spam F1.
   - The test split isn't loaded by `training/train.py`.
4. **Pre-register before training.** The configurations, the selection rule and the deployment rule below are committed **before** the first DistilBERT run starts.

## Test-split disclosure (must appear in the README and report)
- **The test split has already been used once.**
  - On 2026-12-07 (local time), after the BERT-Mini selection was frozen, it was scored for `ft_bertmini_lr3e-4_s42`, the zero-shot baseline `zero_shot_mobilebert_mnli`, and the labelled diagnostic `zero_shot_mobilebert_mnli_valtuned`.
  - Those numbers are in `results/experiments/evaluations.json` and are already published.
- **Any DistilBERT test score is a second use of the same split.** It must be called "a second, pre-registered evaluation on the previously used test split". It must never be called the first, untouched or held-out-only evaluation.
- **The team has seen the BERT-Mini test results.** To limit how much that can shape the DistilBERT design:
  - the configurations below use standard DistilBERT fine-tuning values, not values tuned to the observed results;
  - the deployment rule is fixed in advance and does not depend on any test number.
- **This step is not blind.** It is a disclosed, pre-registered repeat use, and the report should say so plainly.

## Pre-registered configurations (in `training/configs.py`, 2026-12-07)
- **Model:** `distilbert/distilbert-base-uncased`, the Hub's canonical id for `distilbert-base-uncased`, at revision `12040accade4e8a0f71eabdb258fecc2e7e948be`.
  - That is the `refs/main` of the complete copy in the local Hugging Face cache, downloaded 2026-11-08. Its `model.safetensors` is 267,954,768 bytes.
  - It hasn't been re-checked against the Hub. The manifest records the revision and every saved file's sha256 either way.
- **Shared by all three runs:**
  - seed 42, `max_length` 128, eval batch size 64, weight decay 0.01, warmup ratio 0.06, linear schedule, no class weighting;
  - CPU, 4 threads, `full_determinism`, `data_pipeline = hf_datasets`;
  - checkpoint chosen per epoch on validation spam F1.
- **The minimum of three configurations** varies all three factors the brief names. They can't all vary one at a time with three runs, so one comparison is confounded:

| key | run name | learning rate | batch size | epochs | differs from anchor in |
|---|---|---|---|---|---|
| `lr5e-5_bs32_ep3` | `ft_distilbert_lr5e-5_bs32_ep3_s42` | 5e-5 | 32 | 3 | — (anchor) |
| `lr2e-5_bs32_ep3` | `ft_distilbert_lr2e-5_bs32_ep3_s42` | **2e-5** | 32 | 3 | learning rate |
| `lr5e-5_bs16_ep4` | `ft_distilbert_lr5e-5_bs16_ep4_s42` | 5e-5 | **16** | **4** | batch size **and** epochs (confounded) |

- **Optional fourth run.** A run such as `lr5e-5_bs32_ep4` would separate the epochs effect from the batch-size effect. Add it only **before** the first DistilBERT run. Adding it after seeing validation results would be a post-hoc choice.
- **Selection rule** (`DISTILBERT_SELECTION_RULE`): highest validation spam F1. Exact ties go to the config listed earlier.
- **Deployment rule, fixed in advance:**
  - The DistilBERT validation winner is the model served at `/predict`.
  - The BERT-Mini runs are supplementary evidence. They are not compared against DistilBERT for any choice.
- **Kept separate:** these configs live in their own registry. `training/evaluate.py` and `selection.json` still see only the BERT-Mini sweep, and the DistilBERT evaluation stage still has to be written.
- **Locked by tests:** `tests/test_training_configs.py` pins the values and the unchanged BERT-Mini sweep.

## Training cost (estimate, not measured)
- **Time:** DistilBERT does roughly 13× the per-token compute of BERT-Mini (6 layers of width 768, against 4 of width 256). BERT-Mini took about 80–160 s per run on the Mac's CPU.
  - BERT-Mini took 20–28 s per epoch on this Mac's CPU (`logs/trainer/*/run_config.json`: 80–112 s for 4 epochs, 113 steps each). Applying an 8–14× factor gives about 3–6.5 minutes per epoch.
  - About 8–20 minutes for each 3-epoch run, and 12–30 minutes for `lr5e-5_bs16_ep4`. That's 4 epochs at 226 smaller steps each.
  - About 30–70 minutes for all three. These are estimates; the actual durations will be recorded in `run_config.json`.
- **Disk:** each run saves about 255 MB of safetensors (git-ignored). The intermediate checkpoints are deleted after each run.

## Selection and test evaluation records
- **The current `selection.json` stays as written.** The DistilBERT selection goes in a **new** file, `results/experiments/selection_distilbert.json`. It records:
  - the rule and the validation leaderboard;
  - a `supersedes_for_deployment: "selection.json"` field;
  - the reason ("brief compliance: variant A requires distilbert-base-uncased");
  - the test-split disclosure above.
- **The publisher guard:** `scripts/publish_results.py` refuses a moved selection, by design. Changing it to accept exactly this superseding record, and only with an explicit flag, is a separate code change that needs Emma's approval first.
- **Test scoring:** after `selection_distilbert.json` is written, the test split is scored for the DistilBERT winner. The zero-shot baseline's test scores already exist; they are reused, not re-run.
  - The paired bootstrap Δ (DistilBERT winner minus zero-shot) is computed on the same 774 test examples.
  - The existing BERT-Mini comparisons stay as they are.

## Hosting (Render Free, 512 MB): main risk
- **Memory, measured on the Mac only.** bert-mini plus a DistilBERT-sized NLI model peaked at 538 MB without the web stack (`results/feasibility/SUMMARY.md`).
- **Memory, estimated for the planned pair.** A fp32 DistilBERT classifier (about 268 MB of weights) plus mobilebert-mnli plus the API is likely to exceed 512 MB on Linux. Not measured.
- **Options**, each disclosed, and each one changes what has to be evaluated:
  1. **Dynamic int8 quantization of DistilBERT's linear layers when loading.**
     - Estimated weights fall to roughly 140 MB, since the embeddings stay fp32.
     - The quantized model is a different model. Its validation F1 must be checked against the fp32 winner with a tolerance set in advance (for example, a drop of no more than 0.01), and **the quantized model is the one scored on test and served**.
     - This needs an API change and a new manifest field.
  2. **Serve the zero-shot baseline from a second Render Free service.** Both services draw on the same free monthly hours; check Render's current pricing page. The dashboard would then call two base URLs.
  3. **A paid instance.** This is outside the project's no-paid-resources rule.
- **Bundle:** about 255 MB in fp32, which fits a GitHub Release (2 GB per file). It's too large for Supabase Storage's 50 MB free-plan file limit.
- **Verification:** the Render memory check from `docs/DEPLOYMENT.md` (step 7) applies unchanged.

## Steps (each needs Emma's go-ahead; one command at a time)
1. Approve this plan, choosing a hosting option: 1 or 2.
2. Install `datasets` (`requirements-train.txt`), then run the new offline tests.
3. Commit the configs (done in code: `training/configs.py`, `training/common.py`) as the pre-registration **before** training.
4. Train the three runs, one command at a time.
5. Run the validation evaluation and write `selection_distilbert.json`.
6. Score the winner once on test, disclosing it as a second use of the split.
7. Package the bundle, publish the release asset, measure memory on Render, deploy, verify, and only then set `is_deployed`.
8. Re-record the regression reference for the new served model (`scripts/make_regression_reference.py --replace`).

## What changes for compliance once these steps are done
- The base model, the Trainer, and the varied factors (learning rate, batch size, epochs) all match the brief.
- The disclosure keeps the evaluation honest.
- The BERT-Mini work stays as a documented earlier sweep.
