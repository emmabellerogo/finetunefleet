"""Fine-tune one pre-registered configuration with the Hugging Face Trainer.

    .venv/bin/python -m training.train --config baseline
    .venv/bin/python -m training.train --all
    .venv/bin/python -m training.train --config lr5e-5_bs32_ep3      # DistilBERT anchor
    .venv/bin/python -m training.train --all-distilbert
    .venv/bin/python -m training.train --config baseline --data-pipeline torch_dataset   # legacy

Data pipeline (``--data-pipeline``)
* ``hf_datasets`` (default for every NEW run): the frozen split as a Hugging Face
  ``datasets.Dataset`` (shared/hf_dataset.py), tokenised with ``Dataset.map``.
* ``torch_dataset``: the in-memory ``EncodedDataset`` below. The four BERT-Mini runs
  (ft_bertmini_*_s42) were trained this way; it is kept only so they can be reproduced
  exactly as recorded. Both read the same frozen rows in the same order.
The choice is recorded in the manifest's hyperparams and in run_config.json.

Uses ONLY the train split for gradient updates and the VALIDATION split for per-epoch
checkpoint selection. Never touches the test split. CPU only (deterministic, matches
the Render target); see training/configs.py for the pre-registered design.

Outputs (per run_name):
* artifacts/<run_name>/  weights + tokenizer (git-ignored) + manifest.json (committable)
* logs/trainer/<run_name>/log_history.json  (Trainer state log_history, verbatim)
* logs/trainer/<run_name>/run_config.json   (config, environment, timings, best step)
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,  # noqa: E402
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

from shared.contracts import LABELS, LABEL_TO_ID, ModelManifest  # noqa: E402
from shared.sms_data import dataset_version_info, load_records, split_texts  # noqa: E402
from training.artifact_utils import manifest_files  # noqa: E402
from training.common import (ARTIFACTS_DIR, FT_BASES, TRAINER_LOG_DIR, git_sha,  # noqa: E402
                             now_utc, versions, write_json)
from training.configs import (ALL_CONFIG_KEYS, CONFIG_ORDER, DISTILBERT_ORDER,  # noqa: E402
                              get_config, run_name)
from training.metrics import compute_metrics as spam_metrics  # noqa: E402

DATA_PIPELINES = ("hf_datasets", "torch_dataset")

TRAIN_THREADS = 4  # fixed so CPU float reductions are reproducible run-to-run


class EncodedDataset(torch.utils.data.Dataset):
    def __init__(self, tokenizer, texts, labels, max_length):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_length)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


class WeightedTrainer(Trainer):
    def __init__(self, *a, class_weights=None, **kw):
        super().__init__(*a, **kw)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False):
        if self.class_weights is None:
            return super().compute_loss(model, inputs, return_outputs)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels, weight=self.class_weights.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss


def hf_compute_metrics(eval_pred):
    logits, labels = eval_pred
    logits = torch.tensor(logits, dtype=torch.float32)
    p_spam = torch.softmax(logits, -1)[:, LABEL_TO_ID["spam"]].numpy()
    preds = (p_spam >= 0.5).astype(np.int64)  # identical rule to shared.inference
    return spam_metrics(np.asarray(labels), preds)


def is_complete(key: str) -> bool:
    name = run_name(key)
    return (ARTIFACTS_DIR / name / "manifest.json").is_file() and \
        (TRAINER_LOG_DIR / name / "run_config.json").is_file()


def train_one(key: str, force_fresh: bool = False, data_pipeline: str = "hf_datasets") -> dict | None:
    if data_pipeline not in DATA_PIPELINES:
        raise ValueError(f"unknown data pipeline {data_pipeline!r}")
    cfg = get_config(key)
    name = run_name(key)
    if is_complete(key) and not force_fresh:
        print(f"{name}: already complete (manifest + run_config present); skipping")
        return None
    base, rev = FT_BASES[cfg["base_key"]]
    torch.set_num_threads(TRAIN_THREADS)
    set_seed(cfg["seed"])

    dv = dataset_version_info()
    records = load_records()
    tr_x, tr_y = split_texts(records, "train")
    va_x, va_y = split_texts(records, "validation")
    # The test split is never loaded here.

    tok = AutoTokenizer.from_pretrained(base, revision=rev, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, revision=rev, local_files_only=True, num_labels=2,
        id2label={i: n for i, n in enumerate(LABELS)}, label2id=dict(LABEL_TO_ID))
    # The google BERT miniature .bin stores some TF-converted (transposed) weights as
    # non-contiguous views; safetensors refuses those, so pack them once up front.
    for p in model.parameters():
        p.data = p.data.contiguous()
    if data_pipeline == "hf_datasets":
        from shared.hf_dataset import build_model_splits, tokenize_split

        dsd = build_model_splits(records)  # checks equality with split_texts()
        train_ds = tokenize_split(dsd["train"], tok, cfg["max_length"])
        val_ds = tokenize_split(dsd["validation"], tok, cfg["max_length"])
        del dsd  # drop the in-memory test split view; it is never used for training
    else:
        train_ds = EncodedDataset(tok, tr_x, tr_y, cfg["max_length"])
        val_ds = EncodedDataset(tok, va_x, va_y, cfg["max_length"])

    class_weights = None
    if cfg["class_weighting"] == "inverse_frequency":
        counts = np.bincount(np.asarray(tr_y), minlength=2).astype(np.float64)
        w = counts.sum() / (2.0 * counts)
        class_weights = torch.tensor(w, dtype=torch.float32)
        cfg["class_weights"] = [round(float(x), 6) for x in w]

    out_dir = ARTIFACTS_DIR / name
    ckpt_dir = out_dir / "checkpoints"
    # Resume an interrupted run from its newest epoch checkpoint (Trainer restores
    # optimizer, scheduler, RNG and best-metric state); otherwise start clean.
    resume_from = None
    ckpts = sorted(ckpt_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1])) \
        if ckpt_dir.is_dir() else []
    if ckpts and not force_fresh:
        resume_from = str(ckpts[-1])
        print(f"{name}: resuming from {Path(resume_from).name}")
    elif out_dir.exists():
        shutil.rmtree(out_dir)
    args = TrainingArguments(
        output_dir=str(ckpt_dir),
        learning_rate=cfg["learning_rate"],
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
        weight_decay=cfg["weight_decay"],
        warmup_ratio=cfg["warmup_ratio"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=25,
        load_best_model_at_end=True,
        metric_for_best_model="f1_spam",
        greater_is_better=True,
        save_total_limit=2,
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        full_determinism=True,
        use_cpu=True,
        dataloader_num_workers=0,
        report_to="none",
        disable_tqdm=True,
        save_safetensors=True,
    )
    trainer = WeightedTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                              tokenizer=tok, data_collator=DataCollatorWithPadding(tok),
                              compute_metrics=hf_compute_metrics, class_weights=class_weights)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume_from)
    duration = time.time() - t0
    state = trainer.state
    best_step = int(Path(state.best_model_checkpoint).name.split("-")[-1])
    best_metric = float(state.best_metric)

    trainer.save_model(str(out_dir))  # best weights (load_best_model_at_end) + tokenizer
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    (out_dir / "training_args.bin").unlink(missing_ok=True)

    files = manifest_files(out_dir)
    hyper = {k: v for k, v in cfg.items() if k not in ("seed", "base_key")}
    hyper["train_threads"] = TRAIN_THREADS
    hyper["data_pipeline"] = data_pipeline
    manifest = ModelManifest(
        run_name=name, kind="fine_tuned", base_model=base, base_model_revision=rev,
        max_length=cfg["max_length"], decision_threshold=0.5,
        dataset_version=dv.dataset_version, dataset_fingerprint=dv.fingerprint,
        hyperparams=hyper, seed=cfg["seed"], best_checkpoint_step=best_step, files=files,
        git_sha=git_sha(), created_at=now_utc(), **versions())
    write_json(out_dir / "manifest.json", manifest.model_dump(mode="json"))

    log_dir = TRAINER_LOG_DIR / name
    write_json(log_dir / "log_history.json", state.log_history)
    summary = {
        "run_name": name, "config": cfg, "base_model": base, "base_model_revision": rev,
        "dataset_version": dv.dataset_version, "dataset_fingerprint": dv.fingerprint,
        "train_examples": len(tr_y), "validation_examples": len(va_y),
        "train_device": "cpu", "train_threads": TRAIN_THREADS, "data_pipeline": data_pipeline,
        "full_determinism": True, "train_duration_s": round(duration, 2),
        "resumed_from_checkpoint": Path(resume_from).name if resume_from else None,
        "train_duration_note": ("covers only the resumed portion" if resume_from
                                else "full run"),
        "global_step": state.global_step, "best_checkpoint_step": best_step,
        "best_validation_f1_spam_trainer": best_metric,
        "platform": {"system": platform.system(), "machine": platform.machine(),
                     "python": platform.python_version(), **versions()},
        "git_sha": git_sha(), "created_at": now_utc().isoformat(),
    }
    write_json(log_dir / "run_config.json", summary)
    print(f"{name}: best step {best_step}, val f1_spam {best_metric:.4f}, {duration:.0f}s")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=ALL_CONFIG_KEYS)
    ap.add_argument("--all", action="store_true", help="every BERT-Mini config (CONFIG_ORDER)")
    ap.add_argument("--all-distilbert", action="store_true",
                    help="every pre-registered DistilBERT config (DISTILBERT_ORDER)")
    ap.add_argument("--force", action="store_true",
                    help="retrain from scratch even if complete or a checkpoint exists "
                         "(DELETES artifacts/<run_name>/)")
    ap.add_argument("--data-pipeline", choices=DATA_PIPELINES, default="hf_datasets",
                    help="hf_datasets (default) or torch_dataset (legacy; reproduces the "
                         "BERT-Mini runs exactly as recorded)")
    a = ap.parse_args()
    if sum(bool(x) for x in (a.config, a.all, a.all_distilbert)) != 1:
        ap.error("give exactly one of --config, --all, --all-distilbert")
    keys = CONFIG_ORDER if a.all else DISTILBERT_ORDER if a.all_distilbert else [a.config]
    for k in keys:
        train_one(k, force_fresh=a.force, data_pipeline=a.data_pipeline)


if __name__ == "__main__":
    main()
