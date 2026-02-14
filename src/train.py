import argparse
import inspect
import json
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import DatasetDict, load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.utils import logging as hf_logging

LABEL_MAP = {0: "Legit", 1: "Scam"}


@dataclass
class RunConfig:
    train_file: str
    eval_file: str
    model_name: str
    output_dir: str
    text_column: str
    label_column: str
    validation_size: float
    max_train_samples: int
    max_eval_samples: int
    max_length: int
    learning_rate: float
    weight_decay: float
    num_train_epochs: int
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    lora_target_modules: List[str]
    error_examples: int
    seed: int


class JsonlLoggerCallback(TrainerCallback):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        row = {"step": int(state.global_step), "epoch": state.epoch, **logs}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for scam message classification")
    parser.add_argument("--train-file", required=True, help="CSV path with columns: text,label")
    parser.add_argument("--eval-file", default="", help="Optional eval CSV. If missing, split from train file.")
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-eval-samples", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--num-train-epochs", type=int, default=3)
    parser.add_argument("--per-device-train-batch-size", type=int, default=16)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=32)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", default="query,value")
    parser.add_argument("--error-examples", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    return RunConfig(
        train_file=args.train_file,
        eval_file=args.eval_file,
        model_name=args.model_name,
        output_dir=args.output_dir,
        text_column=args.text_column,
        label_column=args.label_column,
        validation_size=args.validation_size,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        max_length=args.max_length,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=[m.strip() for m in args.lora_target_modules.split(",") if m.strip()],
        error_examples=args.error_examples,
        seed=args.seed,
    )


def load_splits(config: RunConfig) -> DatasetDict:
    if config.eval_file:
        ds = load_dataset("csv", data_files={"train": config.train_file, "test": config.eval_file})
        return DatasetDict(train=ds["train"], test=ds["test"])
    ds = load_dataset("csv", data_files={"train": config.train_file})["train"]
    split = ds.train_test_split(test_size=config.validation_size, seed=config.seed)
    return DatasetDict(train=split["train"], test=split["test"])


def normalize_labels(ds: DatasetDict, label_column: str) -> DatasetDict:
    def normalize(batch):
        values = []
        for x in batch[label_column]:
            if isinstance(x, str):
                token = x.strip().lower()
                if token in {"0", "legit"}:
                    values.append(0)
                elif token in {"1", "scam"}:
                    values.append(1)
                else:
                    raise ValueError(f"Unsupported label value: {x}")
            else:
                ix = int(x)
                if ix not in (0, 1):
                    raise ValueError(f"Label must be 0 or 1. Found: {ix}")
                values.append(ix)
        batch[label_column] = values
        return batch

    ds["train"] = ds["train"].map(normalize, batched=True)
    ds["test"] = ds["test"].map(normalize, batched=True)
    return ds


def subset_dataset(ds, max_samples: int, seed: int):
    if max_samples <= 0:
        return ds
    return ds.shuffle(seed=seed).select(range(min(max_samples, len(ds))))


def compute_metrics(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def build_trainer(**kwargs) -> Trainer:
    trainer_signature = inspect.signature(Trainer.__init__)
    if "processing_class" in trainer_signature.parameters and "tokenizer" in kwargs:
        kwargs["processing_class"] = kwargs.pop("tokenizer")
    return Trainer(**kwargs)


def model_param_stats(model) -> Dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_percent": float(100 * trainable / total),
    }


def save_error_examples(
    raw_eval_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_file: Path,
    text_column: str,
    max_rows: int,
) -> None:
    errors = []
    for i, (truth, pred) in enumerate(zip(y_true, y_pred)):
        if int(truth) == int(pred):
            continue
        errors.append(
            {
                "index": int(i),
                "text": str(raw_eval_df.iloc[i][text_column]),
                "true_label_id": int(truth),
                "pred_label_id": int(pred),
                "true_label": LABEL_MAP[int(truth)],
                "pred_label": LABEL_MAP[int(pred)],
            }
        )
        if len(errors) >= max_rows:
            break
    pd.DataFrame(errors).to_csv(out_file, index=False)


def main() -> int:
    config = parse_args()
    set_seed(config.seed)

    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = Path(config.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    with (run_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=2)

    ds = normalize_labels(load_splits(config), config.label_column)
    ds["train"] = subset_dataset(ds["train"], config.max_train_samples, config.seed)
    ds["test"] = subset_dataset(ds["test"], config.max_eval_samples, config.seed)

    raw_eval_df = ds["test"].to_pandas()[[config.text_column, config.label_column]].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    def tokenize(batch):
        return tokenizer(batch[config.text_column], truncation=True, max_length=config.max_length)

    tokenized = ds.map(tokenize, batched=True)
    tokenized = tokenized.rename_column(config.label_column, "labels")
    tokenized["train"].set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    tokenized["test"].set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    old_hf_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        baseline_model = AutoModelForSequenceClassification.from_pretrained(
            config.model_name,
            num_labels=2,
            id2label=LABEL_MAP,
            label2id={"Legit": 0, "Scam": 1},
        )
    finally:
        hf_logging.set_verbosity(old_hf_verbosity)

    eval_args = TrainingArguments(
        output_dir=str(run_dir / "baseline_eval"),
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        dataloader_pin_memory=False,
        report_to=[],
    )
    baseline_trainer = build_trainer(
        model=baseline_model,
        args=eval_args,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        tokenizer=tokenizer,
    )
    baseline_pred = baseline_trainer.predict(tokenized["test"])
    baseline_y_pred = np.argmax(baseline_pred.predictions, axis=-1)
    baseline_metrics = compute_metrics((baseline_pred.predictions, baseline_pred.label_ids))

    old_hf_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        base_for_lora = AutoModelForSequenceClassification.from_pretrained(
            config.model_name,
            num_labels=2,
            id2label=LABEL_MAP,
            label2id={"Legit": 0, "Scam": 1},
        )
    finally:
        hf_logging.set_verbosity(old_hf_verbosity)

    full_stats = model_param_stats(base_for_lora)
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target_modules,
        inference_mode=False,
    )
    lora_model = get_peft_model(base_for_lora, lora_cfg)
    lora_stats = model_param_stats(lora_model)

    ta_sig = inspect.signature(TrainingArguments.__init__)
    train_args_kwargs = {
        "output_dir": str(run_dir / "checkpoints"),
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "num_train_epochs": config.num_train_epochs,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "per_device_eval_batch_size": config.per_device_eval_batch_size,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "logging_steps": 20,
        "report_to": [],
        "seed": config.seed,
        "dataloader_pin_memory": False,
    }
    if "evaluation_strategy" in ta_sig.parameters:
        train_args_kwargs["evaluation_strategy"] = "epoch"
    else:
        train_args_kwargs["eval_strategy"] = "epoch"
    train_args = TrainingArguments(**train_args_kwargs)

    trainer = build_trainer(
        model=lora_model,
        args=train_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        tokenizer=tokenizer,
        callbacks=[JsonlLoggerCallback(run_dir / "train_log.jsonl")],
    )
    trainer.train()

    adapter_dir = run_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    ft_pred = trainer.predict(tokenized["test"])
    ft_y_pred = np.argmax(ft_pred.predictions, axis=-1)
    ft_metrics = compute_metrics((ft_pred.predictions, ft_pred.label_ids))

    save_error_examples(
        raw_eval_df=raw_eval_df,
        y_true=baseline_pred.label_ids,
        y_pred=baseline_y_pred,
        out_file=run_dir / "errors_baseline.csv",
        text_column=config.text_column,
        max_rows=config.error_examples,
    )
    save_error_examples(
        raw_eval_df=raw_eval_df,
        y_true=ft_pred.label_ids,
        y_pred=ft_y_pred,
        out_file=run_dir / "errors_finetuned.csv",
        text_column=config.text_column,
        max_rows=config.error_examples,
    )

    summary = {
        "timestamp": datetime.now().isoformat(),
        "python": sys.version,
        "torch_version": torch.__version__,
        "model": config.model_name,
        "train_samples": len(tokenized["train"]),
        "eval_samples": len(tokenized["test"]),
        "baseline_metrics": baseline_metrics,
        "finetuned_metrics": ft_metrics,
        "metric_gain": {
            "accuracy": float(ft_metrics["accuracy"] - baseline_metrics["accuracy"]),
            "precision": float(ft_metrics["precision"] - baseline_metrics["precision"]),
            "recall": float(ft_metrics["recall"] - baseline_metrics["recall"]),
            "f1": float(ft_metrics["f1"] - baseline_metrics["f1"]),
        },
        "full_model_trainable": full_stats,
        "lora_trainable": lora_stats,
        "lora_target_modules": config.lora_target_modules,
    }
    with (run_dir / "metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
