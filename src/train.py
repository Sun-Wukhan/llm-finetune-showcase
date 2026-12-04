"""Fine-tune DistilBERT on a subset of SST-2 (binary sentiment).

CPU-only by design. Defaults are sized for a small machine:
2500 training examples, max_length 64 (SST-2 sentences are short),
batch size 16, 2 epochs.

Usage:
    python src/train.py
    python src/train.py --train-size 2500 --epochs 2 --output-dir outputs/distilbert-sst2
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "distilbert-base-uncased"
ID2LABEL = {0: "negative", 1: "positive"}
LABEL2ID = {"negative": 0, "positive": 1}
ROOT = Path(__file__).resolve().parent.parent


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, average="binary")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-size", type=int, default=2500)
    ap.add_argument("--eval-size", type=int, default=500)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default=str(ROOT / "outputs" / "distilbert-sst2"))
    args = ap.parse_args()

    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    ds = load_dataset("stanfordnlp/sst2")
    train_ds = ds["train"].shuffle(seed=args.seed).select(range(args.train_size))
    eval_ds = ds["validation"].shuffle(seed=args.seed).select(range(args.eval_size))

    def tokenize(batch):
        return tokenizer(batch["sentence"], truncation=True, max_length=args.max_length)

    train_tok = train_ds.map(tokenize, batched=True, remove_columns=train_ds.column_names)
    eval_tok = eval_ds.map(tokenize, batched=True, remove_columns=eval_ds.column_names)
    # datasets map drops the label column if we remove all original columns by name;
    # labels were in original columns, so re-attach explicitly:
    train_tok = train_tok.add_column("labels", train_ds["label"])
    eval_tok = eval_tok.add_column("labels", eval_ds["label"])

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID
    )

    targs = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        learning_rate=args.learning_rate,
        warmup_steps=max(1, int(0.1 * args.epochs * args.train_size / args.batch_size)),
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=25,
        seed=args.seed,
        report_to=[],
        use_cpu=True,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    train_result = trainer.train()
    eval_result = trainer.evaluate()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    summary = {
        "task": "distilbert-sst2-finetune",
        "base_model": MODEL_NAME,
        "dataset": "stanfordnlp/sst2",
        "train_size": args.train_size,
        "eval_size_during_training": args.eval_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "seed": args.seed,
        "train_loss": float(train_result.training_loss),
        "train_runtime_seconds": float(train_result.metrics.get("train_runtime", 0.0)),
        "eval_accuracy_during_training": float(eval_result.get("eval_accuracy", 0.0)),
        "eval_f1_during_training": float(eval_result.get("eval_f1", 0.0)),
        "eval_loss_during_training": float(eval_result.get("eval_loss", 0.0)),
        "wall_time_seconds": round(time.time() - start, 1),
        "device": "cpu",
    }
    out = ROOT / "results" / "training_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved model to {args.output_dir}")
    print(f"Saved summary to {out}")


if __name__ == "__main__":
    main()
