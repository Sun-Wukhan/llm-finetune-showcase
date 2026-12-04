"""Evaluate the fine-tuned model on the full SST-2 validation split.

SST-2 test labels are not public, so the validation split (872 examples)
is the held-out set. It was not used for training. During training only
the first 500 validation examples were used for per-epoch evaluation;
this script scores all 872 and writes results/eval_results.json.

Usage:
    python src/evaluate.py [--model-dir outputs/distilbert-sst2]
"""
import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(ROOT / "outputs" / "distilbert-sst2"))
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    model.eval()

    ds = load_dataset("stanfordnlp/sst2")["validation"]
    sentences = ds["sentence"]
    labels = ds["label"]

    preds = []
    with torch.no_grad():
        for i in range(0, len(sentences), args.batch_size):
            batch = sentences[i : i + args.batch_size]
            enc = tokenizer(batch, truncation=True, max_length=64, padding=True, return_tensors="pt")
            logits = model(**enc).logits
            preds.extend(torch.argmax(logits, dim=-1).tolist())

    report = classification_report(labels, preds, target_names=["negative", "positive"], output_dict=True)
    results = {
        "model_dir": str(args.model_dir),
        "held_out_split": "stanfordnlp/sst2 validation (full, not used for training)",
        "n_examples": len(labels),
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_binary": float(f1_score(labels, preds, average="binary")),
        "precision_macro": float(report["macro avg"]["precision"]),
        "recall_macro": float(report["macro avg"]["recall"]),
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in ["negative", "positive"]
        },
        "confusion_matrix": confusion_matrix(labels, preds).tolist(),
        "confusion_matrix_labels": ["negative", "positive"],
        "eval_wall_time_seconds": round(time.time() - start, 1),
        "device": "cpu",
    }
    out = ROOT / "results" / "eval_results.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
