"""Run sentiment inference with the fine-tuned DistilBERT model.

Usage:
    python src/inference.py "I loved this movie" "A dull, slow mess"
    python src/inference.py            # uses built-in sample sentences
"""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = str(ROOT / "outputs" / "distilbert-sst2")
SAMPLES = [
    "An instant classic, funny and moving from start to finish.",
    "A tedious, predictable mess that wastes its talented cast.",
    "The performances are superb and the story kept me hooked.",
    "I fell asleep twice, it is that boring.",
]


class SentimentClassifier:
    def __init__(self, model_dir=DEFAULT_MODEL):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()
        self.id2label = self.model.config.id2label

    def predict(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        enc = self.tokenizer(texts, truncation=True, max_length=64, padding=True, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(self.model(**enc).logits, dim=-1)
        out = []
        for text, p in zip(texts, probs.tolist()):
            idx = int(max(range(len(p)), key=lambda i: p[i]))
            out.append({"text": text, "label": self.id2label[idx], "confidence": round(float(p[idx]), 4)})
        return out


def main():
    texts = sys.argv[1:] or SAMPLES
    clf = SentimentClassifier()
    for r in clf.predict(texts):
        print(f"{r['label']:>8}  {r['confidence']:.4f}  {r['text']}")


if __name__ == "__main__":
    main()
