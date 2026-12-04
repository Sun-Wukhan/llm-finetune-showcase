"""LoRA smoke run: adapt a tiny causal LM with peft on CPU.

This is a SMOKE TEST, not a full LoRA fine-tune. It trains a LoRA adapter
(rank 4) on sshleifer/tiny-gpt2 for a small number of steps on a tiny
in-code corpus, purely to prove the LoRA pipeline runs end to end on CPU:
adapter injection, trainable-parameter count, loss going through the
optimizer, and adapter save/load. An earlier draft used
sshleifer/tiny-gpt2, whose hidden size is only 2, giving a meaningless
64 trainable adapter parameters; distilgpt2 (82M parameters) gives a
representative adapter size while still training fast on CPU. See
docs/LORA.md for the explainer and for what a real LoRA / QLoRA run
would need.

Usage:
    python src/lora_train.py [--max-steps 10]
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

ROOT = Path(__file__).resolve().parent.parent
BASE = "distilgpt2"

CORPUS = [
    "The cat sat on the mat and looked at the moon.",
    "A small robot learned to sort coloured blocks by size.",
    "Toronto in winter is cold, bright, and full of streetcars.",
    "The recipe calls for flour, water, yeast, and patience.",
    "She practised the piano every morning before school.",
    "The train crossed the bridge as the sun came up.",
    "Good tests catch bugs before users ever see them.",
    "The garden needs water, sunlight, and a little luck.",
] * 4  # 32 short examples


class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=32):
        self.rows = []
        for t in texts:
            enc = tokenizer(t, truncation=True, max_length=max_length)
            ids = enc["input_ids"]
            self.rows.append({"input_ids": ids, "labels": list(ids)})

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        n = maxlen - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * n)
        labels.append(b["labels"] + [-100] * n)
        attn.append([1] * len(b["input_ids"]) + [0] * n)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attn),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--output-dir", default=str(ROOT / "outputs" / "lora-distilgpt2"))
    args = ap.parse_args()

    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(BASE)
    total_before = sum(p.numel() for p in base_model.parameters())

    cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["c_attn"], task_type="CAUSAL_LM")
    model = get_peft_model(base_model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    model.print_trainable_parameters()

    ds = TextDataset(CORPUS, tokenizer)
    targs = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=4,
        learning_rate=5e-4,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds,
        data_collator=lambda b: collate(b, tokenizer.pad_token_id),
    )
    result = trainer.train()
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # Prove the adapter reloads.
    from peft import PeftModel

    reloaded_base = AutoModelForCausalLM.from_pretrained(BASE)
    reloaded = PeftModel.from_pretrained(reloaded_base, args.output_dir)
    reload_ok = reloaded is not None

    summary = {
        "run_type": "smoke test only - not a full LoRA fine-tune",
        "base_model": BASE,
        "lora_config": {"r": 4, "lora_alpha": 8, "target_modules": ["c_attn"]},
        "corpus_examples": len(CORPUS),
        "max_steps": args.max_steps,
        "total_params_before_lora": total_before,
        "total_params_with_adapter": total,
        "trainable_params": trainable,
        "trainable_percent": round(100.0 * trainable / total, 4),
        "loss_first_logged": losses[0] if losses else None,
        "loss_last_logged": losses[-1] if losses else None,
        "train_loss_average": float(result.training_loss),
        "adapter_saved_to": str(args.output_dir),
        "adapter_reload_ok": reload_ok,
        "wall_time_seconds": round(time.time() - start, 1),
        "device": "cpu",
    }
    out = ROOT / "results" / "lora_smoke_results.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
