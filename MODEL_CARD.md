# Model Card: DistilBERT fine-tuned on SST-2 (subset)

## Model details

- Base model: distilbert-base-uncased (66M parameters, DistilBERT)
- Task: binary sentiment classification (negative / positive)
- Fine-tuning: full fine-tune, all parameters, Hugging Face Trainer
- Artefact: created locally under `outputs/distilbert-sst2/`
  (gitignored, about 268 MB, not distributed with this repo)

## Training data

- SST-2 (`stanfordnlp/sst2` on Hugging Face), train split subset of
  2,500 examples, shuffled with seed 42.
- No validation or test examples were used for training.

## Training configuration

- Epochs: 2; batch size: 16; learning rate: 2e-5; warmup steps: 31
  (10 percent of total steps); weight decay: 0.01; max length: 64;
  seed: 42; CPU only.
- Final average train loss: 0.3468. Trainer runtime: 834.2 s.

## Evaluation

Held-out set: full SST-2 validation split, 872 examples, scored by
`src/evaluate.py` after training. Source: `results/eval_results.json`.

| Metric | Value |
|---|---|
| Accuracy | 0.8635 |
| F1 (binary) | 0.8716 |
| Precision (macro) | 0.8668 |
| Recall (macro) | 0.8627 |
| Negative: precision / recall / F1 | 0.8972 / 0.8154 / 0.8543 (support 428) |
| Positive: precision / recall / F1 | 0.8364 / 0.9099 / 0.8716 (support 444) |
| Confusion matrix [[TN, FP], [FN, TP]] | [[349, 79], [40, 404]] |

## Intended use and limitations

- Intended: demonstrating an end-to-end fine-tune, evaluation, and
  inference pipeline on short English movie-review style text.
- Limitations: trained on only 2,500 examples for 2 epochs on CPU, so
  accuracy sits below a fully trained SST-2 model. SST-2 sentences are
  short movie-review fragments; expect degraded behaviour on longer
  documents, other domains, sarcasm, and non-English text. The model
  outputs a sentiment label and a softmax confidence, not a calibrated
  probability.
- The model was not evaluated for bias or fairness; do not use it for
  decisions about people.

## LoRA companion artefact

`src/lora_train.py` also produced a LoRA adapter for distilgpt2 under
`outputs/lora-distilgpt2/` (73,728 trainable parameters, r = 4). That
was a 10-step smoke test on a 32-example toy corpus. It is not a usable
language model adaptation and carries no quality claims.
