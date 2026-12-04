# LLM Fine-Tune Showcase

A small, fully reproducible fine-tuning showcase that actually ran, on
CPU, with no invented numbers. Two parts:

1. **Full fine-tune (the real result):** DistilBERT fine-tuned on a subset
   of SST-2 for binary sentiment classification, evaluated on the full
   held-out SST-2 validation split.
2. **LoRA smoke run (pipeline proof, not a quality result):** a peft LoRA
   adapter trained for 10 steps on distilgpt2, plus a LoRA / QLoRA
   explainer in [docs/LORA.md](docs/LORA.md).

## Headline results (from the actual runs)

Fine-tuned model, evaluated by `src/evaluate.py` on all 872 examples of
the SST-2 validation split (never used for training):

| Metric | Value |
|---|---|
| Accuracy | 0.8635 |
| F1 (binary, positive class) | 0.8716 |
| Precision (macro) | 0.8668 |
| Recall (macro) | 0.8627 |
| Examples | 872 |

Per class:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.8972 | 0.8154 | 0.8543 | 428 |
| positive | 0.8364 | 0.9099 | 0.8716 | 444 |

Confusion matrix (rows = true label, columns = predicted label,
order: negative, positive): `[[349, 79], [40, 404]]`

Training run (`src/train.py`, see `results/training_summary.json`):

| Setting | Value |
|---|---|
| Base model | distilbert-base-uncased |
| Training examples | 2,500 (SST-2 train, shuffled, seed 42) |
| Epochs | 2 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Max sequence length | 64 |
| Final train loss (average) | 0.3468 |
| Training runtime | 834.2 s |
| Accuracy on 500 validation examples during training | 0.8600 |
| F1 on 500 validation examples during training | 0.8708 |

Machine-readable results: `results/training_summary.json`,
`results/eval_results.json`, `results/lora_smoke_results.json`,
`results/inference_samples.txt`. The README numbers above are copied
from those files and are checked against them by the test suite.

## Inference samples (actual output)

```
positive  0.9844  An instant classic, funny and moving from start to finish.
negative  0.9706  A tedious, predictable mess that wastes its talented cast.
positive  0.9844  The performances are superb and the story kept me hooked.
negative  0.9563  I fell asleep twice, it is that boring.
```

## LoRA smoke run (honest scope)

`src/lora_train.py` ran 10 training steps on distilgpt2 with a LoRA
adapter (r = 4, alpha = 8, target module `c_attn`) on a tiny 32-example
in-code corpus. Recorded in `results/lora_smoke_results.json`:

- Trainable parameters: 73,728 of 81,986,304 total (0.0899 percent)
- Loss, first logged step: 4.3955; last logged step: 4.4778;
  average train loss: 4.5441 (10 steps is far too few for the loss to
  mean anything - this run proves the pipeline, not model quality)
- Adapter saved and reloaded successfully: yes
- Wall time: 88.5 s (most of it model download and load)

This is a smoke test only. No full LoRA fine-tune and no QLoRA run were
performed; QLoRA needs a GPU and bitsandbytes in practice. See
[docs/LORA.md](docs/LORA.md).

## Dataset and compute notes

- Dataset: SST-2 via Hugging Face `stanfordnlp/sst2`. Training used a
  2,500-example subset of the 67,349-example train split. SST-2 test
  labels are not public, so the 872-example validation split is the
  held-out set. During training, per-epoch evaluation used the first
  500 validation examples; final evaluation used all 872.
- Compute: CPU only, no GPU. The build machine had about 6 GB of RAM
  available to this work and roughly 1.5 shared CPUs, so the subset,
  batch size, and max length were kept small deliberately. Training
  took 834.2 s of Trainer runtime (875.7 s wall including load and
  tokenization); full evaluation took 89.2 s.
- Environment: Python 3.12 in a dedicated virtualenv, torch 2.15.0+cpu,
  transformers 5.26.0, datasets 5.2.0, peft 0.22.0. See
  `requirements.txt` for the pinned set actually used.
- Model artefacts (about 268 MB for the fine-tuned model) are not
  committed; they are gitignored under `outputs/`. Re-running the
  commands below recreates them.

## Reproduce

```bash
python3 -m venv ~/workspace/ml-showcase-venv
~/workspace/ml-showcase-venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
~/workspace/ml-showcase-venv/bin/pip install -r requirements.txt

cd ~/workspace/llm-finetune-showcase
~/workspace/ml-showcase-venv/bin/python src/train.py        # about 15 min on this CPU
~/workspace/ml-showcase-venv/bin/python src/evaluate.py     # full held-out evaluation
~/workspace/ml-showcase-venv/bin/python src/inference.py     # sample sentences
~/workspace/ml-showcase-venv/bin/python src/lora_train.py   # LoRA smoke run, 10 steps
~/workspace/ml-showcase-venv/bin/python -m unittest discover -s tests -v
```

Exact results will vary slightly with hardware and library patch
versions; the structure and magnitude should match.

## Layout

- `src/train.py` - DistilBERT fine-tuning on the SST-2 subset
- `src/evaluate.py` - held-out evaluation, writes `results/eval_results.json`
- `src/inference.py` - sentiment inference CLI
- `src/lora_train.py` - LoRA smoke run on distilgpt2 with peft
- `docs/LORA.md` - LoRA and QLoRA explainer
- `results/` - machine-readable results from the actual runs
- `tests/test_project.py` - consistency tests (unittest, no extra deps)
- `MODEL_CARD.md` - model card for the fine-tuned model
- `BUILD_REPORT.md` - build log: commands, failures, verification

## License

MIT, see `LICENSE`. Dataset and base models carry their own licenses:
SST-2 and DistilBERT are Apache-2.0; distilgpt2 follows the GPT-2 model
license terms from its model card.
