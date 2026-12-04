# Build Report

Status: complete. All deliverables built and verified locally.
Nothing was pushed to GitHub. Local git repository only.

## Environment

- Virtualenv used: `~/workspace/ml-showcase-venv` (created fresh for
  this build; no collision with another agent, no fallback venv needed)
- Python 3.12.3, CPU only, no GPU
- Key packages (actual): torch 2.15.0+cpu, transformers 5.26.0,
  datasets 5.2.0, peft 0.22.0, accelerate 1.16.0, scikit-learn 1.9.1,
  numpy 2.5.5

## Exact commands run

```bash
python3 -m venv ~/workspace/ml-showcase-venv
~/workspace/ml-showcase-venv/bin/pip install --upgrade pip
~/workspace/ml-showcase-venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
~/workspace/ml-showcase-venv/bin/pip install "transformers>=4.44" "datasets>=2.20" "peft>=0.12" "accelerate>=0.33" scikit-learn numpy

cd ~/workspace/llm-finetune-showcase
~/workspace/ml-showcase-venv/bin/python src/train.py
~/workspace/ml-showcase-venv/bin/python src/evaluate.py
~/workspace/ml-showcase-venv/bin/python src/inference.py
~/workspace/ml-showcase-venv/bin/python src/inference.py "The sequel is a joyful triumph" "Painfully unfunny and far too long"
~/workspace/ml-showcase-venv/bin/python src/lora_train.py --max-steps 10
~/workspace/ml-showcase-venv/bin/python -m unittest discover -s tests -v
```

## Real metrics (copied from results files, not estimated)

DistilBERT fine-tune, `results/training_summary.json`:

- Train: 2,500 examples, 2 epochs, batch 16, lr 2e-5, max length 64
- Final average train loss: 0.3468
- Trainer runtime: 834.2 s; wall time: 875.7 s
- During-training evaluation (500 validation examples): accuracy
  0.8600, F1 0.8708, eval loss 0.3513

Held-out evaluation, `results/eval_results.json` (full SST-2
validation split, 872 examples, not used for training):

- Accuracy: 0.8635
- F1 (binary): 0.8716
- Precision (macro): 0.8668; recall (macro): 0.8627
- Negative: precision 0.8972, recall 0.8154, F1 0.8543, support 428
- Positive: precision 0.8364, recall 0.9099, F1 0.8716, support 444
- Confusion matrix: [[349, 79], [40, 404]]
- Evaluation wall time: 89.2 s

Inference, `results/inference_samples.txt`: all 4 built-in sample
sentences classified correctly with confidences 0.9563 to 0.9844.
Two extra ad hoc sentences were also classified correctly
(positive 0.9839, negative 0.9719).

## LoRA: smoke test vs full run - honest distinction

- FULL LoRA fine-tune: not done.
- QLoRA run: not done (needs GPU and bitsandbytes in practice).
- SMOKE TEST DONE: `src/lora_train.py`, distilgpt2, LoRA r = 4,
  alpha = 8, target `c_attn`, 32-example toy corpus, 10 steps.
  Results in `results/lora_smoke_results.json`: 73,728 trainable
  parameters of 81,986,304 total (0.0899 percent); loss first logged
  4.3955, last logged 4.4778, average 4.5441; adapter saved and
  reloaded successfully; wall time 88.5 s. No quality claim is made
  for this adapter.

## Failures and fallbacks

1. First training attempt failed immediately: transformers 5.26
   removed the `warmup_ratio` argument from TrainingArguments.
   Fixed by computing `warmup_steps` (31) in `src/train.py`.
2. The relaunched training process was killed by a runtime restart
   of this machine at roughly step 230 of 314, before any model was
   saved (log was in /tmp and was lost). Training was rerun from
   scratch with the log kept under `outputs/`; the rerun completed
   and produced every metric above. No partial results were used.
3. First LoRA smoke draft used sshleifer/tiny-gpt2. It ran, but that
   model's hidden size is 2, so the adapter had only 64 trainable
   parameters - a meaningless demonstration. Switched the base model
   to distilgpt2 and reran; the recorded LoRA numbers are from the
   distilgpt2 run.

## Verification performed

- Tests: `python -m unittest discover -s tests -v` - 3 tests ran,
  all passed (result-file consistency including confusion matrix
  summing to 872 and implying the reported accuracy; training summary
  shape; live inference returning valid labels and confidences).
- README and MODEL_CARD numbers were checked against
  `results/training_summary.json`, `results/eval_results.json`, and
  `results/lora_smoke_results.json`.
- Inference was run locally on the built-in samples and on two ad hoc
  sentences; output saved to `results/inference_samples.txt`.
- Em dash check: grep for the U+2014 character across all repo text
  files returned no matches.
- Git: repository initialised locally, model artefacts and datasets
  gitignored (`outputs/` is ignored, the fine-tuned model is about
  268 MB and is not committed). No remote configured, nothing pushed.

## File inventory

- `README.md` - overview, real results, reproduce steps
- `MODEL_CARD.md` - model card for the fine-tuned model
- `BUILD_REPORT.md` - this file
- `LICENSE` - MIT
- `requirements.txt` - pinned versions actually used
- `.gitignore` - artefacts, datasets, caches
- `src/train.py` - DistilBERT fine-tuning
- `src/evaluate.py` - held-out evaluation
- `src/inference.py` - inference CLI and SentimentClassifier
- `src/lora_train.py` - LoRA smoke run (peft, distilgpt2)
- `docs/LORA.md` - LoRA and QLoRA explainer
- `tests/test_project.py` - 3 unittest tests
- `results/training_summary.json` - training run record
- `results/eval_results.json` - held-out metrics record
- `results/lora_smoke_results.json` - LoRA smoke run record
- `results/inference_samples.txt` - actual inference output
- `outputs/` (gitignored) - fine-tuned model, LoRA adapter, run logs
