# LoRA and QLoRA, explained

## The problem LoRA solves

Full fine-tuning updates every weight in a model. For a 7B parameter model
in fp32 with an Adam optimizer, that means the weights, gradients, and two
optimizer moments together need roughly 16 bytes per parameter, about
112 GB, before activations. Most of that cost buys very little: for a
specific downstream task, the useful change to a weight matrix is usually
low rank, meaning it can be approximated well by a much smaller matrix.

## How LoRA works

LoRA (Low-Rank Adaptation, Hu et al. 2021) freezes the original weights W
and learns a small additive update:

    W' = W + (alpha / r) * B @ A

- A is a random Gaussian matrix of shape (r, in_features).
- B is a zero-initialised matrix of shape (out_features, r).
- r is the rank, typically 4, 8, 16, or 32. It is the main capacity knob.
- alpha is a scaling constant; the effective scale is alpha / r.
- Because B starts at zero, training starts exactly at the base model.

Only A and B are trained. For a 4096 x 4096 weight matrix with r = 8, that
is 4096*8 + 8*4096 = 65,536 trainable parameters instead of 16.7 million,
a 256x reduction for that matrix. At inference the adapter can be merged
into W (no extra latency) or kept separate (one base model, many small
adapters, swapped per task). Adapters are typically a few MB to a few tens
of MB, versus a full model copy per task.

In this repo `src/lora_train.py` applies LoRA with peft to the `c_attn`
projection of distilgpt2, with r = 4 and alpha = 8. The script
prints the exact trainable parameter count and percentage for that run;
see `results/lora_smoke_results.json` for the recorded numbers.

## QLoRA

QLoRA (Dettmers et al. 2023) keeps the LoRA idea and quantizes the frozen
base weights to 4-bit (NF4, NormalFloat4) with double quantization of the
quantization constants, plus paged optimizers to survive memory spikes.
The adapter itself is still trained in higher precision. The practical
effect: a 65B model was fine-tuned on a single 48 GB GPU in the original
paper, where full fine-tuning would need well over a terabyte. The cost
is some quantization error in the frozen base, which the adapter partly
compensates for, and slower matmuls from dequantization.

QLoRA needs a GPU and the bitsandbytes library in practice. It does not
run meaningfully on the CPU-only box this showcase was built on, so this
repo does not claim a QLoRA run. The LoRA smoke run is the CPU-feasible
demonstration; QLoRA is documented here only.

## Full fine-tuning vs LoRA vs QLoRA

| | Full FT | LoRA | QLoRA |
|---|---|---|---|
| Trainable params | 100% | about 0.1 to 1% | about 0.1 to 1% |
| Base weights | updated, fp16/fp32 | frozen, fp16/fp32 | frozen, 4-bit NF4 |
| Optimizer memory | full | adapter only | adapter only, paged |
| Artefact per task | full model copy | small adapter | small adapter |
| Inference latency after merge | baseline | baseline (merged) | baseline (merged) |
| Typical hardware for 7B | multiple large GPUs | one 24 GB GPU | one 24 GB GPU, tighter |
| Risk | catastrophic forgetting | underfits if r too small | quantization error, needs GPU |

## When to use which

- Use full fine-tuning (as in the DistilBERT run in this repo) when the
  model is small, you have the compute, and you want maximum task fit.
- Use LoRA when the base model is large, tasks multiply, or you want to
  keep one shared base model and swap small adapters.
- Use QLoRA when GPU memory, not time, is the binding constraint.

## Honest scope of the LoRA code here

`src/lora_train.py` is a smoke test: a tiny model, a tiny in-code corpus,
and a handful of steps. It proves adapter injection, training, saving,
and reloading work on CPU. It does not produce a useful adapted model,
and no quality claim is made for it. A real LoRA run would use a base
model of at least a few hundred million parameters, thousands to millions
of examples, and a GPU, and would be judged on a held-out task metric
exactly like the DistilBERT run in this repo.
