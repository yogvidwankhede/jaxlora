# jaxlora

[![ci](https://github.com/yogvidwankhede/jaxlora/actions/workflows/ci.yml/badge.svg)](https://github.com/yogvidwankhede/jaxlora/actions/workflows/ci.yml)

LoRA fine-tuning of DistilBERT in JAX. The encoder is written from scratch, adapters can go on any of its
linear layers, training resumes bit for bit after a kill, and the results are checked against PyTorch.
[Technical report](docs/report.md).

## Findings
- **Matches PyTorch.** Identical predictions on 872 sentences in 5 of 5 seeds (2,000 training examples), and on
  all 67,349 rows for full fine-tuning and for LoRA at a 5e-4 learning rate. LoRA at 2e-3 differed on 42
  sentences, but JAX started one part in a million away differs from itself on 41: that run is sensitive to
  rounding ([details](docs/report.md#41-agreement-with-pytorch)).
- **LoRA recovers most, not all, of full fine-tuning.** Head only 83.5%, LoRA 87.7% to 89.7%, full 90.6%.
- **Rank and target modules change little.** Ranks 1 and 4 trail rank 8 by about a point; no clear order among
  ranks 8 to 64 or among target sets.
- **The learning rate has a cliff that moves with rank.** At a shared rate, rank 1 predicts one class.

## Results on SST-2
All 67,349 training rows, one epoch, 872 validation sentences, three seeds. The other runs and settings are in the [report](docs/report.md).

<!-- results:begin -->
| run | trainable parameters | seeds | accuracy, mean | min to max | minus `full`, points (95% CI) |
|---|---:|---:|---:|---|---|
| `full` | 66,364,418 | 3 | 0.9056 | 0.9025 to 0.9106 | reference |
| `lora-qv-r64` | 1,181,186 | 3 | 0.8972 | 0.8945 to 0.9025 | -0.8 (-2.0 to +0.3) |
| `lora-ffn-r8` | 370,178 | 3 | 0.8941 | 0.8899 to 0.9014 | -1.1 (-2.2 to -0.2) |
| `lora-attn-r8` | 296,450 | 3 | 0.8926 | 0.8876 to 0.8956 | -1.3 (-2.5 to -0.2) |
| `lora-all-r8` | 665,090 | 3 | 0.8922 | 0.8819 to 0.9025 | -1.3 (-2.4 to -0.3) |
| `lora-qv-r8` | 148,994 | 3 | 0.8891 | 0.8773 to 0.8956 | -1.6 (-2.9 to -0.4) |
| `lora-qv-r16` | 296,450 | 3 | 0.8865 | 0.8807 to 0.8968 | -1.9 (-3.2 to -0.7) |
| `lora-qv-r4` | 75,266 | 3 | 0.8807 | 0.8761 to 0.8830 | -2.5 (-3.8 to -1.2) |
| `lora-qv-r1` | 19,970 | 3 | 0.8769 | 0.8750 to 0.8784 | -2.9 (-4.4 to -1.4) |
| `head` | 1,538 | 3 | 0.8349 | 0.8337 to 0.8360 | -7.1 (-9.1 to -5.0) |
| always the majority class | 0 | - | 0.5092 | - | - |
<!-- results:end -->

## Speed
Training-step throughput on an Apple M4 Max CPU, from `results/bench.json`
([method and caveats](docs/report.md#6-performance)). JAX is faster for LoRA at batch 32, and slower for LoRA
at batch 128 and for full fine-tuning.

<!-- bench:begin -->
| method | batch x length | JAX compile, s | JAX step, ms | PyTorch step, ms | JAX train, ex/s | PyTorch train, ex/s | JAX inference, ex/s |
|---|---|---:|---:|---:|---:|---:|---:|
| lora | 32 x 16 | 0.35 | 48.85 | 53.11 | 655 | 603 | 1417 |
| lora | 32 x 32 | 0.28 | 80.12 | 91.3 | 399 | 351 | 838 |
| lora | 32 x 64 | 0.27 | 147.84 | 165.73 | 216 | 193 | 450 |
| lora | 8 x 64 | 0.29 | 54.16 | 53.48 | 148 | 150 | 310 |
| lora | 128 x 64 | 0.36 | 691.73 | 632.92 | 185 | 202 | 496 |
| full | 32 x 64 | 0.41 | 352.15 | 269.21 | 91 | 119 | 456 |
| head | 32 x 64 | 0.12 | 69.97 | 67.82 | 457 | 472 | 458 |
<!-- bench:end -->

## Quick start

    pip install -e ".[dev]"
    jaxlora parity configs/parity.toml --out results/parity.json     # JAX against PyTorch, 2,000 examples
    jaxlora parity configs/parity_full.toml --out results/parity_full.json --control
    jaxlora sweep configs/ablation.toml --out results/runs           # the table above; skips finished runs
    jaxlora bench configs/bench.toml --out results/bench.json        # compile time and step time
    jaxlora report results --into README.md docs/report.md

A run is a TOML file; unknown or mistyped keys are errors.

    name = "my-run"
    seed = 0
    [model]
    method = "lora"              # "lora", "full" or "head"
    rank = 8
    targets = ["q_lin", "v_lin"] # also k_lin, out_lin, lin1, lin2
    [train]
    learning_rate = 1e-3
    checkpoint_every = 250

## Layout
| path | what it is |
|---|---|
| `jaxlora/model.py` | encoder, adapters, trainable trees |
| `jaxlora/train.py` | optimiser, schedule, step |
| `jaxlora/checkpoint.py` | atomic, validated checkpoints |
| `jaxlora/sharding.py` | data and tensor parallelism with `jax.sharding` |
| `jaxlora/torch_ref.py` | the PyTorch reference |
| `configs/`, `results/` | every experiment and its committed output |

## Tests
    python -m unittest discover -s tests -t .
    ruff check . && mypy

The tests use a tiny random DistilBERT and download nothing. They cover parity with PyTorch for every method and
target set, resume after `SIGKILL`, and sharded against single-device training on 8 **simulated** devices.

## Limits
One dataset, one small encoder, 872 evaluation sentences, three seeds, one epoch, no dropout, CPU only.
Sharding is checked for correctness on simulated devices; no multi-device speed is claimed. Nothing here is a new
method. See the [report](docs/report.md#7-limits).
