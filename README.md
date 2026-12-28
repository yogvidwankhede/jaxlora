# jaxlora

LoRA fine-tuning of DistilBERT written from scratch in JAX, checked against PyTorch, with an ablation on SST-2
that can be rerun with one command.

[![ci](https://github.com/yogvidwankhede/jaxlora/actions/workflows/ci.yml/badge.svg)](https://github.com/yogvidwankhede/jaxlora/actions/workflows/ci.yml)
· [Technical report](docs/report.md) · [Research guide](docs/RESEARCH.md)

## Results
On all 67,349 SST-2 training rows (one epoch, 3 seeds, scored on the 872 validation sentences), LoRA gets within
0.8 to 2.9 points of full fine-tuning while training at most 1.8% as many parameters. Training the classification
head alone is 7.1 points behind.

![Accuracy of each method minus full fine-tuning, with 95% intervals](docs/ablation.svg)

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

Intervals are paired bootstrap intervals over the validation sentences. They do not cover seed or learning-rate
choice and are not corrected for multiple comparisons.

## With less data
On 1,000 training rows LoRA scored above full fine-tuning; on 4,000 and 16,000 it scored below. Every run takes
about 2,000 steps, with the rate chosen on a dev split for each method and size. The 1,000-row lead is small
against its interval, and nothing here uses dropout or early stopping ([report 4.7](docs/report.md#47-less-data)).

<!-- efficiency:begin -->
| training rows | epochs | LoRA rate | LoRA accuracy, mean (min to max) | full rate | full accuracy, mean (min to max) | LoRA minus full, points (95% CI) |
|---:|---:|---:|---|---:|---|---|
| 1,000 | 64 | 0.00025 | 0.8448 (0.8394 to 0.8509) | 2e-05 | 0.8295 (0.8165 to 0.8417) | +1.5 (+0.2 to +2.9) |
| 4,000 | 16 | 0.001 | 0.8551 (0.8544 to 0.8555) | 5e-05 | 0.8727 (0.8693 to 0.8761) | -1.8 (-3.0 to -0.5) |
| 16,000 | 4 | 0.001 | 0.8723 (0.8589 to 0.8830) | 5e-05 | 0.8872 (0.8842 to 0.8888) | -1.5 (-2.7 to -0.3) |
<!-- efficiency:end -->

Also tried: training only the biases (BitFit) came within 0.3 points of rank-8 LoRA, unresolved, with about a
third as many trainable parameters ([report 4.5](docs/report.md#45-bitfit)).

## Negative results
- **LoRA did not match full fine-tuning.** Seven of the eight configurations are clearly behind. For rank 64 the
  interval includes zero, so the difference is unresolved, not absent.
- **Rank and target modules changed little.** Ranks 1 and 4 trail rank 8 by about a point. Among ranks 8 to 64
  and among target sets there is no clear order, and the order of the ranks depends on the learning rate.
- **The learning rate has a cliff that moves with rank.** At a shared rate, rank 1 predicts a single class. Each
  configuration was therefore tuned on a dev split ([report 4.4](docs/report.md#44-learning-rate-is-part-of-the-parameterisation)).
- **rsLoRA did not remove the per-rank learning rate.** Its best rate still moved fourfold across ranks 4 to 64,
  and at rank 64 it was 1.6 points behind plain LoRA ([report 4.6](docs/report.md#46-rslora-did-not-remove-the-per-rank-learning-rate)).
- **The dev split's rate is not clearly the best one.** Over 8 seeds, half the chosen rate averaged 0.4 points
  higher for rank-8 LoRA, with an interval that includes zero ([report 4.8](docs/report.md#48-how-unstable-is-the-chosen-rate)).
- **One PyTorch comparison disagrees.** LoRA on the full data at a 2e-3 rate differed on 42 of 872 sentences.
  JAX started one part in a million away differs from itself on 41, so that run is sensitive to rounding. The
  other comparisons made identical predictions: 5 seeds on 2,000 examples, and full fine-tuning and LoRA at 5e-4
  on the full data ([report 4.1](docs/report.md#41-agreement-with-pytorch)).
- **JAX is not always faster** (next section).

## Speed
Training-step time on an Apple M4 Max CPU. JAX is faster for LoRA at batch 32, level at batch 8, and slower for
LoRA at batch 128 and for full fine-tuning. A desktop machine, not an isolated benchmark host, and the ordering
does not carry over: a short check on a GitHub runner had JAX slower in every row
([method and caveats](docs/report.md#6-performance)).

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

## How it fits together
```mermaid
flowchart LR
    cfg["configs/*.toml"] --> run["runner.fit"]
    hf["DistilBERT weights<br/>SST-2"] --> run
    run --- m["model.py<br/>encoder + adapters"]
    run --- t["train.py<br/>optimiser, step"]
    run --- c["checkpoint.py<br/>atomic resume"]
    run --> res["results/*.json<br/>predictions per run"]
    res --> rep["report.py"]
    rep --> docs["tables and figure"]
    ref["torch_ref.py<br/>PyTorch reference"] -. parity .- run
    sh["sharding.py<br/>jax.sharding"] -. same step .- t
```

## Quick start
Python 3.12 for the pinned versions (3.11 also works without them).

```bash
git clone https://github.com/yogvidwankhede/jaxlora && cd jaxlora
python3.12 -m venv .venv && . .venv/bin/activate
pip install -c requirements-lock.txt -e ".[dev]"
python -m unittest discover -s tests -t .     # no downloads
jaxlora compare full head                     # from the committed predictions
```

To rerun the experiments (downloads DistilBERT and SST-2 the first time):

```bash
./reproduce.sh --smoke     # whole pipeline on 320 rows; 12 to 22 minutes on a GitHub runner
./reproduce.sh             # about 3 hours of compute on an M4 Max, into reproduced/
./reproduce.sh followup    # the follow-up runs, about 2 more hours
```

A run is a TOML file. Unknown or mistyped keys are errors.

```toml
name = "my-run"
seed = 0
[model]
method = "lora"              # "lora", "full", "head" or "bitfit"
rank = 8
targets = ["q_lin", "v_lin"] # also k_lin, out_lin, lin1, lin2
scaling = "lora"             # or "rslora"
[train]
learning_rate = 1e-3
checkpoint_every = 250
```

Save it as `my-run.toml`, then `jaxlora sweep my-run.toml --out results/mine`.

## Layout
| path | what it is |
|---|---|
| `jaxlora/model.py` | encoder, adapters, the method registry |
| `jaxlora/train.py` | optimiser, schedule, step |
| `jaxlora/checkpoint.py` | atomic, validated checkpoints; resume is bit-identical after a kill |
| `jaxlora/sharding.py` | data and tensor parallelism with `jax.sharding` |
| `jaxlora/torch_ref.py` | the PyTorch reference |
| `jaxlora/report.py` | every table and the figure, generated from `results/` |
| `configs/`, `results/` | every experiment run and its raw output |
| `configs/followup/`, `results/followup/` | experiments run after the ablation, with their rate grids |

## Tests
`ruff check . && mypy && python -m unittest discover -s tests -t .`

The tests use a tiny random DistilBERT. They cover parity with PyTorch for every target set and method, resume
after `SIGKILL`, sharded against single-device training on 8 **simulated** devices, and that the tables, figure
and committed rates match the result files.

## Limits
One dataset, one small encoder, 872 evaluation sentences, mostly three seeds, one epoch in the main ablation, no
dropout, CPU only. Learning
rates were chosen with one seed on a dev split that shares phrases with the training rows. Sharding is checked
for correctness on simulated devices; no multi-device speed is claimed. Nothing here is a new method.

## Licence and data
The code and documents here are under the [Apache License 2.0](LICENSE). [CITATION.cff](CITATION.cff) says how to
cite them. The licence does not cover the model or the data, neither of which is included in this repository:

- **Model:** [`distilbert-base-uncased`](https://huggingface.co/distilbert/distilbert-base-uncased) is downloaded
  from Hugging Face, which lists it as Apache-2.0.
- **Data:** SST-2 is downloaded through [`nyu-mll/glue`](https://huggingface.co/datasets/nyu-mll/glue). The GLUE
  card refers users to the original licence of each dataset, and the
  [`stanfordnlp/sst2`](https://huggingface.co/datasets/stanfordnlp/sst2) card lists SST-2's licence as unknown. Its
  sentences come from movie reviews on Rotten Tomatoes. Check the terms for your own use.
- **In the result files:** run records under `results/` hold the gold label and the predicted label of each
  evaluation example as digits, and no sentence text.
