# Carrying the research on

How to reproduce what is here, where to extend it, and the questions it leaves open.

## Reproduce

    ./reproduce.sh --smoke     # two runs per config file on 320 rows, checks that everything runs (20 min on CI)
    ./reproduce.sh             # everything, into reproduced/

The script makes `.venv-repro` with the versions in `requirements-lock.txt` (Python 3.12; set `PYTHON=` if the
interpreter has another name) and calls `jaxlora reproduce`. Stages can be chosen: `./reproduce.sh ablation`.
It never writes into `results/`. `reproduced/SUMMARY.md` sets each ablation run beside the committed one, with
the number of predictions that differ.

| stage | what it reruns | training time when committed (M4 Max CPU) |
|---|---|---|
| `lr` | both learning-rate grids | 35 min |
| `ablation` | 10 configurations, 3 seeds | 87 min |
| `stability` | half-rate reruns | 22 min |
| `parity` | JAX against PyTorch | 24 min |
| `bench` | compile and step time | about 5 min |

**What to expect.** Seeds fix initialisation and batch order. On the machine used here the full-data LoRA run at
2e-3 gave the same accuracy (0.8956) each time JAX repeated it. On another CPU, or with other library versions,
runs near the edge of stability can differ by dozens of predictions ([report 4.1](report.md#41-agreement-with-pytorch)).
Compare means over seeds, not single predictions.

The model and dataset revisions are not pinned in the configs. The results used `distilbert-base-uncased` at the
revision named in [report 2.1](report.md#21-model).

## Working with runs

Every run is a JSON record holding its full configuration, fingerprint, accuracy, labels and predictions. Runs
made from now on also keep the loss at every step; the committed ones predate that.

    jaxlora sweep configs/next/bitfit.toml --out results/next/bitfit    # finished runs are skipped
    jaxlora rates results/next/bitfit                                   # best dev rate per configuration
    jaxlora compare full lora-qv-r8                                     # paired difference with 95% interval
    jaxlora compare lora-qv-r8 full --runs results/next/mine --against results/runs
    jaxlora report results --into README.md docs/report.md --figure docs/ablation.svg

A sweep refuses to reuse a result whose configuration has changed. Add `--seed 0` to run one seed, and
`--lock some-directory` to take turns with other jobs on the machine; a killed job can leave that directory behind.

## Extension points

| to add | change | then |
|---|---|---|
| a method that trains a subset of the weights, or new extra weights | a function in `model.METHODS` | add a parity test like the BitFit one in `tests/test_extensions.py`; new extra weights also need `model.logits` and `torch_ref.py` |
| a different adapter (DoRA and the like) | the `adapter` branch inside `model.encode`, and the matching hook in `torch_ref.py` | parity test |
| a scaling rule | `config.SCALINGS` | nothing else |
| a classification task | `data_tasks.TASKS`, then `data.task` in a config | rerun the parity config on it |
| a config field | the dataclass in `config.py`, plus `ADDED_LATER` with its old behaviour as default | keeps committed fingerprints valid |
| a schedule or optimiser change (clipping, say) | `train.py` and `torch_ref.py` | parity test |

Only `sst2` is registered and tested as a task. A sentence-pair task goes through the same tokenizer call but has
not been run.

## Open questions

These are questions this repository does not answer. None has been checked against the literature for novelty
beyond the papers cited, so assume someone may have studied it.

### 1. Does rsLoRA scaling remove the per-rank learning rate?
Rank 1 needed a rate about 30 times lower than rank 8 (`results/lr`). Kalajdzievski
([arXiv:2312.03732](https://arxiv.org/abs/2312.03732)) argues for scaling by `alpha / sqrt(rank)` instead of
`alpha / rank`.

    jaxlora sweep configs/next/rslora.toml --out results/next/rslora   # 20 dev runs, about 15 min
    jaxlora rates results/next/rslora

*Answered if* the best rate varies much less across ranks 4 to 64 than in `results/lr`. Note that this
repository draws `A` from N(0, (1/rank)^2), which also depends on rank and is not the initialisation used in the
rsLoRA paper. Separating the two effects needs an `init_std` option in `model._init_lora`.

### 2. How close does BitFit come?
BitFit (Ben Zaken et al., [arXiv:2106.10199](https://arxiv.org/abs/2106.10199)) is implemented and passes the
parity test, but has not been run on SST-2 here.

    jaxlora sweep configs/next/bitfit.toml --out results/next/bitfit   # 4 dev runs, a few minutes
    jaxlora rates results/next/bitfit

Extend the grid if the best rate is at its end. Then copy `configs/ablation.toml`, keep one run with
`method = "bitfit"` and the chosen rate, and sweep it over three seeds.

### 3. Does the LoRA gap depend on how much data there is?

    jaxlora sweep configs/next/data_efficiency.toml --out results/next/data   # 18 runs, about 1 hour
    jaxlora compare lora-1000 full-1000 --runs results/next/data

*Answered if* the difference moves with size by more than its interval. The config reuses the full-data rates,
so tune per size before claiming an effect.

### 4. How often does the chosen rate give an unstable run?

    jaxlora sweep configs/next/instability.toml --out results/next/instability   # 10 runs, about 25 min

Compare the seed spread at 2e-3 and 1e-3, and plot the `losses` arrays. Both framework comparisons and the
perturbed run separated between steps 250 and 500, shortly after warm-up ends at step 210. Whether gradient
clipping or a longer warm-up removes this is untested; clipping needs the change in the table above.

### 5. Why is JAX slower on full fine-tuning?
31% slower per step than eager PyTorch (`results/bench.json`), and 9% slower for LoRA at batch 128. Profile with
`jax.profiler` and check the optimiser update separately from the backward pass. `jaxlora bench
configs/bench.toml --out bench.json` gives the before and after.

### 6. Can these accuracy differences be resolved at all?
872 validation sentences give intervals of about one point either side. Options: more seeds (cheap, narrows only
seed noise), a second task in `TASKS`, or a larger held-out set built from SST-2's training split with
overlapping phrases removed. The current dev split does not remove them.

### 7. Not attempted
Dropout during full fine-tuning; a larger encoder (needs a new model definition); sharding on real multi-device
hardware, where the current code has only been checked for correctness on simulated devices.

## Keeping the evidence good
- Choose rates and settings on the dev split, never on validation.
- Add the config first, commit its raw results, and generate tables with `jaxlora report`. `tests/test_results.py`
  fails if a shown table, a committed rate or a run record disagrees with the files.
- Label anything decided after seeing results, as the stability reruns are.
