# Carrying the research on

How to reproduce what is here, where to extend it, and the questions it leaves open.

## Reproduce

    ./reproduce.sh --smoke     # two runs per config file on 320 rows, checks that everything runs (12 to 22 min on CI)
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
| `followup` | sections 4.5 to 4.8 of the report, final runs only | 113 min |

`followup` runs only when named. It uses the rates written in its configs; the dev grids that chose them took
another 100 minutes and are rerun with `jaxlora sweep`.

**What to expect.** Seeds fix initialisation and batch order. On the machine used here the full-data LoRA run at
2e-3 gave the same accuracy (0.8956) each time JAX repeated it. On another CPU, or with other library versions,
runs near the edge of stability can differ by dozens of predictions ([report 4.1](report.md#41-agreement-with-pytorch)).
Compare means over seeds, not single predictions.

The model and dataset revisions are not pinned in the configs. The results used `distilbert-base-uncased` at the
revision named in [report 2.1](report.md#21-model).

## Working with runs

Every run is a JSON record holding its full configuration, fingerprint, accuracy, labels and predictions. Runs
also keep the loss at every step, except those of the ablation, the stability reruns and the first rate grids, which
predate that.

    jaxlora sweep configs/followup/bitfit.toml --out results/mine      # finished runs are skipped
    jaxlora rates results/followup/bitfit                               # best dev rate per configuration
    jaxlora compare full lora-qv-r8                                     # paired difference with 95% interval
    jaxlora compare bitfit full --runs results/followup/bitfit_final --against results/runs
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

### 1. Why does the best rate still move with rank under rsLoRA?
[Report 4.6](report.md#46-rslora-did-not-remove-the-per-rank-learning-rate): the best dev rate spans a factor of 4
across ranks 4 to 64. Here `A` is drawn from N(0, (1/rank)^2), which also depends on rank and is not the
initialisation of Kalajdzievski ([arXiv:2312.03732](https://arxiv.org/abs/2312.03732)). Add an `init_std` option to
`model._init_lora`, then rerun `configs/followup/rslora.toml` with a rank-independent value.

*Answered if* the best rate then agrees across ranks, or still does not, over at least three seeds per point.

### 2. Which biases carry BitFit?
[Report 4.5](report.md#45-bitfit) finds BitFit (Ben Zaken et al.,
[arXiv:2106.10199](https://arxiv.org/abs/2106.10199)) level with rank-8 LoRA. Training the biases of only some
layers, or biases together with low-rank adapters, needs a new entry in `model.METHODS`.

### 3. Is LoRA's lead on 1,000 rows real?
[Report 4.7](report.md#47-less-data): +1.5 points with a lower bound near zero. It could come from full
fine-tuning overfitting without dropout or early stopping. Add dropout or a stopping rule to both methods, run
more seeds, and draw several different sets of 1,000 rows: here every seed trains on the same rows.

*Answered if* the lead stays clear of zero with regularisation and across subsets.

### 4. What makes a seed score low at the chosen rate?
[Report 4.8](report.md#48-how-unstable-is-the-chosen-rate): 3 of 8 seeds below 0.88 at 2e-3 and none at 1e-3,
with no divergence in the saved losses. Both framework comparisons and the perturbed run separated between steps
250 and 500, shortly after warm-up ends at step 210. Whether gradient clipping or a longer warm-up narrows the
spread is untested; clipping needs the change in the table above.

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
