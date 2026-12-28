# LoRA on DistilBERT in JAX: implementation, checks and an ablation on SST-2

See also the [research guide](RESEARCH.md): how to reproduce this, where to extend it and what is open.

## 1. Question and scope
Two questions. First, does a from-scratch JAX encoder with LoRA adapters train the same way as a PyTorch
reference? Second, on SST-2, how much do adapter rank and target modules matter, compared with training only
the classification head and with fine-tuning every weight?

This is a replication and engineering study. LoRA is due to Hu et al. (2021), DistilBERT to Sanh et al.
(2019) and sharding through GSPMD to Xu et al. (2021). Nothing here is claimed as new.

## 2. Method

### 2.1 Model
The encoder (`jaxlora/model.py`) is DistilBERT-base-uncased: 6 layers, width 768, 12 heads, about 66M
parameters, with weights loaded from the PyTorch checkpoint
(revision `12040accade4e8a0f71eabdb258fecc2e7e948be`). A linear head reads the first token.
A LoRA adapter adds `(alpha / rank) * x A^T B^T` to the output of a chosen linear layer, with `A` drawn
from N(0, (1/rank)^2), `B` zero and `alpha` fixed at 16, so every rank starts exactly at the pretrained model.

Three methods share one code path: `head` trains the classifier only, `lora` trains adapters and classifier,
`full` trains every weight and the classifier. A fourth method, `bitfit`, trains the biases and the classifier
(section 4.5).

Dropout is off everywhere. That makes the framework comparison exact and is a departure from the usual recipe,
most relevant to full fine-tuning.

### 2.2 Data
GLUE SST-2: 67,349 training rows (phrases and sentences) and 872 validation sentences. The test labels are
not public, so all reported accuracy is on validation. Tokens are cut at 64.

Batches are padded to 16, 32 or 64, whichever first fits, and rows are sorted by length inside windows of 50
shuffled batches. Masked positions do not change the output (`test_trimming_padding_does_not_change_the_output`).
Length grouping does change which examples share a batch, so it is off in the 2,000-example comparison.

### 2.3 Optimisation
AdamW, batch 32, weight decay 0.01 on matrices only, linear warm-up over 10% of steps and linear decay,
one epoch for the full-data runs. The learning rate of each configuration was chosen on a dev split (the last
4,000 training rows) after training on 16,000 other rows (`configs/lr.toml`, `configs/lr_lora.toml`), with each
grid extended until the best rate had a worse rate on both sides. The validation set chose nothing.
The dev split shares phrases with the training rows, so its scores are optimistic in absolute terms.

### 2.4 Statistics
Three seeds per configuration (initialisation and batch order). With 872 examples one example is 0.11 points,
so seed spread and a paired bootstrap over examples are both reported: per-example correctness is averaged over
seeds, and the difference from full fine-tuning is resampled 10,000 times. The intervals are not corrected for
multiple comparisons.

## 3. Checks

| claim | how it is tested |
|---|---|
| encoder matches PyTorch | `tests/test_model.py`, tiny random model, 1e-5 |
| training matches PyTorch for every method and target set | same file, ten steps, losses within 2e-5 |
| adapters start as a no-op | `B = 0`, all six targets |
| resume is bit-identical after `SIGKILL` | `tests/test_resume.py` |
| a failed save keeps the old checkpoint | same file, `os.replace` made to fail |
| sharded training matches one device | `tests/test_sharding.py`, 8 simulated devices |

## 4. Results
### 4.1 Agreement with PyTorch
Both frameworks start from the same adapter values, follow the same batch order and use the same learning rate at
every step. In the control, JAX runs against itself with every initial trainable value scaled by 1 + 1e-6.

<!-- parity:begin -->
| comparison | training rows | seeds | JAX accuracy | PyTorch accuracy | predictions that differ | largest loss gap | JAX against perturbed JAX: differ, gap |
|---|---:|---:|---:|---:|---:|---:|---|
| `parity-2k-lora` | 2,000 | 5 | 0.8580 | 0.8580 | 0 of 4,360 | 6.7e-06 | not run |
| `parity-full-data-lora` | 67,349 | 1 | 0.8956 | 0.8933 | 42 of 872 | 3.2e-01 | 41, 2.0e-01 |
| `parity-full-data-lora-lr5e-4` | 67,349 | 1 | 0.8945 | 0.8945 | 0 of 872 | 1.2e-02 | 1, 7.4e-03 |
| `parity-full-data-full` | 67,349 | 1 | 0.9037 | 0.9037 | 0 of 872 | 1.8e-03 | 0, 5.0e-04 |
<!-- parity:end -->

On 2,000 examples the two made the same prediction on every validation sentence in all five seeds. On the full
training split, full fine-tuning and LoRA at 5e-4 also gave identical predictions.

LoRA at the sweep's rate (2e-3) did not: 42 of 872 predictions differ. The per-step losses agree to within 2e-5
for the first 250 steps and have separated by step 500. JAX against perturbed JAX separates in the same window
and disagrees on 41 sentences, so this gap measures how sensitive that run is to rounding, not a difference in
the maths. A consequence worth stating: at that rate, a single run's prediction on a given sentence is not
reproducible across implementations, although accuracy moved by only 0.2 points.
`results/parity_full.json` holds the gap up to several step counts for each full-data comparison.

### 4.2 Ablation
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

![Accuracy minus full fine-tuning](ablation.svg)

### 4.3 What the table supports
- **Full fine-tuning is best.** Seven of the eight LoRA configurations have intervals entirely below it. Rank 64
  on `q_lin`/`v_lin` is 0.8 points behind with an interval that includes zero: unresolved, not equal.
- **Adapters matter far more than their shape.** The head-only baseline is 7 points behind full fine-tuning;
  every LoRA configuration, down to rank 1, recovers most of that gap.
- **Very low rank costs a little.** On `q_lin`/`v_lin`, ranks 1 and 4 average about 1 point below rank 8. Among
  ranks 8, 16 and 64 the order depends on the learning rate (4.4), so it is not resolved.
- **Target modules are not separated.** At rank 8, attention-only, feed-forward-only and all six targets are
  within 0.2 points of each other, and their seed ranges overlap that of `q_lin`/`v_lin`. Adapting more layers
  did not reliably help.

### 4.4 Learning rate is part of the parameterisation
The first grid (`results/lr`) found a cliff: rank 8 on `q_lin`/`v_lin` scored 0.8995 on dev at 2e-3 and collapsed
to 0.57 at 4e-3. Rank 1 predicted the majority class at every rate from 5e-4 to 4e-3 and trained normally at
2.5e-4 and below (best 6e-5). The likely reason is that with `alpha` fixed, the update to a layer's output per
optimiser step is larger at low rank: the scale is 16 at rank 1 and 2 at rank 8. A single shared learning rate
would have reported rank 1 as useless. Each configuration therefore got its own rate. How the `alpha / rank`
scale behaves across ranks has been studied by Kalajdzievski, who proposes `alpha / sqrt(rank)`; section 4.6
tries it.

Because a full-data run at 2e-3 is sensitive (4.1), ranks 8, 16 and 64 were repeated at 1e-3. This check was
added after the ablation and does not replace its rows. At the chosen rates rank 64 is highest of the three; at
half those rates rank 16 is.

<!-- stability:begin -->
| configuration | rate | accuracy, mean (min to max) | half rate | accuracy, mean (min to max) |
|---|---:|---|---:|---|
| `lora-qv-r16` | 0.002 | 0.8865 (0.8807 to 0.8968) | 0.001 | 0.8956 (0.8922 to 0.8979) |
| `lora-qv-r64` | 0.002 | 0.8972 (0.8945 to 0.9025) | 0.001 | 0.8926 (0.8911 to 0.8956) |
| `lora-qv-r8` | 0.002 | 0.8891 (0.8773 to 0.8956) | 0.001 | 0.8865 (0.8819 to 0.8922) |
<!-- stability:end -->

### 4.5 BitFit
Sections 4.5 to 4.8 were run after the ablation, from questions it raised. Their configs are in
`configs/followup/` and their records in `results/followup/`. Learning rates again come from the dev split with
one seed, and every best rate has a worse one on both sides. Differences are paired, as in 4.2.

<!-- followup:begin -->
| run | trainable parameters | seeds | accuracy, mean (min to max) | compared with | difference, points (95% CI) |
|---|---:|---:|---|---|---|
| `bitfit` | 52,994 | 3 | 0.8861 (0.8830 to 0.8899) | `full` | -1.9 (-3.4 to -0.5) |
| `bitfit` | 52,994 | 3 | 0.8861 (0.8830 to 0.8899) | `lora-qv-r8` | -0.3 (-1.6 to +1.0) |
| `bitfit` | 52,994 | 3 | 0.8861 (0.8830 to 0.8899) | `head` | +5.1 (+3.2 to +7.1) |
| `rslora-qv-r4` | 75,266 | 3 | 0.8804 (0.8727 to 0.8853) | `lora-qv-r4` | -0.0 (-1.0 to +1.0) |
| `rslora-qv-r8` | 148,994 | 3 | 0.8895 (0.8853 to 0.8933) | `lora-qv-r8` | +0.0 (-1.0 to +1.0) |
| `rslora-qv-r16` | 296,450 | 3 | 0.8857 (0.8819 to 0.8911) | `lora-qv-r16` | -0.1 (-1.1 to +1.0) |
| `rslora-qv-r64` | 1,181,186 | 3 | 0.8815 (0.8727 to 0.8933) | `lora-qv-r64` | -1.6 (-2.7 to -0.5) |
<!-- followup:end -->

Training only the biases (and the classifier) lands 0.3 points from rank-8 LoRA on `q_lin`/`v_lin` with about a
third of the trainable parameters. The interval includes zero, so these data do not separate the two. It is 1.9
points behind full fine-tuning and 5.1 ahead of the head alone.

### 4.6 rsLoRA did not remove the per-rank learning rate
<!-- rank-rates:begin -->
| rank | best rate, `alpha / rank` | best rate, `alpha / sqrt(rank)` |
|---:|---:|---:|
| 4 | 0.001 | 0.00025 |
| 8 | 0.002 | 0.0005 |
| 16 | 0.002 | 0.001 |
| 64 | 0.002 | 0.001 |
<!-- rank-rates:end -->

With `alpha / sqrt(rank)`, the dev split's best rate still moved with rank, by a factor of 4 between ranks 4 and
64, against a factor of 2 for `alpha / rank` over the same ranks. On the full data, rsLoRA matched LoRA at ranks
4, 8 and 16 and was 1.6 points behind at rank 64 (table in 4.5). This is one seed per grid point on grids spaced by
a factor of 2, and `A` is drawn with a standard deviation of 1/rank here, which also depends on rank and is not
the initialisation of the rsLoRA paper. It is not a test of that paper's claim.

### 4.7 Less data
Epochs grow as the training set shrinks, so every run takes about 2,000 steps. The rate was chosen on the dev
split separately for each method and size (`configs/followup/data_efficiency_lr_*.toml`).

<!-- efficiency:begin -->
| training rows | epochs | LoRA rate | LoRA accuracy, mean (min to max) | full rate | full accuracy, mean (min to max) | LoRA minus full, points (95% CI) |
|---:|---:|---:|---|---:|---|---|
| 1,000 | 64 | 0.00025 | 0.8448 (0.8394 to 0.8509) | 2e-05 | 0.8295 (0.8165 to 0.8417) | +1.5 (+0.2 to +2.9) |
| 4,000 | 16 | 0.001 | 0.8551 (0.8544 to 0.8555) | 5e-05 | 0.8727 (0.8693 to 0.8761) | -1.8 (-3.0 to -0.5) |
| 16,000 | 4 | 0.001 | 0.8723 (0.8589 to 0.8830) | 5e-05 | 0.8872 (0.8842 to 0.8888) | -1.5 (-2.7 to -0.3) |
<!-- efficiency:end -->

The difference changes sign: LoRA is 1.5 points ahead of full fine-tuning on 1,000 rows and behind it on 4,000
and 16,000. The interval at 1,000 rows does not overlap the other two. Two cautions. The lower end of the 1,000-row
interval is close to zero, and the interval leaves out seed and rate choice. Neither method has dropout or early
stopping, and 64 epochs on 1,000 rows is where a full fine-tune would be expected to need them most.

### 4.8 How unstable is the chosen rate?
Rank 8 on `q_lin`/`v_lin` was run on 8 seeds at its chosen rate and at half of it (seeds 3 to 7 added here).

<!-- seed-spread:begin -->
| configuration | rate | seeds | accuracy, mean | standard deviation | min | max |
|---|---:|---:|---:|---:|---:|---:|
| `lora-qv-r8` | 0.002 | 8 | 0.8889 | 0.0085 | 0.8773 | 0.8968 |
| `lora-qv-r8` | 0.001 | 8 | 0.8933 | 0.0077 | 0.8819 | 0.9048 |
<!-- seed-spread:end -->

At 2e-3, 3 of 8 seeds scored below 0.88; at 1e-3 none did. The mean at 1e-3 is 0.4 points higher, with a paired
interval of -0.2 to +1.1, so eight seeds do not show that the lower rate is better. The dev split, with one seed,
preferred 2e-3. In the ten runs that saved their losses (seeds 3 to 7), no loss curve diverged.

## 5. Sharding
`jaxlora/sharding.py` builds a mesh with a `data` axis (the batch is split, gradients are summed across it) and
a `model` axis (columns of large matrices are split, as in tensor parallelism). The step is the same function as
on one device; `jax.jit` derives the collectives from the input shardings.

The tests run on **8 simulated devices** (`--xla_force_host_platform_device_count=8` on one CPU). For meshes
8x1, 4x2 and 2x4, with LoRA and full fine-tuning, three steps match a single device (loss within 1e-5, weights
within 1e-4), batch and matrix shards have the expected shapes, and the compiled program contains all-reduces.
This shows the sharding is correct. It says nothing about speed, communication cost or behaviour across hosts:
no real multi-device hardware was used.

## 6. Performance
`jaxlora bench`, committed in `results/bench.json`: Apple M4 Max, CPU backend, JAX 0.12.2, PyTorch 2.16.0 with
10 threads. Times are medians of 30 steps after warm-up, taken in three rounds that alternate between the two
frameworks, with the quartiles in the JSON. PyTorch runs eagerly with `sdpa` attention; `torch.compile` was not
tried. Compile time is JAX's `lower().compile()` of the training step, once per input shape. The 1-minute load
average was 2.6 when the run began; this is a desktop machine, not an isolated benchmark host.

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

- LoRA training at batch 32 is 8 to 12% faster per step in JAX. At batch 8 the two are level.
- **JAX is slower** on LoRA at batch 128 (step time 9% higher) and on full fine-tuning (31% higher). The cause was
  not profiled.
- Head-only training costs about the same as inference, since no gradient passes through the encoder. PyTorch is
  3% faster there.
- PyTorch inference was not timed.
- **The ordering does not carry across machines.** In a [3-step check on a GitHub runner](https://github.com/yogvidwankhede/jaxlora/actions/runs/51776200204), a much slower
  Linux CPU, JAX was slower than PyTorch in every row. That check is far too short to be a benchmark, but it is
  reason not to read the numbers above as a statement about the frameworks.

## 7. Limits
- One dataset and one small encoder. Nothing here shows that these orderings hold elsewhere.
- 872 validation sentences and three seeds cannot resolve differences of about a point.
- Intervals cover the choice of evaluation examples, not seed or learning-rate selection, and are uncorrected.
- Learning rates were chosen with one seed, on 16,000 rows, and applied to runs four times as long. The dev split
  shares phrases with the training rows.
- One epoch in the ablation (up to 64 in 4.7), no dropout. Full fine-tuning in particular was not tuned beyond
  its learning rate.
- CPU only. Parity is shown on one CPU; GPU or TPU numerics were not tested.
- Sharding was tested on simulated devices only.

## 8. References
- Hu et al., LoRA: Low-Rank Adaptation of Large Language Models, arXiv:2106.09685.
- Sanh et al., DistilBERT, a distilled version of BERT, arXiv:1910.01108.
- Wang et al., GLUE, arXiv:1804.07461. Socher et al., SST, EMNLP 2013.
- Xu et al., GSPMD: General and Scalable Parallelization for ML Computation Graphs, arXiv:2105.04663.
- Kalajdzievski, A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA, arXiv:2312.03732.
- Ben Zaken et al., BitFit, arXiv:2106.10199 (section 4.5).
