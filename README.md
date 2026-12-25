# jaxlora

LoRA fine-tuning of DistilBERT written in JAX (the encoder is re-implemented), with atomic
checkpoints and resume, compared against the same training in PyTorch.

## Results
SST-2: 2,000 training examples, 2 epochs, 872 validation examples, 5 seeds, Apple M4 Max CPU.
Both frameworks start from identical adapter values and see batches in the same order.

| | JAX | PyTorch |
|---|---|---|
| Accuracy (mean, std over seeds) | 0.860, 0.0065 | 0.860, 0.0065 |

**Finding.** The two made identical predictions on every example in every seed, with per-step
loss differing by less than 1e-5. Seed changes moved accuracy (0.853 to 0.868); the framework did not.

## Tests
Encoder output matches PyTorch to 1e-5; zero-initialised adapters leave the model unchanged;
resuming from a checkpoint equals uninterrupted training.

    pip install -r requirements.txt
    python -m unittest discover -s tests -t .
    python -m jaxlora.experiment

## Limits
Dropout is off on both sides to make the comparison exact. CPU only. Small training subset.
