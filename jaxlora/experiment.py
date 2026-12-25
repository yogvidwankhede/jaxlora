"""Do JAX and PyTorch reach the same result on SST-2 across seeds?"""
import json
import time

import jax
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, DistilBertModel

from . import model, torch_ref, train

NAME = "distilbert-base-uncased"
N_TRAIN, EPOCHS, BATCH, LENGTH, SEEDS = 2000, 2, 32, 64, range(5)


def batches(x, order):
    ids, mask, labels = x
    for start in range(0, len(order), BATCH):
        i = order[start:start + BATCH]
        yield ids[i], mask[i], labels[i]


def main():
    tokenizer = AutoTokenizer.from_pretrained(NAME)
    torch_model = DistilBertModel.from_pretrained(NAME, attn_implementation="eager")
    params = model.from_torch(torch_model.state_dict())

    def encode(split):
        t = tokenizer(list(split["sentence"]), padding="max_length", truncation=True, max_length=LENGTH, return_tensors="np")
        return t["input_ids"].astype("int32"), t["attention_mask"].astype("int32"), np.array(list(split["label"]), "int32")

    pool = load_dataset("nyu-mll/glue", "sst2", split="train").shuffle(seed=0).select(range(N_TRAIN))
    data = encode(pool)
    test = encode(load_dataset("nyu-mll/glue", "sst2", split="validation"))
    test_order = np.arange(len(test[2]))
    predict = jax.jit(lambda t, ids, mask: model.logits(params, t, ids, mask).argmax(-1))

    rows = []
    for seed in SEEDS:
        r = np.random.default_rng(seed)
        order = np.concatenate([r.permutation(N_TRAIN) for _ in range(EPOCHS)])
        init = model.init_lora(6, 768, 8, seed)

        start = time.monotonic()
        trainable, opt_state = init, train.optimizer.init(init)
        jax_losses = []
        for batch in batches(data, order):
            trainable, opt_state, loss = train.step(trainable, opt_state, params, *batch)
            jax_losses.append(float(loss))
        jax_pred = np.concatenate([predict(trainable, i, m) for i, m, _ in batches(test, test_order)])
        jax_seconds = time.monotonic() - start

        start = time.monotonic()
        torch_pred, torch_losses = torch_ref.train_and_predict(
            torch_model, init, batches(data, order), batches(test, test_order))
        torch_seconds = time.monotonic() - start

        rows.append({
            "seed": seed,
            "jax_accuracy": float((jax_pred == test[2]).mean()),
            "torch_accuracy": float((torch_pred == test[2]).mean()),
            "disagreements": int((jax_pred != torch_pred).sum()),
            "max_loss_gap": float(np.max(np.abs(np.array(jax_losses) - np.array(torch_losses)))),
            "jax_seconds": jax_seconds,
            "torch_seconds": torch_seconds,
        })
        print(json.dumps(rows[-1]), flush=True)

    summary = {
        "model": NAME, "train_examples": N_TRAIN, "epochs": EPOCHS, "test_examples": len(test[2]),
        "device": "Apple M4 Max CPU",
        "jax_accuracy_mean": float(np.mean([r["jax_accuracy"] for r in rows])),
        "jax_accuracy_std": float(np.std([r["jax_accuracy"] for r in rows], ddof=1)),
        "torch_accuracy_mean": float(np.mean([r["torch_accuracy"] for r in rows])),
        "torch_accuracy_std": float(np.std([r["torch_accuracy"] for r in rows], ddof=1)),
        "seeds": rows,
    }
    with open("results/sst2.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "seeds"}, indent=1))


if __name__ == "__main__":
    main()
