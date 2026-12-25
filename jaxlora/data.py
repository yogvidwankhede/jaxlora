"""SST-2 loading and deterministic batching."""
from __future__ import annotations

import dataclasses
from collections.abc import Iterator

import numpy as np
import numpy.typing as npt

from .config import Config
from .data_tasks import TASKS, Task

__all__ = ["TASKS", "Split", "Task", "eval_batches", "load", "pad_batch", "train_order"]
Ints = npt.NDArray[np.int32]


@dataclasses.dataclass(frozen=True)
class Split:
    ids: Ints  # (examples, max_length), zero padded
    mask: Ints
    labels: Ints

    def __len__(self) -> int:
        return len(self.labels)

    def take(self, index: npt.NDArray[np.int64]) -> Split:
        return Split(self.ids[index], self.mask[index], self.labels[index])


def load(config: Config) -> tuple[Split, Split]:
    """(train, eval). The dev split is the tail of `train`, and is then removed from it."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.model.name, revision=config.model.revision)
    d = config.data
    task = TASKS[d.task]

    def encode(name: str) -> Split:
        rows = load_dataset(task.path, task.subset, split=name)
        t = tokenizer(*(list(rows[c]) for c in task.text_columns), padding="max_length", truncation=True,
                      max_length=d.max_length, return_tensors="np")
        return Split(t["input_ids"].astype("int32"), t["attention_mask"].astype("int32"),
                     np.array(list(rows[task.label_column]), "int32"))

    train = encode("train")
    if d.eval_split == "dev":
        cut = len(train) - d.dev_size
        train, held_out = train.take(np.arange(cut)), train.take(np.arange(cut, len(train)))
    else:
        held_out = encode(task.eval_split)
    if d.train_size:
        if d.train_size > len(train):
            raise ValueError("train_size exceeds the training split")
        # A fixed subset, chosen independently of the run's seed.
        train = train.take(np.random.default_rng(0).permutation(len(train))[:d.train_size])
    return train, held_out


def train_order(split: Split, config: Config) -> list[npt.NDArray[np.int64]]:
    """Every batch of the whole run, as row indices; a pure function of the seed and data."""
    r = np.random.default_rng(config.seed)
    size, window = config.train.batch_size, config.data.group_window * config.train.batch_size
    lengths = split.mask.sum(1)
    batches: list[npt.NDArray[np.int64]] = []
    for _ in range(config.train.epochs):
        order = r.permutation(len(split))
        if window:
            order = np.concatenate([chunk[np.argsort(lengths[chunk], kind="stable")]
                                    for chunk in (order[i:i + window] for i in range(0, len(order), window))])
        epoch = [order[i:i + size] for i in range(0, len(order), size)]
        if window:  # otherwise every window would run short-to-long
            epoch = [epoch[i] for i in r.permutation(len(epoch))]
        batches.extend(epoch)
    return batches


def pad_batch(split: Split, index: npt.NDArray[np.int64], buckets: tuple[int, ...]) -> tuple[Ints, Ints, Ints]:
    """Rows `index`, cut to the smallest bucket that holds the longest of them."""
    mask = split.mask[index]
    longest = int(mask.sum(1).max())
    length = next(b for b in buckets if b >= longest)
    return split.ids[index, :length], mask[:, :length], split.labels[index]


def eval_batches(split: Split, config: Config) -> Iterator[tuple[npt.NDArray[np.int64], Ints, Ints]]:
    """(row indices, ids, mask), longest rows last so padding is small."""
    order = np.argsort(split.mask.sum(1), kind="stable")
    size = config.train.batch_size
    for start in range(0, len(order), size):
        index = order[start:start + size]
        ids, mask, _ = pad_batch(split, index, config.data.buckets)
        yield index, ids, mask
