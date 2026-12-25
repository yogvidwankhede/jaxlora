"""Datasets the runner knows. Extension point: add a classification task here and set `data.task`."""
from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class Task:
    path: str  # Hugging Face dataset
    subset: str | None
    text_columns: tuple[str, ...]  # one column, or two for sentence pairs
    label_column: str
    eval_split: str
    num_labels: int = 2  # at most 10: predictions are stored as one digit each


TASKS: dict[str, Task] = {
    "sst2": Task("nyu-mll/glue", "sst2", ("sentence",), "label", "validation"),
}
