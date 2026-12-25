"""Turn committed run records into the tables shown in the README and report."""
from __future__ import annotations

import collections
import glob
import json
import os
from typing import Any

import numpy as np
import numpy.typing as npt

BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"


def load_runs(directory: str) -> dict[str, list[dict[str, Any]]]:
    runs: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
        with open(path) as f:
            entry = json.load(f)
        runs[entry["name"]].append(entry)
    return {k: sorted(v, key=lambda e: e["seed"]) for k, v in runs.items()}


def correct(entry: dict[str, Any]) -> npt.NDArray[np.float64]:
    return np.array([p == y for p, y in zip(entry["predictions"], entry["labels"], strict=True)], "float64")


def paired_interval(a: list[dict[str, Any]], b: list[dict[str, Any]], resamples: int = 10000,
                    seed: int = 0) -> tuple[float, float, float]:
    """Accuracy of `a` minus `b`, with a 95% bootstrap interval over evaluation examples.

    Seeds are averaged per example first, so the interval describes the choice of
    evaluation set, not the spread across seeds.
    """
    if a[0]["labels"] != b[0]["labels"]:
        raise ValueError("runs were evaluated on different examples")
    diff = np.mean([correct(e) for e in a], axis=0) - np.mean([correct(e) for e in b], axis=0)
    r = np.random.default_rng(seed)
    means = diff[r.integers(0, len(diff), (resamples, len(diff)))].mean(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def table(runs: dict[str, list[dict[str, Any]]], reference: str) -> str:
    """Markdown, best mean accuracy first. Differences are in percentage points."""
    lines = ["| run | trainable parameters | seeds | accuracy, mean | min to max "
             f"| minus `{reference}`, points (95% CI) |", "|---|---:|---:|---:|---|---|"]
    ranked = sorted(runs, key=lambda n: -float(np.mean([e["accuracy"] for e in runs[n]])))
    for name in ranked:
        acc = [e["accuracy"] for e in runs[name]]
        if name == reference:
            delta = "reference"
        else:
            d, low, high = paired_interval(runs[name], runs[reference])
            delta = f"{100 * d:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})"
        lines.append(f"| `{name}` | {runs[name][0]['trainable_parameters']:,} | {len(acc)} | {np.mean(acc):.4f} | "
                     f"{min(acc):.4f} to {max(acc):.4f} | {delta} |")
    majority = runs[reference][0]["labels"]
    share = max(majority.count("0"), majority.count("1")) / len(majority)
    lines.append(f"| always the majority class | 0 | - | {share:.4f} | - | - |")
    return "\n".join(lines) + "\n"


def embed(path: str, block: str) -> bool:
    """Replace the marked block in `path`. Returns whether it changed."""
    with open(path) as f:
        text = f.read()
    head, rest = text.split(BEGIN)
    _, tail = rest.split(END)
    new = f"{head}{BEGIN}\n{block}{END}{tail}"
    if new != text:
        with open(path, "w") as f:
            f.write(new)
    return new != text
