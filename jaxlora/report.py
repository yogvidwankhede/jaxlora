"""Turn committed run records into the tables shown in the README and report."""
from __future__ import annotations

import collections
import glob
import json
import os
from typing import Any

import numpy as np
import numpy.typing as npt

from . import bench


def markers(name: str) -> tuple[str, str]:
    return f"<!-- {name}:begin -->", f"<!-- {name}:end -->"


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
    labels = runs[reference][0]["labels"]
    share = max(collections.Counter(labels).values()) / len(labels)
    lines.append(f"| always the majority class | 0 | - | {share:.4f} | - | - |")
    return "\n".join(lines) + "\n"


def best_rates(runs: dict[str, list[dict[str, Any]]]) -> dict[str, float]:
    """For runs named `<configuration>-lr<rate>`, the rate with the highest dev accuracy."""
    best: dict[str, tuple[float, float]] = {}
    for name, entries in runs.items():
        key = name.rsplit("-lr", 1)[0]
        score = float(np.mean([e["accuracy"] for e in entries]))
        if key not in best or score > best[key][0]:
            best[key] = (score, entries[0]["config"]["train"]["learning_rate"])
    return {k: rate for k, (_, rate) in best.items()}


def compare(directory: str, a: str, b: str) -> str:
    """Paired difference between two runs, by name, from their saved predictions."""
    runs = load_runs(directory)
    missing = [n for n in (a, b) if n not in runs]
    if missing:
        raise SystemExit(f"no run named {', '.join(missing)} in {directory}; found: {', '.join(sorted(runs))}")
    d, low, high = paired_interval(runs[a], runs[b])
    return (f"{a} minus {b}: {100 * d:+.1f} points, 95% CI {100 * low:+.1f} to {100 * high:+.1f} "
            f"({len(runs[a])} and {len(runs[b])} seeds, {len(runs[a][0]['labels'])} examples)")


def against(committed: str, reproduced: str) -> str:
    """Each reproduced run next to the committed run of the same name and seed."""
    before = {(n, e["seed"]): e for n, entries in load_runs(committed).items() for e in entries}
    lines = ["| run | seed | committed | reproduced | predictions that differ |", "|---|---:|---:|---:|---:|"]
    for name, entries in load_runs(reproduced).items():
        for e in entries:
            old = before.get((name, e["seed"]))
            if old is None:
                continue
            differ = sum(a != b for a, b in zip(old["predictions"], e["predictions"], strict=True))
            lines.append(f"| `{name}` | {e['seed']} | {old['accuracy']:.4f} | {e['accuracy']:.4f} | {differ} |")
    return "\n".join(lines) + "\n"


def stability_table(runs: dict[str, list[dict[str, Any]]], reruns: dict[str, list[dict[str, Any]]]) -> str:
    """Each `<name>-half-rate` rerun next to the run it repeats."""
    lines = ["| configuration | rate | accuracy, mean (min to max) | half rate | accuracy, mean (min to max) |",
             "|---|---:|---|---:|---|"]

    def cells(entries: list[dict[str, Any]]) -> str:
        acc = [e["accuracy"] for e in entries]
        rate = entries[0]["config"]["train"]["learning_rate"]
        return f"{rate:g} | {np.mean(acc):.4f} ({min(acc):.4f} to {max(acc):.4f})"

    for name, entries in reruns.items():
        base = name.removesuffix("-half-rate")
        lines.append(f"| `{base}` | {cells(runs[base])} | {cells(entries)} |")
    return "\n".join(lines) + "\n"


def parity_table(rows: list[dict[str, Any]]) -> str:
    """Two-thousand-example seeds are pooled into one line; full-data runs get one each."""
    lines = ["| comparison | training rows | seeds | JAX accuracy | PyTorch accuracy | predictions that differ "
             "| largest loss gap | JAX against perturbed JAX: differ, gap |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        groups[row["name"]].append(row)
    for name, g in groups.items():
        control = g[0].get("jax_against_perturbed_jax")
        yardstick = f"{control['disagreements']}, {control['max_loss_gap']:.1e}" if control else "not run"
        ours, theirs = (np.mean([r[k] for r in g]) for k in ("jax_accuracy", "torch_accuracy"))
        lines.append(f"| `{name}` | {g[0]['train_examples']:,} | {len(g)} | {ours:.4f} | {theirs:.4f} | "
                     f"{sum(r['disagreements'] for r in g)} of {sum(r['eval_examples'] for r in g):,} | "
                     f"{max(r['max_loss_gap'] for r in g):.1e} | {yardstick} |")
    return "\n".join(lines) + "\n"


def _read(path: str) -> Any:
    with open(path) as f:
        return json.load(f)


def blocks(results: str) -> dict[str, str]:
    """Every generated table, from whichever results exist under `results`."""
    runs = load_runs(os.path.join(results, "runs"))
    out = {"results": table(runs, "full")}
    reruns = load_runs(os.path.join(results, "stability"))
    if reruns and all(name.removesuffix("-half-rate") in runs for name in reruns):
        out["stability"] = stability_table(runs, reruns)
    parity = [row for name in ("parity.json", "parity_full.json")
              if os.path.exists(path := os.path.join(results, name)) for row in _read(path)]
    if parity:
        out["parity"] = parity_table(parity)
    if os.path.exists(path := os.path.join(results, "bench.json")):
        out["bench"] = bench.table(_read(path))
    return out


def embed(path: str, generated: dict[str, str]) -> bool:
    """Replace each marked block that appears in `path`. Returns whether it changed."""
    with open(path) as f:
        text = f.read()
    new = text
    for name, block in generated.items():
        begin, end = markers(name)
        if begin in new:
            head, rest = new.split(begin)
            _, tail = rest.split(end)
            new = f"{head}{begin}\n{block}{end}{tail}"
    if new != text:
        with open(path, "w") as f:
            f.write(new)
    return new != text
