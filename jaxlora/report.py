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


def compare(directory: str, a: str, b: str, other: str | None = None) -> str:
    """Paired difference between two runs, by name, from their saved predictions. `b` may live in `other`."""
    found = []
    for name, where in ((a, directory), (b, other or directory)):
        runs = load_runs(where)
        if name not in runs:
            raise SystemExit(f"no run named {name} in {where}; found: {', '.join(sorted(runs))}")
        found.append(runs[name])
    first, second = found
    d, low, high = paired_interval(first, second)
    return (f"{a} minus {b}: {100 * d:+.1f} points, 95% CI {100 * low:+.1f} to {100 * high:+.1f} "
            f"({len(first)} and {len(second)} seeds, {len(first[0]['labels'])} examples)")


def figure(runs: dict[str, list[dict[str, Any]]], reference: str) -> str:
    """SVG: each run's accuracy minus `reference`, with its paired 95% interval."""
    rows = sorted(((paired_interval(runs[n], runs[reference]), n) for n in runs if n != reference), reverse=True)
    left, width, height, step = 150, 480, 28 * len(rows) + 78, 28
    low = 2 * int(min(r[0][1] for r in rows) * 50 - 1)  # in points, rounded out to an even number
    high = 2

    def x(points: float) -> float:
        return round(left + width * (points - low) / (high - low), 1)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{left + width + 30}" height="{height}" '
           'font-family="sans-serif" font-size="12" fill="#1f2328">',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           '<text x="12" y="20" font-weight="bold">SST-2 accuracy minus full fine-tuning, percentage points '
           '(95% paired bootstrap interval, 3 seeds)</text>']
    bottom = 36 + step * len(rows)
    for tick in range(low, high + 1, 2):
        colour = "#57606a" if tick == 0 else "#d0d7de"
        out.append(f'<line x1="{x(tick)}" y1="36" x2="{x(tick)}" y2="{bottom}" stroke="{colour}"/>')
        out.append(f'<text x="{x(tick)}" y="{bottom + 18}" text-anchor="middle">{tick}</text>')
    for i, ((d, lo, hi), name) in enumerate(rows):
        y = 36 + step * i + step // 2
        colour = "#8250df" if name == "head" else "#0969da"
        out.append(f'<text x="{left - 10}" y="{y + 4}" text-anchor="end">{name}</text>')
        out.append(f'<line x1="{x(100 * lo)}" y1="{y}" x2="{x(100 * hi)}" y2="{y}" stroke="{colour}" '
                   'stroke-width="2"/>')
        out.append(f'<circle cx="{x(100 * d)}" cy="{y}" r="4" fill="{colour}"/>')
    out.append(f'<text x="{left + width / 2}" y="{height - 6}" text-anchor="middle">points</text>')
    return "\n".join([*out, "</svg>"]) + "\n"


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


def _spread(entries: list[dict[str, Any]]) -> str:
    acc = [e["accuracy"] for e in entries]
    return f"{np.mean(acc):.4f} ({min(acc):.4f} to {max(acc):.4f})"


def _difference(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> str:
    d, low, high = paired_interval(a, b)
    return f"{100 * d:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})"


def comparison_table(runs: dict[str, list[dict[str, Any]]], pairs: list[tuple[str, str]]) -> str:
    """One line per pair of run names: the first run's accuracy and its paired difference from the second."""
    lines = ["| run | trainable parameters | seeds | accuracy, mean (min to max) | compared with "
             "| difference, points (95% CI) |", "|---|---:|---:|---|---|---|"]
    for a, b in pairs:
        lines.append(f"| `{a}` | {runs[a][0]['trainable_parameters']:,} | {len(runs[a])} | {_spread(runs[a])} "
                     f"| `{b}` | {_difference(runs[a], runs[b])} |")
    return "\n".join(lines) + "\n"


def rank_rate_table(lora: dict[str, float], rslora: dict[str, float]) -> str:
    """The dev split's best rate at each rank, from `best_rates` of the two grids."""
    lines = ["| rank | best rate, `alpha / rank` | best rate, `alpha / sqrt(rank)` |", "|---:|---:|---:|"]
    for rank in (4, 8, 16, 64):
        plain = lora["lora" if rank == 8 else f"qv-r{rank}"]
        lines.append(f"| {rank} | {plain:g} | {rslora[f'rslora-r{rank}']:g} |")
    return "\n".join(lines) + "\n"


def efficiency_table(runs: dict[str, list[dict[str, Any]]]) -> str:
    """Runs named `lora-<rows>` and `full-<rows>`, smallest training set first."""
    lines = ["| training rows | epochs | LoRA rate | LoRA accuracy, mean (min to max) | full rate "
             "| full accuracy, mean (min to max) | LoRA minus full, points (95% CI) |",
             "|---:|---:|---:|---|---:|---|---|"]
    for rows in sorted(int(n.removeprefix("lora-")) for n in runs if n.startswith("lora-")):
        lora, full = runs[f"lora-{rows}"], runs[f"full-{rows}"]
        lines.append(f"| {rows:,} | {lora[0]['config']['train']['epochs']} "
                     f"| {lora[0]['config']['train']['learning_rate']:g} | {_spread(lora)} "
                     f"| {full[0]['config']['train']['learning_rate']:g} | {_spread(full)} "
                     f"| {_difference(lora, full)} |")
    return "\n".join(lines) + "\n"


def seed_spread_table(groups: list[list[dict[str, Any]]]) -> str:
    """Each group is one configuration's runs over many seeds."""
    lines = ["| configuration | rate | seeds | accuracy, mean | standard deviation | min | max |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for entries in groups:
        acc = [e["accuracy"] for e in entries]
        lines.append(f"| `{entries[0]['name'].removesuffix('-half-rate')}` "
                     f"| {entries[0]['config']['train']['learning_rate']:g} | {len(acc)} | {np.mean(acc):.4f} "
                     f"| {np.std(acc, ddof=1):.4f} | {min(acc):.4f} | {max(acc):.4f} |")
    return "\n".join(lines) + "\n"


def followup_blocks(results: str, runs: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    """Tables for the experiments under `results/followup`, each only if its runs are there."""
    def load(name: str) -> dict[str, list[dict[str, Any]]]:
        return load_runs(os.path.join(results, "followup", name))

    out = {}
    bitfit, rslora = load("bitfit_final"), load("rslora_final")
    if bitfit and rslora:
        pairs = [("bitfit", b) for b in ("full", "lora-qv-r8", "head")]
        pairs += [(f"rslora-qv-r{r}", f"lora-qv-r{r}") for r in (4, 8, 16, 64)]
        out["followup"] = comparison_table({**runs, **bitfit, **rslora}, pairs)
    grid = load("rslora")
    if grid:
        out["rank-rates"] = rank_rate_table(best_rates(load_runs(os.path.join(results, "lr"))), best_rates(grid))
    sizes = load("data_efficiency")
    if sizes:
        out["efficiency"] = efficiency_table(sizes)
    extra = load("instability")
    if extra:
        reruns = load_runs(os.path.join(results, "stability"))
        out["seed-spread"] = seed_spread_table([
            runs["lora-qv-r8"] + extra["lora-qv-r8"],
            reruns["lora-qv-r8-half-rate"] + extra["lora-qv-r8-half-rate"]])
    return out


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
    return {**out, **followup_blocks(results, runs)}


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
