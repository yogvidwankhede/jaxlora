"""Rerun the committed experiments into a fresh directory and set them beside the committed results."""
from __future__ import annotations

import dataclasses
import os

from . import config as config_module
from . import report
from .config import Config

STAGES: dict[str, tuple[str, ...]] = {
    "lr": ("configs/lr.toml", "configs/lr_lora.toml"),
    "ablation": ("configs/ablation.toml",),
    "stability": ("configs/stability.toml",),
    "parity": ("configs/parity.toml", "configs/parity_full.toml"),
    "bench": ("configs/bench.toml",),
    "followup": tuple(f"configs/followup/{name}.toml"
                      for name in ("bitfit_final", "rslora_final", "data_efficiency", "instability")),
}
DEFAULT_STAGES = ("lr", "ablation", "stability", "parity", "bench")  # followup is run only when named
SWEEPS = {"lr": "lr", "ablation": "runs", "stability": "stability"}
SMOKE_ROWS = 320


def shrink(configs: list[Config]) -> list[Config]:
    """Two runs per file on a few hundred rows: checks that the pipeline works, not the numbers."""
    return [dataclasses.replace(c, data=dataclasses.replace(c.data, train_size=SMOKE_ROWS),
                                train=dataclasses.replace(c.train, epochs=1, checkpoint_every=0))
            for c in configs[:2]]


def reproduce(stages: list[str], out: str, smoke: bool = False, lock: str | None = None) -> None:
    from .bench import benchmark
    from .parity import compare_all
    from .runner import write_json
    from .sweep import directory_lock, sweep

    missing = [p for stage in stages for p in STAGES[stage] if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"run from the repository root: {', '.join(missing)} not found")
    for stage in stages:
        print(f"== {stage}", flush=True)
        for path in STAGES[stage]:
            configs = config_module.load(path)
            if smoke:
                configs = shrink(configs)
            stem = os.path.splitext(os.path.basename(path))[0]
            if stage in SWEEPS:
                sweep(configs, os.path.join(out, SWEEPS[stage]), lock, os.path.join(out, "checkpoints"))
            elif stage == "followup":
                sweep(configs, os.path.join(out, "followup", stem), lock, os.path.join(out, "checkpoints"))
            elif stage == "parity":
                compare_all(configs, os.path.join(out, f"{stem}.json"), lock, control=stem == "parity_full")
            else:
                with directory_lock(lock):
                    write_json(os.path.join(out, "bench.json"),
                               benchmark(configs[0], repeats=3, rounds=1) if smoke else benchmark(configs[0]))
    write_summary(out, smoke)


def write_summary(out: str, smoke: bool) -> None:
    parts = []
    if smoke:
        parts.append("Smoke run on a few hundred rows. These numbers mean nothing; it checks that everything runs.\n")
    if os.path.isdir(os.path.join(out, "runs")):
        parts.append(report.against("results/runs", os.path.join(out, "runs")))
        if "full" in report.load_runs(os.path.join(out, "runs")):
            parts += report.blocks(out).values()
    if parts:
        path = os.path.join(out, "SUMMARY.md")
        with open(path, "w") as f:
            f.write("\n".join(parts))
        print(f"wrote {path}", flush=True)
