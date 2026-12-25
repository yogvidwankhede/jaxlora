"""Compile time and step time, JAX (jit) against PyTorch (eager), on this machine."""
from __future__ import annotations

import os
import platform
import subprocess
import time
from collections.abc import Callable
from functools import partial
from typing import Any

import jax
import numpy as np

from . import model, runner, torch_ref, train
from .config import Config

SHAPES = ((32, 16), (32, 32), (32, 64), (8, 64), (128, 64))


def _quantiles(samples: list[float]) -> dict[str, float]:
    low, mid, high = np.percentile(samples, [25, 50, 75])
    return {"median_ms": round(1e3 * mid, 2), "p25_ms": round(1e3 * low, 2), "p75_ms": round(1e3 * high, 2)}


def _time(call: Callable[[], Any], repeats: int) -> list[float]:
    out = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(call())
        out.append(time.perf_counter() - start)
    return out


def _torch_step_times(config: Config, init: Any, batch: tuple[Any, ...], repeats: int) -> list[float]:
    """Time the reference loop: a mark is taken each time it asks for the next batch."""
    from transformers import DistilBertModel

    torch_model = DistilBertModel.from_pretrained(config.model.name, revision=config.model.revision,
                                                  attn_implementation="sdpa")
    marks: list[float] = []

    def batches() -> Any:
        for _ in range(repeats + 1):
            marks.append(time.perf_counter())
            yield batch
        marks.append(time.perf_counter())

    torch_ref.train_and_predict(torch_model, init, [1e-4] * (repeats + 1), batches(), [], config.model.scale)
    return list(np.diff(marks[1:]))  # the first step is warm-up


def cpu_name() -> str:
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or platform.machine()


def benchmark(config: Config, repeats: int = 30, rounds: int = 3) -> dict[str, Any]:
    params = runner.load_encoder(config)
    load_start = os.getloadavg()
    r = np.random.default_rng(0)
    m = config.model
    rows: list[dict[str, Any]] = []
    for method in ("lora", "full", "head"):
        init = model.init_trainable(params, method, m.rank, m.targets, 0)
        optimizer = train.make_optimizer(config, 1000)
        for batch_size, length in SHAPES if method == "lora" else ((32, 64),):
            ids = r.integers(1000, 20000, (batch_size, length)).astype("int32")
            mask = np.ones((batch_size, length), "int32")
            batch = (ids, mask, r.integers(0, 2, batch_size).astype("int32"))
            step = jax.jit(train.step_fn(optimizer, m.scale))
            state = optimizer.init(init)
            start = time.perf_counter()
            compiled = step.lower(init, state, params, *batch).compile()
            compile_seconds = time.perf_counter() - start
            predict = jax.jit(train.predict_fn(m.scale))
            jax.block_until_ready(compiled(init, state, params, *batch))
            jax.block_until_ready(predict(init, params, ids, mask))
            jax_train: list[float] = []
            jax_infer: list[float] = []
            torch_train: list[float] = []
            for _ in range(rounds):  # interleaved, so drift on the machine hits both frameworks
                jax_train += _time(partial(compiled, init, state, params, *batch), repeats // rounds)
                jax_infer += _time(partial(predict, init, params, ids, mask), repeats // rounds)
                torch_train += _torch_step_times(config, init, batch, repeats // rounds)
            row = {
                "method": method, "batch": batch_size, "length": length,
                "jax_compile_seconds": round(compile_seconds, 2),
                "jax_train_step": _quantiles(jax_train),
                "torch_train_step": _quantiles(torch_train),
                "jax_inference": _quantiles(jax_infer),
                "jax_train_examples_per_second": round(batch_size / float(np.median(jax_train))),
                "torch_train_examples_per_second": round(batch_size / float(np.median(torch_train))),
                "jax_inference_examples_per_second": round(batch_size / float(np.median(jax_infer))),
            }
            rows.append(row)
            print(row, flush=True)
    import torch
    return {
        "cpu": cpu_name(), "logical_cpus": os.cpu_count(), "backend": jax.default_backend(),
        "jax": jax.__version__, "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
        "timed_steps": repeats // rounds * rounds, "load_average_start": [round(x, 1) for x in load_start],
        "load_average_end": [round(x, 1) for x in os.getloadavg()], "rows": rows,
    }


def table(result: dict[str, Any]) -> str:
    lines = ["| method | batch x length | JAX compile, s | JAX step, ms | PyTorch step, ms | JAX train, ex/s "
             "| PyTorch train, ex/s | JAX inference, ex/s |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in result["rows"]:
        lines.append(f"| {row['method']} | {row['batch']} x {row['length']} | {row['jax_compile_seconds']} | "
                     f"{row['jax_train_step']['median_ms']} | {row['torch_train_step']['median_ms']} | "
                     f"{row['jax_train_examples_per_second']} | {row['torch_train_examples_per_second']} | "
                     f"{row['jax_inference_examples_per_second']} |")
    return "\n".join(lines) + "\n"
