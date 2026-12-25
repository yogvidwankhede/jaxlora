"""Run every configuration in a file, skipping those already on disk."""
from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Iterator

from . import data, model, runner
from .config import Config


@contextlib.contextmanager
def directory_lock(path: str | None, poll_seconds: float = 3.0) -> Iterator[None]:
    """A `mkdir` lock, for sharing one machine between jobs. Does nothing if `path` is None."""
    if path is None:
        yield
        return
    while True:
        try:
            os.mkdir(path)
            break
        except FileExistsError:
            time.sleep(poll_seconds)
    try:
        yield
    finally:
        os.rmdir(path)


def sweep(configs: list[Config], out: str, lock: str | None = None, checkpoints: str = "checkpoints") -> None:
    os.makedirs(checkpoints, exist_ok=True)
    encoders: dict[tuple[str, str], model.Params] = {}
    for config in configs:
        path = os.path.join(out, f"{config.name}-seed{config.seed}.json")
        if os.path.exists(path):
            with open(path) as f:
                if json.load(f)["fingerprint"] != config.fingerprint():
                    raise ValueError(f"{path} was produced by a different configuration; remove it to rerun")
            continue
        key = (config.model.name, config.model.revision)
        if key not in encoders:
            encoders[key] = runner.load_encoder(config)
        params = encoders[key]
        ckpt = os.path.join(checkpoints, f"{config.name}-seed{config.seed}-{config.fingerprint()}.npz")
        with directory_lock(lock):
            train_split, eval_split = data.load(config)
            result = runner.fit(config, params, train_split, eval_split, ckpt)
        entry = runner.record(config, result, eval_split, len(train_split))
        runner.write_json(path, entry)
        with contextlib.suppress(FileNotFoundError):
            os.remove(ckpt)
        print(f"{config.name} seed={config.seed} accuracy={entry['accuracy']:.4f} "
              f"steps={entry['steps']} seconds={entry['seconds_not_a_benchmark']}", flush=True)
