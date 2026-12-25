"""The same training in PyTorch, used as the reference implementation."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from .model import ATTENTION


def train_and_predict(
    model: Any,
    init: dict[str, Any],
    learning_rates: Iterable[float],
    train_batches: Iterable[tuple[npt.NDArray[np.int32], ...]],
    eval_batches: Iterable[tuple[npt.NDArray[np.int32], ...]],
    scale: float = 2.0,
    weight_decay: float = 0.01,
) -> tuple[list[npt.NDArray[np.int64]], list[float]]:
    """`model` is a DistilBertModel; `init` is the output of model.init_trainable.

    Returns predictions per eval batch and the training losses. `model` is restored afterwards.
    """
    model.eval().requires_grad_(False)
    tensors: list[torch.Tensor] = []
    hooks: list[Any] = []
    saved: dict[str, torch.Tensor] = {}

    def parameter(x: Any) -> torch.Tensor:
        t = torch.nn.Parameter(torch.tensor(np.array(x)))
        tensors.append(t)
        return t

    if "encoder" in init:
        saved = {k: v.clone() for k, v in model.state_dict().items()}
        named = dict(model.named_parameters())
        for weight in init["encoder"]:  # every weight for full fine-tuning, a subset for e.g. BitFit
            tensors.append(named[weight].requires_grad_(True))
    for key, adapter in init.get("lora", {}).items():
        layer, name = key.split(".")
        block = model.transformer.layer[int(layer)]
        module = getattr(block.attention if name in ATTENTION else block.ffn, name)
        a, b = parameter(adapter["a"]), parameter(adapter["b"])
        hooks.append(module.register_forward_hook(
            lambda _m, args, out, a=a, b=b: out + scale * (args[0] @ a.T) @ b.T))
    w, bias = parameter(init["head"]["w"]), parameter(init["head"]["b"])
    optimizer = torch.optim.AdamW(
        [{"params": [t for t in tensors if t.ndim >= 2], "weight_decay": weight_decay},
         {"params": [t for t in tensors if t.ndim < 2], "weight_decay": 0.0}],
        lr=0.0, eps=1e-8)

    def forward(ids: npt.NDArray[np.int32], mask: npt.NDArray[np.int32]) -> torch.Tensor:
        hidden = model(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask)).last_hidden_state
        return hidden[:, 0] @ w.T + bias

    losses: list[float] = []
    try:
        for lr, (ids, mask, labels) in zip(learning_rates, train_batches, strict=True):
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(forward(ids, mask), torch.tensor(labels).long())
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        with torch.no_grad():
            predictions = [forward(ids, mask).argmax(-1).numpy() for ids, mask in eval_batches]
    finally:
        for h in hooks:
            h.remove()
        model.requires_grad_(False)
        if saved:
            model.load_state_dict(saved)
    return predictions, losses
