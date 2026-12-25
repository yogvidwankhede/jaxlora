"""The same LoRA training in PyTorch, used as the reference."""
import numpy as np
import torch


def train_and_predict(model, init, train_batches, test_batches, scale=2.0):
    """`model` is a frozen DistilBertModel; `init` is the output of model.init_lora."""
    model.eval().requires_grad_(False)
    tensors = []

    def parameter(x):
        t = torch.nn.Parameter(torch.tensor(np.array(x)))
        tensors.append(t)
        return t

    hooks = []
    for key, adapter in init["lora"].items():
        layer, name = key.split(".")
        a, b = parameter(adapter["a"]), parameter(adapter["b"])
        module = getattr(model.transformer.layer[int(layer)].attention, name)
        hooks.append(module.register_forward_hook(
            lambda _m, args, out, a=a, b=b: out + scale * (args[0] @ a.T) @ b.T))
    w, bias = parameter(init["head"]["w"]), parameter(init["head"]["b"])
    optimizer = torch.optim.AdamW(tensors, lr=5e-4, eps=1e-8, weight_decay=0.01)

    def forward(ids, mask):
        hidden = model(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask)).last_hidden_state
        return hidden[:, 0] @ w.T + bias

    losses = []
    try:
        for ids, mask, labels in train_batches:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(forward(ids, mask), torch.tensor(labels).long())
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        with torch.no_grad():
            predictions = np.concatenate([forward(ids, mask).argmax(-1).numpy() for ids, mask, _ in test_batches])
    finally:
        for h in hooks:
            h.remove()
    return predictions, losses
