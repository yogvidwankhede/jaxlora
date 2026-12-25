"""Run in a fresh process with 8 simulated CPU devices. Prints what test_sharding asserts on."""
import json

import jax
import numpy as np

from jaxlora import config, model, sharding, train
from tests.util import split, tiny


def main() -> None:
    params = model.from_torch(tiny().state_dict())
    batch = split(16)
    arrays = (batch.ids, batch.mask, batch.labels)
    cases: list[dict[str, object]] = []
    for method in ("lora", "full"):
        c = config.from_dict({"model": {"method": method, "rank": 4}, "train": {"learning_rate": 1e-2}})
        init = model.init_trainable(params, method, 4, c.model.targets, 0)
        optimizer = train.make_optimizer(c, 3)
        single = jax.jit(train.step_fn(optimizer, c.model.scale))
        t, s, expected = init, optimizer.init(init), []
        for _ in range(3):
            t, s, loss = single(t, s, params, *arrays)
            expected.append(float(loss))
        for shape in ((8, 1), (4, 2), (2, 4)):
            mesh = sharding.make_mesh(*shape)
            st, ss, sp = sharding.place(mesh, init, optimizer, params)
            sb = sharding.shard_batch(mesh, arrays)
            step = sharding.sharded_step(optimizer, c.model.scale)
            collectives = step.lower(st, ss, sp, *sb).compile().as_text()
            losses = []
            for _ in range(3):
                st, ss, loss = step(st, ss, sp, *sb)
                losses.append(float(loss))
            gap = max(float(np.abs(np.asarray(a) - np.asarray(b)).max())
                      for a, b in zip(jax.tree_util.tree_leaves(t), jax.tree_util.tree_leaves(st), strict=True))
            ffn = sp["transformer.layer.0.ffn.lin1.weight"]
            cases.append({
                "method": method, "mesh": shape, "loss_gap": float(np.max(np.abs(np.subtract(losses, expected)))),
                "weight_gap": gap,
                "batch_shard_rows": sorted({x.data.shape[0] for x in sb[0].addressable_shards}),
                "ffn_shard_shape": sorted({x.data.shape for x in ffn.addressable_shards}),
                "all_reduce": collectives.count("all-reduce("),
                "all_gather": collectives.count("all-gather("),
            })
    print(json.dumps({"devices": len(jax.devices()), "cases": cases}))


main()
