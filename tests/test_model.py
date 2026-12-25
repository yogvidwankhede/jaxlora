import itertools
import unittest

import jax
import numpy as np
import torch

from jaxlora import config, model, torch_ref, train
from tests.util import IDS, LABELS, MASK, tiny

SETS = (("q_lin", "v_lin"), model.ATTENTION, model.FFN, model.ALL_TARGETS)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.torch_model = tiny()
        self.params = model.from_torch(self.torch_model.state_dict())

    def test_encoder_matches_pytorch_on_unpadded_tokens(self):
        with torch.no_grad():
            expected = self.torch_model(torch.tensor(IDS), torch.tensor(MASK)).last_hidden_state.numpy()
        got = np.asarray(model.encode(self.params, IDS, MASK))
        np.testing.assert_allclose(got[MASK > 0], expected[MASK > 0], atol=1e-5)

    def test_trimming_padding_does_not_change_the_output(self):
        full = model.encode(self.params, IDS, MASK)
        short = model.encode(self.params, IDS[:, :4], MASK[:, :4])
        np.testing.assert_allclose(short[MASK[:, :4] > 0], full[MASK > 0], atol=1e-6)

    def test_zero_b_leaves_the_pretrained_output_unchanged(self):
        lora = model.init_trainable(self.params, "lora", 4, model.ALL_TARGETS, 0)["lora"]
        np.testing.assert_allclose(model.encode(self.params, IDS, MASK, lora),
                                   model.encode(self.params, IDS, MASK), atol=1e-6)

    def test_parameter_counts(self):
        def count(method, targets=("q_lin", "v_lin")):
            return model.count(model.init_trainable(self.params, method, 4, targets, 0))

        head = 2 * 24 + 2
        self.assertEqual(count("head"), head)
        self.assertEqual(count("lora"), 2 * 2 * 4 * (24 + 24) + head)
        self.assertEqual(count("lora", model.FFN), 2 * 2 * 4 * (24 + 48) + head)
        self.assertEqual(count("full"), sum(p.numel() for p in self.torch_model.parameters()) + head)


class TrainingParityTests(unittest.TestCase):
    """Ten steps of every method and target set give the same losses and predictions in PyTorch."""

    def check(self, method, targets=("q_lin", "v_lin")):
        torch_model = tiny()
        params = model.from_torch(torch_model.state_dict())
        c = config.from_dict({"model": {"method": method, "rank": 4},
                              "train": {"learning_rate": 1e-3, "schedule": "constant"}})
        init = model.init_trainable(params, method, 4, targets, 0)
        optimizer = train.make_optimizer(c, 10)
        step = jax.jit(train.step_fn(optimizer, c.model.scale))
        trainable, state, losses = init, optimizer.init(init), []
        for _ in range(10):
            trainable, state, loss = step(trainable, state, params, IDS, MASK, LABELS)
            losses.append(float(loss))
        rate = train.schedule(c, 10)
        preds, torch_losses = torch_ref.train_and_predict(
            torch_model, init, [float(rate(i)) for i in range(10)], [(IDS, MASK, LABELS)] * 10, [(IDS, MASK)],
            c.model.scale)
        np.testing.assert_allclose(losses, torch_losses, atol=2e-5)
        np.testing.assert_array_equal(model.logits(params, trainable, IDS, MASK, c.model.scale).argmax(-1), preds[0])
        self.assertLess(losses[-1], losses[0])
        np.testing.assert_array_equal(torch_model.state_dict()["embeddings.word_embeddings.weight"].numpy(),
                                      params["embeddings.word_embeddings.weight"])

    def test_lora_on_each_target_set(self):
        for targets in SETS:
            with self.subTest(targets=targets):
                self.check("lora", targets)

    def test_full_finetune(self):
        self.check("full")

    def test_head_only(self):
        self.check("head")


class ScheduleTests(unittest.TestCase):
    def test_warmup_then_decay(self):
        c = config.from_dict({"train": {"learning_rate": 1.0, "warmup_fraction": 0.1}})
        rate = [float(train.schedule(c, 100)(i)) for i in range(100)]
        self.assertAlmostEqual(rate[0], 0.1, places=6)
        self.assertAlmostEqual(rate[9], 1.0, places=6)
        self.assertTrue(all(a > b for a, b in itertools.pairwise(rate[9:])))
        self.assertGreater(rate[-1], 0.0)


if __name__ == "__main__":
    unittest.main()
