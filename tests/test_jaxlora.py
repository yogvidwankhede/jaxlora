import tempfile
import unittest

import numpy as np
import torch
from transformers import DistilBertConfig, DistilBertModel

from jaxlora import model, train


def tiny():
    torch.manual_seed(0)
    config = DistilBertConfig(vocab_size=100, dim=24, n_layers=2, n_heads=12, hidden_dim=48,
                              max_position_embeddings=16, attn_implementation="eager")
    return DistilBertModel(config).eval()


IDS = np.array([[1, 5, 9, 2, 0, 0], [1, 7, 2, 0, 0, 0]], "int32")
MASK = (IDS > 0).astype("int32")


class ParityTests(unittest.TestCase):
    def setUp(self):
        self.torch_model = tiny()
        self.params = model.from_torch(self.torch_model.state_dict())

    def test_encoder_matches_pytorch_on_unpadded_tokens(self):
        with torch.no_grad():
            expected = self.torch_model(torch.tensor(IDS), torch.tensor(MASK)).last_hidden_state.numpy()
        got = np.asarray(model.encode(self.params, IDS, MASK))
        np.testing.assert_allclose(got[MASK > 0], expected[MASK > 0], atol=1e-5)

    def test_zero_b_leaves_the_pretrained_output_unchanged(self):
        lora = model.init_lora(2, 24, 4, 0)["lora"]
        np.testing.assert_allclose(model.encode(self.params, IDS, MASK, lora),
                                   model.encode(self.params, IDS, MASK), atol=1e-6)

    def test_resume_equals_uninterrupted_training(self):
        labels = np.array([0, 1], "int32")

        def run(trainable, opt_state, n):
            for _ in range(n):
                trainable, opt_state, _ = train.step(trainable, opt_state, self.params, IDS, MASK, labels)
            return trainable, opt_state

        init = model.init_lora(2, 24, 4, 0)
        straight, _ = run(init, train.optimizer.init(init), 4)
        half = run(init, train.optimizer.init(init), 2)
        with tempfile.TemporaryDirectory() as d:
            train.save(f"{d}/c.npz", *half, done=2)
            trainable, opt_state, done = train.restore(f"{d}/c.npz", init)
        resumed, _ = run(trainable, opt_state, 4 - done)
        np.testing.assert_allclose(resumed["head"]["w"], straight["head"]["w"], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
