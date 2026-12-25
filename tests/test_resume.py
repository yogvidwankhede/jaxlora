import os
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from jaxlora import checkpoint, config, model, parity, runner
from tests.util import split, tiny


def make(**model_values):
    return config.from_dict({"data": {"max_length": 12, "buckets": [8, 12]}, "model": {"rank": 2, **model_values},
                             "train": {"batch_size": 4, "epochs": 2, "checkpoint_every": 3}})


def run(path, on_step=None, method="lora"):
    params = model.from_torch(tiny().state_dict())
    return runner.fit(make(method=method), params, split(24), split(8, 1), path, on_step)


KILLED = """
import os, signal, sys
from tests.test_resume import run
run(sys.argv[1], lambda i: os.kill(os.getpid(), signal.SIGKILL) if i == 8 else None)
"""


class ResumeTests(unittest.TestCase):
    def assert_same(self, a, b):
        self.assertEqual(a.losses, b.losses)
        np.testing.assert_array_equal(a.predictions, b.predictions)
        for name, value in a.trainable["head"].items():
            np.testing.assert_array_equal(value, b.trainable["head"][name])

    def test_resume_after_sigkill_is_bit_identical(self):
        with tempfile.TemporaryDirectory() as d:
            child = subprocess.run([sys.executable, "-c", KILLED, f"{d}/c.npz"], capture_output=True)
            self.assertEqual(child.returncode, -signal.SIGKILL, child.stderr.decode())
            resumed = run(f"{d}/c.npz")
            self.assertEqual(resumed.resumed_from, 6)
            self.assert_same(resumed, run(None))

    def test_crash_while_saving_keeps_the_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            checkpoint.save(f"{d}/c.npz", {"x": np.ones(3, "float32")}, {"done": 1})
            with mock.patch.object(os, "replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
                checkpoint.save(f"{d}/c.npz", {"x": np.zeros(3, "float32")}, {"done": 2})
            tree, meta = checkpoint.restore(f"{d}/c.npz", {"x": np.zeros(3, "float32")})
            self.assertEqual(meta["done"], 1)
            np.testing.assert_array_equal(tree["x"], np.ones(3))

    def test_mismatches_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            checkpoint.save(f"{d}/c.npz", {"x": np.ones(3, "float32")}, {})
            for template in ({"y": np.ones(3, "float32")}, {"x": np.ones(4, "float32")},
                             {"x": np.ones(3, "int32")}):
                with self.subTest(template=template), self.assertRaises(ValueError):
                    checkpoint.restore(f"{d}/c.npz", template)
            run(f"{d}/run.npz")
            params = model.from_torch(tiny().state_dict())
            with self.assertRaises(ValueError):
                runner.fit(make(alpha=4.0), params, split(24), split(8, 1), f"{d}/run.npz")

    def test_parity_gap_summary(self):
        summary = parity.gaps([1.0, 1.0, 1.0], [1.0, 1.0, 1.5])
        self.assertEqual(summary["max_loss_gap"], 0.5)
        self.assertEqual(summary["max_loss_gap_up_to_step"], {"1": 0.0})


if __name__ == "__main__":
    unittest.main()
