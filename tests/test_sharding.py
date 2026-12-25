import json
import os
import subprocess
import sys
import unittest


class SimulatedShardingTests(unittest.TestCase):
    """Correctness only: the 8 devices are XLA host threads, so nothing here says anything about speed."""

    def test_sharded_training_matches_one_device(self):
        env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=8", "JAX_PLATFORMS": "cpu"}
        child = subprocess.run([sys.executable, "-m", "tests.sharded_check"], capture_output=True, env=env, text=True)
        self.assertEqual(child.returncode, 0, child.stderr)
        report = json.loads(child.stdout.splitlines()[-1])
        self.assertEqual(report["devices"], 8)
        self.assertEqual(len(report["cases"]), 6)
        for case in report["cases"]:
            with self.subTest(method=case["method"], mesh=case["mesh"]):
                data, model = case["mesh"]
                self.assertLess(case["loss_gap"], 1e-5)
                self.assertLess(case["weight_gap"], 1e-4)
                self.assertEqual(case["batch_shard_rows"], [16 // data])
                self.assertEqual(case["ffn_shard_shape"], [[48, 24 // model]])
                self.assertGreater(case["all_reduce"], 0)


if __name__ == "__main__":
    unittest.main()
