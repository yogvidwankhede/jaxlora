import tempfile
import unittest
from unittest import mock

from jaxlora import config, data, model, runner, sweep
from tests.util import split, tiny


class SweepTests(unittest.TestCase):
    def test_each_model_gets_its_own_weights_and_finished_runs_are_skipped(self):
        configs = [config.from_dict({"name": name, "model": {"name": name, "rank": 2},
                                     "data": {"max_length": 12, "buckets": [12]}, "train": {"batch_size": 4}})
                   for name in ("a", "b")]
        params = model.from_torch(tiny().state_dict())
        loads = mock.Mock(return_value=params)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(runner, "load_encoder", loads), \
                mock.patch.object(data, "load", return_value=(split(8), split(4, 1))):
            sweep.sweep(configs, d, checkpoints=d)
            self.assertEqual([c.args[0].model.name for c in loads.call_args_list], ["a", "b"])
            sweep.sweep(configs, d, checkpoints=d)
            self.assertEqual(loads.call_count, 2)


if __name__ == "__main__":
    unittest.main()
