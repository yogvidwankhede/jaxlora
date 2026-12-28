"""The places meant to be extended: methods, scaling, tasks and run comparison."""
import dataclasses
import glob
import json
import tempfile
import unittest

import jax
import numpy as np

from jaxlora import config, data, model, report, runner, torch_ref, train
from tests.util import IDS, LABELS, MASK, split, tiny


class FingerprintTests(unittest.TestCase):
    def test_fields_added_later_do_not_orphan_committed_results(self):
        for path in ("results/runs/full-seed0.json", "results/runs/lora-qv-r1-seed2.json"):
            with open(path) as f:
                saved = json.load(f)
            self.assertEqual(config.from_dict(saved["config"]).fingerprint(), saved["fingerprint"])

    def test_new_fields_change_the_fingerprint_when_used(self):
        base = config.from_dict({})
        self.assertNotEqual(base.fingerprint(), config.from_dict({"model": {"scaling": "rslora"}}).fingerprint())


class ScalingTests(unittest.TestCase):
    def test_scale_follows_the_chosen_rule(self):
        self.assertEqual(config.from_dict({"model": {"rank": 4}}).model.scale, 4.0)
        self.assertEqual(config.from_dict({"model": {"rank": 4, "scaling": "rslora"}}).model.scale, 8.0)
        with self.assertRaises(ValueError):
            config.from_dict({"model": {"scaling": "nope"}})


class MethodRegistryTests(unittest.TestCase):
    def test_a_registered_method_is_a_valid_config_value(self):
        model.METHODS["mine"] = lambda params, r, rank, targets: {}
        try:
            self.assertEqual(config.from_dict({"model": {"method": "mine"}}).model.method, "mine")
        finally:
            del model.METHODS["mine"]
        with self.assertRaises(ValueError):
            config.from_dict({"model": {"method": "mine"}})

    def test_bitfit_trains_only_biases_and_matches_pytorch(self):
        torch_model = tiny()
        params = model.from_torch(torch_model.state_dict())
        c = config.from_dict({"model": {"method": "bitfit"}, "train": {"learning_rate": 1e-2, "schedule": "constant"}})
        init = model.init_trainable(params, "bitfit", 1, c.model.targets, 0)
        self.assertTrue(init["encoder"])
        self.assertTrue(all(name.endswith(".bias") for name in init["encoder"]))
        optimizer = train.make_optimizer(c, 5)
        step = jax.jit(train.step_fn(optimizer, c.model.scale))
        trainable, state, losses = init, optimizer.init(init), []
        for _ in range(5):
            trainable, state, loss = step(trainable, state, params, IDS, MASK, LABELS)
            losses.append(float(loss))
        _, torch_losses = torch_ref.train_and_predict(torch_model, init, [1e-2] * 5, [(IDS, MASK, LABELS)] * 5, [],
                                                      c.model.scale)
        np.testing.assert_allclose(losses, torch_losses, atol=2e-5)
        np.testing.assert_array_equal(torch_model.state_dict()["transformer.layer.0.ffn.lin1.weight"].numpy(),
                                      params["transformer.layer.0.ffn.lin1.weight"])


class TaskRegistryTests(unittest.TestCase):
    def test_unknown_task_is_rejected_and_registered_task_accepted(self):
        with self.assertRaises(ValueError):
            config.from_dict({"data": {"task": "mine"}})
        data.TASKS["mine"] = data.Task("some/dataset", None, ("text",), "label", "validation")
        try:
            self.assertEqual(config.from_dict({"data": {"task": "mine"}}).data.task, "mine")
        finally:
            del data.TASKS["mine"]


class CompareTests(unittest.TestCase):
    def test_compare_two_committed_runs(self):
        line = report.compare("results/runs", "full", "head")
        self.assertIn("full minus head", line)
        self.assertIn("+7.1", line)
        self.assertIn("+7.1", report.compare("results/runs", "full", "head", "results/runs"))


class FigureTests(unittest.TestCase):
    def test_committed_figure_is_generated_from_the_committed_results(self):
        svg = report.figure(report.load_runs("results/runs"), "full")
        self.assertEqual(svg.count("<circle"), 9)
        with open("docs/ablation.svg") as f:
            self.assertEqual(f.read(), svg)

class FollowupExperimentTests(unittest.TestCase):
    def test_every_kind_of_followup_run_trains_checkpoints_and_resumes(self):
        kinds = {}
        for path in glob.glob("configs/followup/*.toml"):
            for c in config.load(path):
                kinds[c.model.method, c.model.scaling, c.model.rank] = c
        self.assertIn("bitfit", {k[0] for k in kinds})
        self.assertIn("rslora", {k[1] for k in kinds})
        params = model.from_torch(tiny().state_dict())
        for kind, c in kinds.items():
            small = dataclasses.replace(c, train=dataclasses.replace(c.train, epochs=1, batch_size=4,
                                                                      checkpoint_every=2))
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                first = runner.fit(small, params, split(12), split(4, 1), f"{d}/c.npz")
                again = runner.fit(small, params, split(12), split(4, 1), f"{d}/c.npz")
                self.assertEqual(again.resumed_from, 2)
                self.assertEqual(first.losses, again.losses)


if __name__ == "__main__":
    unittest.main()
