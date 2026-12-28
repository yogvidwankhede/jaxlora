import json
import tempfile
import unittest

from jaxlora import config, report, reproduce


class ReproduceTests(unittest.TestCase):
    def test_smoke_mode_shrinks_every_run_and_keeps_two_per_file(self):
        configs = reproduce.shrink(config.load("configs/ablation.toml"))
        self.assertEqual(len(configs), 2)
        for c in configs:
            self.assertEqual(c.data.train_size, reproduce.SMOKE_ROWS)

    def test_stages_cover_every_committed_config(self):
        covered = {path for name in reproduce.DEFAULT_STAGES for path in reproduce.STAGES[name]}
        self.assertEqual(covered, {"configs/lr.toml", "configs/lr_lora.toml", "configs/ablation.toml",
                                   "configs/stability.toml", "configs/parity.toml", "configs/parity_full.toml",
                                   "configs/bench.toml"})

    def test_followup_stage_reruns_the_final_followup_configs_and_is_opt_in(self):
        self.assertNotIn("followup", reproduce.DEFAULT_STAGES)
        self.assertEqual(set(reproduce.STAGES), {*reproduce.DEFAULT_STAGES, "followup"})
        for path in reproduce.STAGES["followup"]:
            self.assertEqual({c.data.eval_split for c in config.load(path)}, {"validation"})

    def test_reproduced_runs_are_set_against_committed_ones(self):
        with open("results/runs/head-seed0.json") as f:
            entry = json.load(f)
        with tempfile.TemporaryDirectory() as d:
            flipped = "1" if entry["predictions"][0] == "0" else "0"
            entry["predictions"] = flipped + entry["predictions"][1:]
            with open(f"{d}/head-seed0.json", "w") as f:
                json.dump(entry, f)
            text = report.against("results/runs", d)
        self.assertIn("| `head` | 0 |", text)
        self.assertIn("| 1 |", text)


if __name__ == "__main__":
    unittest.main()
