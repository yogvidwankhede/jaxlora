"""The committed numbers, configurations and documents must agree with each other."""
import glob
import os
import unittest

from jaxlora import config, report


class CommittedResultsTests(unittest.TestCase):
    def test_ablation_uses_the_learning_rates_chosen_on_the_dev_split(self):
        names = {"lora": "lora-qv-r8", "full": "full", "head": "head"}
        chosen = {names.get(k, f"lora-{k}"): v for k, v in report.best_rates(report.load_runs("results/lr")).items()}
        for run in config.load("configs/ablation.toml"):
            with self.subTest(run=run.name):
                self.assertEqual(run.train.learning_rate, chosen[run.name])

    def test_followup_runs_use_the_learning_rates_chosen_on_the_dev_split(self):
        for grid, final in (("bitfit", "bitfit_final"), ("rslora", "rslora_final"), ("data_lr", "data_efficiency")):
            chosen = report.best_rates(report.load_runs(f"results/followup/{grid}"))
            for run in config.load(f"configs/followup/{final}.toml"):
                with self.subTest(run=run.name, seed=run.seed):
                    key = run.name.replace("rslora-qv-", "rslora-")
                    self.assertEqual(run.train.learning_rate, chosen[key])

    def test_every_run_record_matches_its_configuration(self):
        for directory, path in (("results/lr", "configs/lr*.toml"), ("results/runs", "configs/ablation.toml"),
                                ("results/stability", "configs/stability.toml"),
                                *((f"results/followup/{d}", f"configs/followup/{p}.toml") for d, p in (
                                    ("bitfit", "bitfit"), ("bitfit_final", "bitfit_final"), ("rslora", "rslora"),
                                    ("rslora_final", "rslora_final"), ("data_lr", "data_efficiency_lr_*"),
                                    ("data_efficiency", "data_efficiency"), ("instability", "instability")))):
            expected = {(c.name, c.seed): c.fingerprint() for p in glob.glob(path) for c in config.load(p)}
            found = {(e["name"], e["seed"]): e["fingerprint"]
                     for entries in report.load_runs(directory).values() for e in entries}
            self.assertEqual(found, expected)

    def test_documents_show_the_tables_generated_from_the_results(self):
        generated = report.blocks("results")
        documents = {}
        for path in ("README.md", "docs/report.md"):
            with open(path) as f:
                documents[path] = f.read()
        for name, block in generated.items():
            begin, end = report.markers(name)
            holders = [p for p, text in documents.items() if begin in text]
            with self.subTest(table=name):
                self.assertTrue(holders, "no document shows this table")
                for path in holders:
                    self.assertIn(f"{begin}\n{block}{end}", documents[path])

    def test_no_local_paths_in_published_files(self):
        home = os.path.expanduser("~")
        for path in glob.glob("**/*.*", recursive=True):
            if path.endswith((".json", ".md", ".toml", ".py", ".yml")):
                with self.subTest(path=path), open(path) as f:
                    self.assertNotIn(home, f.read())


if __name__ == "__main__":
    unittest.main()
