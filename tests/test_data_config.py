import glob
import unittest

import numpy as np

from jaxlora import config, data
from tests.util import split


def small(**train):
    return config.from_dict({"data": {"max_length": 12, "buckets": [4, 8, 12], "group_window": 3},
                             "train": {"batch_size": 4, "epochs": 2, **train}})


class ConfigTests(unittest.TestCase):
    def test_every_committed_config_loads(self):
        for path in glob.glob("configs/**/*.toml", recursive=True):
            with self.subTest(path=path):
                self.assertTrue(config.load(path))

    def test_mistakes_are_rejected(self):
        for bad in ({"model": {"rnak": 8}}, {"model": {"targets": ["nope"]}}, {"model": {"method": "x"}},
                    {"model": {"rank": 8.5}}, {"data": {"buckets": [16]}}, {"sead": 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                config.from_dict(bad)

    def test_fingerprint_tracks_what_changes_training_only(self):
        a = config.from_dict({"name": "a"})
        same = config.from_dict({"name": "b", "train": {"checkpoint_every": 5}})
        self.assertEqual(a.fingerprint(), same.fingerprint())
        self.assertNotEqual(a.fingerprint(), config.from_dict({"seed": 1}).fingerprint())


class BatchingTests(unittest.TestCase):
    def test_every_row_appears_once_per_epoch(self):
        order = data.train_order(split(50), small())
        self.assertEqual(len(order), 2 * 13)
        np.testing.assert_array_equal(np.bincount(np.concatenate(order)), np.full(50, 2))

    def test_order_depends_only_on_the_seed(self):
        a, b = data.train_order(split(50), small()), data.train_order(split(50), small())
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)

    def test_padding_is_cut_to_a_bucket_without_losing_tokens(self):
        s = split(50)
        for index in data.train_order(s, small()):
            ids, mask, _ = data.pad_batch(s, index, (4, 8, 12))
            self.assertIn(ids.shape[1], (4, 8, 12))
            self.assertEqual(int(mask.sum()), int(s.mask[index].sum()))

    def test_eval_batches_cover_every_row(self):
        seen = np.concatenate([i for i, _, _ in data.eval_batches(split(11), small())])
        np.testing.assert_array_equal(np.sort(seen), np.arange(11))


if __name__ == "__main__":
    unittest.main()
