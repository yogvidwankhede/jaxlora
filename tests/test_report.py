import tempfile
import unittest

from jaxlora import report


def entry(name, predictions, seed=0):
    labels = "0101010101"
    return {"name": name, "seed": seed, "labels": labels, "predictions": predictions, "trainable_parameters": 5,
            "accuracy": sum(a == b for a, b in zip(labels, predictions, strict=True)) / len(labels)}


class ReportTests(unittest.TestCase):
    def test_paired_interval(self):
        a, b = [entry("a", "0101010101")], [entry("b", "1101010101")]
        diff, low, high = report.paired_interval(a, b)
        self.assertAlmostEqual(diff, 0.1)
        self.assertGreaterEqual(low, 0.0)
        self.assertGreaterEqual(high, diff)
        self.assertEqual(report.paired_interval(a, a), (0.0, 0.0, 0.0))

    def test_table_is_embedded_between_the_markers(self):
        block = report.table({"full": [entry("full", "0101010101")], "head": [entry("head", "1111111111")]}, "full")
        self.assertIn("| `head` | 5 | 1 | 0.5000 |", block)
        with tempfile.NamedTemporaryFile("w+", suffix=".md") as f:
            begin, end = report.markers("results")
            f.write(f"a\n{begin}\nold\n{end}\nb\n")
            f.flush()
            self.assertTrue(report.embed(f.name, {"results": block}))
            self.assertFalse(report.embed(f.name, {"results": block}))
            f.seek(0)
            text = f.read()
        self.assertNotIn("old", text)
        self.assertTrue(text.startswith("a\n") and text.endswith("b\n"))


if __name__ == "__main__":
    unittest.main()
