"""Lightweight checks that run with the standard library only.

    python -m unittest discover -s tests -v

The model-dependent test is skipped (not failed) if the fine-tuned model
has not been trained yet.
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


class TestResultsFiles(unittest.TestCase):
    def test_eval_results_are_consistent(self):
        path = ROOT / "results" / "eval_results.json"
        if not path.exists():
            self.skipTest("eval_results.json not generated yet")
        r = json.loads(path.read_text())
        self.assertTrue(0.0 <= r["accuracy"] <= 1.0)
        self.assertTrue(0.0 <= r["f1_binary"] <= 1.0)
        cm = r["confusion_matrix"]
        total = sum(sum(row) for row in cm)
        self.assertEqual(total, r["n_examples"])
        # accuracy implied by the confusion matrix must match the headline number
        correct = cm[0][0] + cm[1][1]
        self.assertAlmostEqual(correct / total, r["accuracy"], places=6)

    def test_training_summary_shape(self):
        path = ROOT / "results" / "training_summary.json"
        if not path.exists():
            self.skipTest("training_summary.json not generated yet")
        s = json.loads(path.read_text())
        self.assertEqual(s["base_model"], "distilbert-base-uncased")
        self.assertGreater(s["train_size"], 0)
        self.assertGreater(s["epochs"], 0)


class TestInference(unittest.TestCase):
    def test_predict_returns_labels(self):
        model_dir = ROOT / "outputs" / "distilbert-sst2"
        if not model_dir.exists():
            self.skipTest("fine-tuned model not present")
        from inference import SentimentClassifier

        clf = SentimentClassifier(str(model_dir))
        out = clf.predict(["A wonderful film.", "A terrible film."])
        self.assertEqual(len(out), 2)
        for row in out:
            self.assertIn(row["label"], ("positive", "negative"))
            self.assertTrue(0.0 <= row["confidence"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
