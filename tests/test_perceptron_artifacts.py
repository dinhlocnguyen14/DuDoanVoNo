# Công dụng: Kiểm thử đầu ra thực nghiệm PLA/Pocket.
# Hoạt động: Tái tạo dự đoán từ trọng số và kiểm tra nhiều seed, đường lỗi, learning rate.

"""Read-back checks for the real B4 outputs, including the shared dashboard schema."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.logistic_experiments import load_inputs
from src.data_prep import NUMERIC_COLUMNS, TARGET
from src.dashboard import validate_experiment

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT / "results/b4_run_metadata.json").exists(), "Run run_perceptron.py first")
class B4Artifacts(unittest.TestCase):
    def test_saved_parameters_predictions_metrics_and_train_only_reads(self):
        reads, original = [], pd.read_csv

        def checked(path, *args, **kwargs):
            reads.append(str(path))
            return original(path, *args, **kwargs)

        with threadpool_limits(limits=1), patch("pandas.read_csv", side_effect=checked):
            _, frames, standard, _ = load_inputs(ROOT / "data/processed", ROOT / "results", 2033)
            pca = joblib.load(ROOT / "results/artifacts/b4_pca2.joblib")
            summary = pd.read_csv(ROOT / "results/tables/b4_experiments.csv")
            for record in summary.to_dict("records"):
                folder = ROOT / "results/experiments" / record["experiment_id"]
                meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
                predictions = pd.read_csv(folder / "predictions.csv")
                metrics = pd.read_csv(folder / "metrics.csv").iloc[0].to_dict()
                exp = validate_experiment(meta, metrics, predictions)
                self.assertIsNone(exp.metrics["log_loss"])
                self.assertIsNone(exp.metrics["brier"])
                self.assertEqual(meta["seed"], 2033)
                self.assertEqual(meta["training_seed"], record["training_seed"])
                with np.load(folder / "parameters.npz", allow_pickle=False) as params:
                    for split in ["train", "val"]:
                        matrix = standard[split]
                        if record["feature_set"] == "unscaled":
                            matrix = np.column_stack([frames[split][NUMERIC_COLUMNS].to_numpy(), matrix[:, len(NUMERIC_COLUMNS):]])
                        elif record["feature_set"] == "pca2":
                            matrix = pca.transform(matrix)
                        scores = matrix @ params["weights"] + params["bias"]
                        if split == "val":
                            np.testing.assert_allclose(scores, predictions.decision, rtol=1e-12, atol=1e-10)
                        else:
                            errors = int(np.sum((2 * frames[split][TARGET].to_numpy() - 1) * scores <= 0))
                            self.assertEqual(errors, record["train_errors"])
                curve = pd.read_csv(folder / "learning_curve.csv")
                self.assertEqual(curve.iloc[-1].train_errors, record["train_errors"])
                if record["algorithm"] == "pocket":
                    self.assertTrue(np.all(np.diff(curve.train_errors) <= 0))
        self.assertFalse(any(Path(path).name == "test.csv" for path in reads))

    def test_five_seeds_controls_and_invariance(self):
        summary = pd.read_csv(ROOT / "results/tables/b4_experiments.csv")
        for representation in ["standardized", "unscaled"]:
            for algorithm in ["pla", "pocket"]:
                group = summary[(summary.feature_set == representation) & (summary.algorithm == algorithm)]
                self.assertEqual(set(group[group.order == "shuffle"].training_seed), set(range(2033, 2038)))
                self.assertEqual(len(group[group.order == "fixed"]), 1)
        checks = pd.read_csv(ROOT / "results/tables/b4_learning_rate_invariance.csv")
        self.assertEqual(len(checks), 12)
        self.assertTrue(checks.passed.all())
        metadata = json.loads((ROOT / "results/b4_run_metadata.json").read_text(encoding="utf-8"))
        self.assertFalse(metadata["test_used_for_training_or_evaluation"])
        comparison = pd.read_csv(ROOT / "results/tables/b4_model_comparison.csv")
        self.assertEqual(metadata["mlp_comparison_available"], bool(comparison.model.eq("mlp_numpy").any()))


if __name__ == "__main__":
    unittest.main()
