# Công dụng: Kiểm thử đầu ra thực nghiệm Logistic đã lưu.
# Hoạt động: Đọc trọng số, dự đoán và bảng B3 để kiểm tra ID, chỉ số và đối chứng.

"""Read-back validation of real B3 outputs, identities and saved model parameters."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

<<<<<<< HEAD:tests/test_b3_artifacts.py
from src.b3_logistic_gd import load_inputs
=======
from src.logistic_experiments import load_inputs
>>>>>>> fafbc1302d3f90883b927cbd9cd8b98932846e1c:tests/test_logistic_artifacts.py
from src.dashboard import load_experiments
from src.data_prep import FEATURE_COLUMNS, NUMERIC_COLUMNS
from src.optim_linear import sigmoid

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT / "results/b3_run_metadata.json").exists(), "Run run_logistic.py first")
class B3Artifacts(unittest.TestCase):
    def test_all_experiments_load_and_saved_weights_reproduce_predictions(self):
        original = pd.read_csv
        reads = []

        def checked(path, *args, **kwargs):
            reads.append(str(path))
            return original(path, *args, **kwargs)

        with patch("pandas.read_csv", side_effect=checked):
            _, frames, standard, _ = load_inputs(ROOT / "data/processed", ROOT / "results", 2033)
            experiments, errors = load_experiments(ROOT)
        self.assertFalse(errors, errors)
        self.assertFalse(any(Path(path).name == "test.csv" for path in reads))
        encoder = joblib.load(ROOT / "results/artifacts/b3_woe_encoder.joblib")
        matrices = {"standardized": standard["val"],
                    "unscaled": np.column_stack([frames["val"][NUMERIC_COLUMNS].to_numpy(),
                                                  standard["val"][:, len(NUMERIC_COLUMNS):]]),
                    "woe": encoder.transform(frames["val"][FEATURE_COLUMNS])}
        summary = pd.read_csv(ROOT / "results/tables/b3_experiments.csv")
        for experiment_id in summary.experiment_id:
            self.assertIn(experiment_id, experiments)
            exp = experiments[experiment_id]
            with np.load(ROOT / "results/experiments" / experiment_id / "parameters.npz", allow_pickle=False) as params:
                scores = sigmoid(matrices[exp.metadata["feature_set"]] @ params["weights"] + params["bias"])
            np.testing.assert_allclose(scores, exp.predictions.pd, atol=1e-12, rtol=1e-12)
            self.assertEqual(len(scores), 6000)

    def test_gradient_reference_and_momentum_comparison_evidence(self):
        checks = pd.read_csv(ROOT / "results/tables/b3_gradient_checks.csv")
        self.assertEqual(len(checks), 4)
        self.assertTrue((checks.relative_error <= 1e-6).all())
        comparison = pd.read_csv(ROOT / "results/tables/b3_sklearn_comparison.csv")
        self.assertEqual(set(comparison.feature_set), {"standardized", "woe"})
        self.assertTrue(comparison.within_0_005.all())
        self.assertTrue(comparison.reference_converged.all())
        updates = pd.read_csv(ROOT / "results/tables/b3_momentum_updates.csv")
        self.assertEqual(len(updates), 8)
        self.assertTrue((updates.gd_update_budget == updates.momentum_update_budget).all())
        meta = json.loads((ROOT / "results/b3_run_metadata.json").read_text(encoding="utf-8"))
        self.assertFalse(meta["test_used_for_training_or_evaluation"])
        self.assertTrue(meta["reference_comparisons_passed"])


if __name__ == "__main__":
    unittest.main()
