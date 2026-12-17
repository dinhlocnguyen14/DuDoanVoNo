# Công dụng: Kiểm thử MLP, phân tích PD và tính tay.
# Hoạt động: Đối chiếu smoothing/gradient, bộ sáu mẫu, PCA/LDA và bảng/hình MLP.

"""Unit tests for B5+B6.5 runner (src/mlp_experiments.py), R2/R4 (src/pd_analysis.py), and B7 (src/hand_calc.py)."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.dashboard import load_experiments
from src.data_prep import TARGET, load_split
from src.hand_calc import select_b7_samples, verify_b7_2_mlp, verify_b7_3_pca_lda
from src.mlp import NumpyMLP
from src.pd_analysis import (
    SENSITIVE_COLUMNS,
    compute_mlp_gradient_input,
    evaluate_pd_accuracy,
    explain_mlp_gradient_input,
    plot_pd_diagnostics,
    remove_sensitive_features,
    sorting_smoothing_method,
    top_risk_explanations,
)


ROOT = Path(__file__).resolve().parents[1]


class TestR2AndR4PDAnalysis(unittest.TestCase):
    def test_sorting_smoothing_math_and_edge_cases(self):
        # 5 mau, n=1 -> cua so 3 mau, bo 1 mau moi dau -> con 3 diem ben trong
        pd_pred = np.array([0.9, 0.1, 0.5, 0.3, 0.7])
        y_true = np.array([1, 0, 0, 1, 1])
        # Sau khi sap xep theo pd_pred:
        # pd_sorted = [0.1, 0.3, 0.5, 0.7, 0.9]
        # y_sorted  = [0,   1,   0,   1,   1  ]
        pd_int, emp_p = sorting_smoothing_method(y_true, pd_pred, n=1)
        np.testing.assert_allclose(pd_int, [0.3, 0.5, 0.7])
        np.testing.assert_allclose(emp_p, [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0])

        # Edge cases: khong du mau (len <= 2*n) hoac PD ngoai [0, 1]
        with self.assertRaises(ValueError):
            sorting_smoothing_method(y_true, pd_pred, n=3)
        with self.assertRaises(ValueError):
            sorting_smoothing_method(y_true, np.array([-0.1, 0.2, 0.5, 0.7, 0.9]), n=1)

    def test_evaluate_pd_accuracy_and_plot_diagnostics(self):
        rng = np.random.default_rng(2033)
        pd_pred = rng.uniform(0.05, 0.95, size=600)
        y_true = (rng.uniform(0.0, 1.0, size=600) < pd_pred).astype(int)

        res = evaluate_pd_accuracy(y_true, pd_pred, n=25)
        self.assertEqual(res["n_total"], 600)
        self.assertEqual(res["n_smoothed"], 550)
        self.assertGreater(res["r2"], 0.85)
        self.assertAlmostEqual(res["slope_B"], 1.0, delta=0.2)
        self.assertAlmostEqual(res["intercept_A"], 0.0, delta=0.15)
        self.assertTrue(np.isfinite(res["brier"]))

        with tempfile.TemporaryDirectory() as tmpdir:
            out_png = Path(tmpdir) / "pd_diag.png"
            saved = plot_pd_diagnostics({"SynthMLP": res}, out_png)
            self.assertTrue(saved.exists())
            self.assertGreater(saved.stat().st_size, 1000)

    def test_remove_sensitive_features_preserves_id_and_target(self):
        df = pd.DataFrame(
            {
                "ID": [1, 2],
                "LIMIT_BAL": [50000, 100000],
                "SEX": [1, 2],
                "MARRIAGE": [1, 2],
                "AGE": [25, 40],
                TARGET: [0, 1],
            }
        )
        cleaned = remove_sensitive_features(df)
        for col in SENSITIVE_COLUMNS:
            self.assertNotIn(col, cleaned.columns)
            self.assertIn(col, df.columns)
        self.assertIn("ID", cleaned.columns)
        self.assertIn(TARGET, cleaned.columns)
        self.assertIn("LIMIT_BAL", cleaned.columns)

    def test_mlp_gradient_input_matches_finite_diff_and_top_risk_explanations(self):
        rng = np.random.default_rng(2033)
        X = rng.normal(loc=0.0, scale=1.0, size=(10, 4))
        y = rng.integers(0, 2, size=10).astype(np.float64)
        ids = np.arange(100, 110)
        feature_names = ["F0", "F1", "F2", "F3"]

        model = NumpyMLP(hidden_sizes=(6, 4), activation="tanh", init="xavier", epochs=2, seed=2033)
        model.fit(X, y)

        attr = compute_mlp_gradient_input(model, X, target="logit")
        self.assertEqual(attr.shape, X.shape)
        self.assertTrue(np.isfinite(attr).all())

        # Kiem chung sai phan huu han trung tam tren mau 0, dac trung 0
        eps = 1e-5
        X_plus = X[:1].copy()
        X_plus[0, 0] += eps
        _, cache_plus = model._forward(X_plus)
        z_plus = float(cache_plus["Z"][-1][0, 0])

        X_minus = X[:1].copy()
        X_minus[0, 0] -= eps
        _, cache_minus = model._forward(X_minus)
        z_minus = float(cache_minus["Z"][-1][0, 0])

        num_attr = ((z_plus - z_minus) / (2.0 * eps)) * X[0, 0]
        self.assertAlmostEqual(float(attr[0, 0]), float(num_attr), places=6)

        expl_df = explain_mlp_gradient_input(model, X[:3], feature_names, top_k=2)
        self.assertEqual(len(expl_df), 6)
        self.assertEqual(
            list(expl_df.columns),
            ["sample_idx", "rank", "feature", "value", "attribution", "direction"],
        )

        top_df = top_risk_explanations(model, X, ids, feature_names, top_n=3, top_k=2)
        self.assertEqual(len(top_df), 6)
        pd_all = model.predict_proba(X)
        expected_top_id = int(ids[int(np.argmax(pd_all))])
        self.assertEqual(int(top_df.iloc[0]["customer_id"]), expected_top_id)


class TestB7HandCalculations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train_df = load_split("train", ROOT / "data" / "processed")

    def test_select_b7_samples_is_deterministic_and_interleaved(self):
        ids1, feats1, X1, y1 = select_b7_samples(self.train_df, seed=2033)
        ids2, feats2, X2, y2 = select_b7_samples(self.train_df, seed=2033)

        np.testing.assert_array_equal(ids1, ids2)
        self.assertEqual(feats1, feats2)
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

        self.assertEqual(X1.shape, (6, 2))
        self.assertEqual(y1.tolist(), [1, 0, 1, 0, 1, 0])
        self.assertEqual(feats1, ["PAY_0", "PAY_2"])
        self.assertTrue(np.isfinite(X1).all())

    def test_verify_b7_2_mlp_reduces_loss_and_passes_fd_check(self):
        _, _, X_6x2, y_6 = select_b7_samples(self.train_df, seed=2033)
        res = verify_b7_2_mlp(X_6x2, y_6, eps=1e-5)

        self.assertLess(res["loss_after"], res["loss_before"])
        self.assertLessEqual(res["fd_abs_diff"], 1e-6)
        self.assertTrue(np.isfinite(res["dL_dW1"]).all())

    def test_verify_b7_3_pca_lda_outputs_are_valid_and_finite(self):
        _, _, X_6x2, y_6 = select_b7_samples(self.train_df, seed=2033)
        res = verify_b7_3_pca_lda(X_6x2, y_6)

        pca = res["pca"]
        self.assertGreaterEqual(pca["eigenvalues"][0], pca["eigenvalues"][1])
        self.assertAlmostEqual(float(np.sum(pca["explained_variance_ratio"])), 1.0, places=10)
        self.assertTrue(np.isfinite(pca["projected_all"]).all())

        lda = res["lda"]
        self.assertAlmostEqual(float(np.linalg.norm(lda["w"])), 1.0, places=10)
        self.assertEqual(lda["projections"].shape, (6,))
        self.assertTrue(np.isfinite(lda["projections"]).all())


class TestB5AndB65Artifacts(unittest.TestCase):
    def test_b5_tables_figures_and_streamlit_experiments_exist_and_load(self):
        tables_dir = ROOT / "results" / "tables"
        figures_dir = ROOT / "results" / "figures"
        exp_dir = ROOT / "results" / "experiments"

        gc_csv = tables_dir / "b5_gradient_check.csv"
        val_csv = tables_dir / "b5_val_experiments.csv"
        b65_csv = tables_dir / "b65_mlp_feature_sets.csv"
        if not val_csv.exists():
            self.skipTest("Run run_mlp.py first")

        gc_df = pd.read_csv(gc_csv)
        self.assertTrue((gc_df["rel_error"] <= 1e-6).all())
        self.assertGreaterEqual(gc_df["config"].nunique(), 2)

        val_df = pd.read_csv(val_csv)
        self.assertIn("init_zeros", set(val_df["experiment_id"]))
        self.assertIn("b5_mlp_sklearn_ref", set(val_df["experiment_id"]))
        zeros_auc = float(val_df.loc[val_df["experiment_id"] == "init_zeros", "roc_auc"].iloc[0])
        best_auc = float(val_df["roc_auc"].max())
        self.assertAlmostEqual(zeros_auc, 0.5, places=3)
        self.assertGreater(best_auc, 0.77)

        b65_df = pd.read_csv(b65_csv)
        self.assertEqual(len(b65_df), 4)
        self.assertTrue((b65_df["auc_ci_low"] <= b65_df["roc_auc"]).all())
        self.assertTrue((b65_df["roc_auc"] <= b65_df["auc_ci_high"]).all())

        self.assertTrue((figures_dir / "b5_learning_curves.png").exists())
        self.assertTrue((figures_dir / "b5_init_optimizer.png").exists())

        loaded, errors = load_experiments(ROOT)
        self.assertEqual(errors, [])
        self.assertIn("b5_mlp_best_numpy", loaded)
        self.assertIn("b5_mlp_sklearn_ref", loaded)
        self.assertIsNotNone(loaded["b5_mlp_best_numpy"].learning_curve)


if __name__ == "__main__":
    unittest.main()
