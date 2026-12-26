# Công dụng: Kiểm thử xử lý dữ liệu và công thức đánh giá.
# Hoạt động: Dùng dữ liệu biết trước kết quả để kiểm tra chia tập, chỉ số và chi phí.

"""Meaningful contracts: leakage, customer separation, tied scores and cost rules."""

import tempfile
import unittest

import numpy as np
import pandas as pd

from src.data_prep import (CATEGORICAL_COLUMNS, FEATURE_COLUMNS, NUMERIC_COLUMNS, TARGET,
                           clean_features, load_split, make_preprocessor, split_data)
from src.evaluate import (binary_metrics, bootstrap_auc, metrics_by_group,
                          select_threshold_on_val, threshold_curve)


class DataContracts(unittest.TestCase):
    def test_deterministic_disjoint_stratified_split(self):
        frame = pd.DataFrame({"ID": np.arange(1000), TARGET: np.tile([0, 0, 0, 0, 1], 200)})
        first, second = split_data(frame, 2033), split_data(frame, 2033)
        self.assertEqual([len(first[s]) for s in first], [600, 200, 200])
        for name in first:
            pd.testing.assert_frame_equal(first[name], second[name])
            self.assertEqual(first[name][TARGET].mean(), 0.2)
        self.assertEqual(len(set().union(*(set(f.ID) for f in first.values()))), 1000)

    def test_preprocessing_never_learns_validation_statistics_or_categories(self):
        train = pd.DataFrame({column: [1, 2, 3, 4] for column in FEATURE_COLUMNS})
        val = pd.DataFrame({column: [99999] for column in FEATURE_COLUMNS})
        transform = make_preprocessor().fit(train)
        before = transform.named_transformers_["numeric"].mean_.copy()
        transformed = transform.transform(val)
        np.testing.assert_equal(before, np.full(len(NUMERIC_COLUMNS), 2.5))
        np.testing.assert_equal(transform.named_transformers_["numeric"].mean_, before)
        self.assertTrue(np.isfinite(transformed).all())
        self.assertTrue((transformed[:, len(NUMERIC_COLUMNS):] == 0).all())
        for categories in transform.named_transformers_["categorical"].categories_:
            self.assertNotIn(99999, categories)
        self.assertTrue(all("ID" not in name for name in transform.get_feature_names_out()))

    def test_cleaning_preserves_uninterpreted_payment_codes(self):
        raw = pd.DataFrame({"EDUCATION": [0, 5, 6, 4], "PAY_0": [-2, 0, -1, 2]})
        clean = clean_features(raw)
        self.assertEqual(clean.EDUCATION.tolist(), [0, 0, 0, 4])
        self.assertEqual(clean.PAY_0.tolist(), raw.PAY_0.tolist())
        self.assertEqual(raw.EDUCATION.tolist(), [0, 5, 6, 4])

    def test_test_access_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "reserved"):
                load_split("test", folder)


class EvaluationContracts(unittest.TestCase):
    def test_known_confusion_cost_and_probability_metrics(self):
        result = binary_metrics([0, 0, 1, 1], [0.1, 0.8, 0.4, 0.9])
        self.assertEqual([result[k] for k in ["tp", "fp", "fn", "tn"]], [1, 1, 1, 1])
        self.assertEqual(result["cost_total"], 6)
        self.assertAlmostEqual(result["roc_auc"], 0.75)
        self.assertAlmostEqual(result["gini"], 0.5)
        self.assertAlmostEqual(result["ks"], 0.5)
        self.assertAlmostEqual(result["brier"], 0.255)

    def test_constant_scores_have_no_ranking_power(self):
        result = binary_metrics([0, 0, 1, 1], [0.2] * 4)
        self.assertEqual(result["roc_auc"], 0.5)
        self.assertEqual(result["ks"], 0.0)

    def test_ks_reports_separation_while_auc_reports_reversed_direction(self):
        result = binary_metrics([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])
        self.assertEqual(result["roc_auc"], 0.0)
        self.assertEqual(result["ks"], 1.0)
        with self.assertRaises(ValueError):
            threshold_curve([0, 0], [0.1, 0.2])

    def test_threshold_candidates_match_brute_force_with_ties_and_endpoints(self):
        y = np.array([0, 1, 0, 1, 0, 1])
        pd_values = np.array([0.0, 0.2, 0.2, 0.8, 1.0, 1.0])
        threshold, curve = select_threshold_on_val(y, pd_values)
        for row in curve.itertuples():
            metrics = binary_metrics(y, pd_values, threshold=row.threshold)
            self.assertEqual(metrics["cost_total"], row.cost_total)
            self.assertAlmostEqual(metrics["flag_rate"], row.flag_rate)
        self.assertEqual(binary_metrics(y, pd_values, threshold=threshold)["cost_total"], curve.cost_total.min())
        self.assertEqual(curve.flag_rate.min(), 0)
        self.assertEqual(curve.flag_rate.max(), 1)

    def test_perceptron_scores_are_not_treated_as_pd(self):
        result = binary_metrics([0, 1], [-2, 3], threshold=0, probabilities=False)
        self.assertEqual(result["roc_auc"], 1)
        self.assertIsNone(result["brier"])
        self.assertIsNone(result["log_loss"])
        with self.assertRaises(ValueError):
            binary_metrics([0, 1], [-2, 3])

    def test_single_class_group_has_undefined_auc_and_miss_rate(self):
        rows = metrics_by_group([0, 0, 1, 1], [0.2, 0.3, 0.7, 0.8], [1, 1, 2, 2], threshold=0.5)
        self.assertTrue(pd.isna(rows.iloc[0].roc_auc))
        self.assertTrue(pd.isna(rows.iloc[0].miss_rate))

    def test_bootstrap_is_reproducible_and_perfect_ranking_has_unit_ci(self):
        first = bootstrap_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], seed=2033)
        second = bootstrap_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], seed=2033)
        self.assertEqual(first, second)
        self.assertEqual((first["ci_low"], first["ci_high"]), (1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
