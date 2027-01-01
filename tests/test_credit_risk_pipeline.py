# Công dụng: Kiểm thử thẻ điểm và luồng đánh giá rủi ro.
# Hoạt động: Đối chiếu công thức/đầu ra, chống rò rỉ, ghi đè tệp và đánh giá Test lặp lại.

"""Independent algebra, leakage, artifact and final-evaluation guard checks."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.logistic_experiments import load_inputs, run_logistic
from src.mlp_experiments import build_b65_feature_sets, run_mlp
from src.perceptron_experiments import run_perceptron
from src.data_prep import FEATURE_COLUMNS, TARGET, load_split
from src.final_evaluation import _matches_code_digest, run_final, verify_frozen
from src.hand_calc import verify_b7_1_linear
from src.linear_features import LinearFeatureMap
from src.credit_risk_experiments import model_scores, paired_auc_difference, evaluate_bundle
from src.scorecard import Scorecard, _groups_iv

ROOT = Path(__file__).resolve().parents[1]


def synthetic_frame(n=200):
    rng = np.random.default_rng(2033)
    frame = pd.DataFrame({c: rng.uniform(1, 1000, n) for c in FEATURE_COLUMNS})
    for c in ["SEX", "EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
        frame[c] = rng.integers(1, 4, n)
    frame["ID"] = np.arange(n)
    frame[TARGET] = rng.integers(0, 2, n)
    return frame


class ScorecardContracts(unittest.TestCase):
    def test_odds_anchor_pdo_additivity_and_direction(self):
        frame = synthetic_frame()
        with threadpool_limits(limits=1):
            card = Scorecard(epochs=30).fit(frame, frame[TARGET])
        self.assertAlmostEqual(card.offset + card.factor * np.log(50), 600, places=12)
        self.assertAlmostEqual(card.factor * (np.log(100)-np.log(50)), 20, places=12)
        pd_pred = card.predict_proba(frame)
        expected = card.offset + card.factor*np.log((1-pd_pred)/pd_pred)
        np.testing.assert_allclose(card.score(frame), expected, atol=1e-10)
        parts = card.components(frame)
        np.testing.assert_allclose(parts.drop(columns="score").sum(axis=1), expected, atol=1e-10)
        self.assertTrue(np.all(np.diff(card.score(frame)[np.argsort(pd_pred)]) <= 1e-10))
        points = card.points_table()
        self.assertGreaterEqual(points.feature.nunique(), 8)
        self.assertTrue(card.bin_checks_.loc[card.bin_checks_.monotonic_required, "is_monotonic"].all())
        self.assertEqual(points.groupby("feature").total.sum().tolist(), [len(frame)]*10)
        for feature, bins in points.groupby("feature"):
            pg = (bins.good+.5)/(bins.good.sum()+.5*len(bins))
            pb = (bins.bad+.5)/(bins.bad.sum()+.5*len(bins))
            np.testing.assert_allclose(bins.woe, np.log(pg/pb))

    def test_unseen_values_and_scoring_do_not_change_fitted_state(self):
        train = synthetic_frame()
        with threadpool_limits(limits=1):
            card = Scorecard(epochs=5).fit(train, train[TARGET])
        before = joblib.hash(card)
        unseen = train.iloc[:5].copy()
        unseen["EDUCATION"], unseen["PAY_0"], unseen["LIMIT_BAL"] = 999, -99, 1e9
        scores = card.score(unseen)
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(before, joblib.hash(card))
        self.assertEqual(len(card.explain(unseen)), 15)

    def test_validation_labels_only_record_curves_not_fit_parameters(self):
        train = synthetic_frame()
        val = train.iloc[:20].copy()
        with threadpool_limits(limits=1):
            left = Scorecard(epochs=10).fit(train, train[TARGET], val=val, y_val=val[TARGET])
            right = Scorecard(epochs=10).fit(train, train[TARGET], val=val, y_val=1-val[TARGET])
        np.testing.assert_array_equal(left.model_.coef_, right.model_.coef_)
        self.assertEqual(left.model_.intercept_, right.model_.intercept_)
        self.assertEqual(left.binner_.woe_maps_, right.binner_.woe_maps_)
        self.assertTrue(np.isfinite([r["val_loss"] for r in left.model_.history_]).all())

    def test_monotone_merge_tie_breaker_prefers_higher_iv(self):
        # 3 bins where both increasing and decreasing merges retain 2 bins,
        # but decreasing direction preserves much higher predictive IV.
        low_iv_groups = [{"keys": ["b0"], "good": 10, "bad": 15}, {"keys": ["b1", "b2"], "good": 550, "bad": 550}]
        high_iv_groups = [{"keys": ["b0", "b1"], "good": 510, "bad": 65}, {"keys": ["b2"], "good": 50, "bad": 500}]
        chosen = max([low_iv_groups, high_iv_groups], key=lambda cand: (len(cand), _groups_iv(cand)))
        self.assertEqual(chosen, high_iv_groups)
        self.assertGreater(_groups_iv(high_iv_groups), 1.0)


class LinearIntegrationContracts(unittest.TestCase):
    def test_hand_gd_known_gradient_and_pla_zero_margin_update(self):
        X = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1]], dtype=float)
        y = np.array([1, 0, 1, 0, 1, 0])
        result = verify_b7_1_linear(X, y)
        np.testing.assert_allclose(result["gd"]["gradient"], [-.25, .25, 0])
        np.testing.assert_allclose(result["gd"]["parameters_after"], [.025, -.025, 0])
        self.assertAlmostEqual(result["gd"]["loss_before"], np.log(2))
        self.assertLess(result["gd"]["loss_after"], result["gd"]["loss_before"])
        self.assertTrue(result["pla_steps"][0]["updated"])
        self.assertEqual(result["pla_steps"][0]["signed_margin"], 0)
        np.testing.assert_allclose(result["pla_parameters_after"], [1, -1, 0])

    def test_feature_maps_match_person2_and_sensitive_columns_are_removed(self):
        with threadpool_limits(limits=1):
            _, frames, arrays, _ = load_inputs(ROOT / "data/processed", ROOT / "results", 2033)
            for kind, _, xt, xv in build_b65_feature_sets(frames, arrays):
                transform = LinearFeatureMap(kind).fit(frames["train"])
                np.testing.assert_allclose(transform.transform(frames["train"]), xt, atol=1e-12)
                np.testing.assert_allclose(transform.transform(frames["val"]), xv, atol=1e-12)
            reduced = LinearFeatureMap(exclude_sensitive=True).fit(frames["train"])
            altered = frames["val"].copy()
            altered[["SEX", "MARRIAGE", "AGE"]] = -999
            np.testing.assert_array_equal(reduced.transform(altered), reduced.transform(frames["val"]))
            self.assertFalse(any(c in reduced.selected_columns_ for c in ["SEX", "MARRIAGE", "AGE"]))

    def test_paired_bootstrap_uses_same_customers(self):
        y = np.tile([0, 1], 20)
        perfect, reverse = y.astype(float), 1-y.astype(float)
        identical = paired_auc_difference(y, perfect, perfect)
        self.assertEqual((identical["ci_low"], identical["ci_high"]), (0, 0))
        opposite = paired_auc_difference(y, perfect, reverse)
        self.assertEqual((opposite["ci_low"], opposite["ci_high"]), (1, 1))


class FinalEvaluationContracts(unittest.TestCase):
    def test_no_confirmation_never_opens_test(self):
        with patch("src.final_evaluation.load_split") as load:
            with self.assertRaises(ValueError):
                run_final(confirm_frozen=False)
            load.assert_not_called()

    def test_individual_runners_reject_execution_after_final_test_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory)
            (proc / "final_test_evaluation.json").write_text('{"status": "completed"}', encoding="utf-8")
            for runner in (run_logistic, run_perceptron, run_mlp):
                with self.subTest(runner=runner.__name__):
                    with self.assertRaisesRegex(ValueError, "Test evaluation was reserved"):
                        runner(processed_dir=proc, output_dir=proc, seed=2033)

    def test_crlf_and_lf_code_digest_compatibility(self):
        lf_bytes = b"line1\nline2\n"
        crlf_bytes = b"line1\r\nline2\r\n"
        crlf_sha = hashlib.sha256(crlf_bytes).hexdigest()
        lf_sha = hashlib.sha256(lf_bytes).hexdigest()
        self.assertTrue(_matches_code_digest(lf_bytes, crlf_sha, lf_sha))
        self.assertTrue(_matches_code_digest(crlf_bytes, lf_sha))
        self.assertFalse(_matches_code_digest(b"tampered\nline2\n", crlf_sha, lf_sha))

    def test_final_reads_once_and_rejects_repeat(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = synthetic_frame(120)
            pd.DataFrame(dict(split=["test"]*len(frame), position=np.arange(len(frame)), ID=frame.ID)).to_csv(root / "split_manifest.csv", index=False)
            freeze = {"bundle_sha256": "fixed", "thresholds": {"model": .2}}
            with patch("src.final_evaluation.verify_frozen", return_value=(freeze, {})), \
                 patch("src.final_evaluation.load_split", return_value=frame) as load, \
                 patch("src.final_evaluation.evaluate_bundle", return_value={}) as evaluate, \
                 patch("src.final_evaluation.write_report"):
                (root / "final").mkdir()
                state = run_final(processed_dir=root, results_dir=root, confirm_frozen=True)
                self.assertEqual(state["status"], "completed")
                load.assert_called_once_with("test", root, allow_test=True)
                evaluate.assert_called_once()
                with self.assertRaises(FileExistsError):
                    run_final(processed_dir=root, results_dir=root, confirm_frozen=True)
                self.assertEqual(load.call_count, 1)


@unittest.skipUnless((ROOT / "results/credit_risk_freeze.json").exists(), "Run run_credit_risk.py first")
class CreditRiskArtifacts(unittest.TestCase):
    def test_bundle_roundtrip_and_locked_costs(self):
        results = ROOT / "results"
        with threadpool_limits(limits=1):
            freeze, bundle = verify_frozen(ROOT / "data/processed", results)
            val = load_split("val", ROOT / "data/processed")
            costs = pd.read_csv(results / "tables/r3_costs_val.csv")
            for name, model in bundle["models"].items():
                scores = model_scores(model, val)
                saved = pd.read_csv(results / f"tables/credit_risk_{name}_val_predictions.csv")
                np.testing.assert_array_equal(saved.ID, val.ID)
                np.testing.assert_allclose(saved.score, scores, atol=1e-12)
                if name in bundle["thresholds"]:
                    row = costs[(costs.model == name) & (costs.policy == "val_optimal")].iloc[0]
                    self.assertAlmostEqual(row.threshold, freeze["thresholds"][name])
                    pred = scores >= freeze["thresholds"][name]
                    expected = 5*np.sum(~pred & val[TARGET].eq(1)) + np.sum(pred & val[TARGET].eq(0))
                    self.assertEqual(row.cost_total, expected)
            self.assertFalse(freeze["test_evaluated"])

    def test_evaluation_preserves_upstream_baseline_and_never_selects_thresholds(self):
        bundle = joblib.load(ROOT / "results/artifacts/credit_risk_bundle.joblib")
        val = load_split("val", ROOT / "data/processed").iloc[:150]
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            output = Path(directory)
            (output / "tables").mkdir()
            baseline = output / "tables/baseline_val_predictions.csv"
            baseline.write_bytes(b"upstream baseline must remain untouched")
            with patch("src.credit_risk_experiments.select_threshold_on_val", side_effect=AssertionError("No retuning during evaluation")), \
                 patch("src.credit_risk_experiments.bootstrap_auc", return_value={"ci_low": 0., "ci_high": 1.}), \
                 patch("src.credit_risk_experiments.paired_auc_difference", return_value={"auc_difference": 0.}):
                evaluate_bundle(bundle, val, output, split="val")
            self.assertEqual(baseline.read_bytes(), b"upstream baseline must remain untouched")
            self.assertTrue((output / "tables/credit_risk_baseline_val_predictions.csv").exists())

    def test_bundle_tampering_rejected_before_test(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "artifacts").mkdir()
            (out / "credit_risk_freeze.json").write_bytes((ROOT / "results/credit_risk_freeze.json").read_bytes())
            (out / "artifacts/credit_risk_bundle.joblib").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "bundle changed"):
                verify_frozen(ROOT / "data/processed", out)
