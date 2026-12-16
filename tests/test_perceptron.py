# Công dụng: Kiểm thử PLA/Pocket và kết luận khả tách.
# Hoạt động: Dùng dữ liệu biết trước nghiệm để kiểm tra cập nhật, bất biến và solver LP.

"""B4 algorithm contracts, including cases that distinguish PLA from Pocket."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from src.perceptron import PLA, Pocket, Perceptron, linear_separability


class PerceptronContracts(unittest.TestCase):
    def test_one_epoch_matches_manual_updates_including_zero(self):
        X = np.array([[2., 1.], [-1., -1.], [0., 1.]])
        y = np.array([1, -1, -1])
        model = PLA(max_epochs=1, shuffle=False, record_trace=True).fit(X, y)
        self.assertEqual([r["decision"] for r in model.trace_], [0., -2., 2.])
        self.assertEqual([r["updated"] for r in model.trace_], [True, False, True])
        np.testing.assert_array_equal(model.coef_, [2., 0.])
        self.assertEqual(model.intercept_, 0.)
        self.assertEqual(model.n_updates_, 2)
        self.assertEqual(model.train_errors_, 1)  # g=0 still wrong, despite loss=0
        self.assertEqual(model.history_[-1]["train_loss"], 0.)
        self.assertEqual(model.history_[0]["train_errors"], 3)
        self.assertEqual(model.status_, "max_epochs")

    def test_update_pocket_keeps_best_intermediate_not_last_iterate(self):
        X, y = np.array([[1.], [1.]]), np.array([1, -1])
        pla = PLA(max_epochs=1, shuffle=False).fit(X, y)
        pocket = Pocket(max_epochs=1, shuffle=False, pocket_check="update").fit(X, y)
        np.testing.assert_array_equal(pla.coef_, [0.])
        np.testing.assert_array_equal(pocket.coef_, [1.])
        self.assertEqual(pocket.intercept_, 1.)
        self.assertEqual(pocket.best_update_, 1)
        self.assertEqual(pocket.train_errors_, 1)
        np.testing.assert_array_equal(pocket.last_coef_, pla.coef_)
        # Same minimum appears repeatedly; strict improvement retains the first.
        repeated = Pocket(max_epochs=3, shuffle=False, pocket_check="update").fit(X, y)
        self.assertEqual(repeated.best_update_, 1)
        np.testing.assert_array_equal(repeated.coef_, pocket.coef_)

    def test_epoch_pocket_returns_best_train_checkpoint(self):
        rng = np.random.default_rng(5)
        X, y = rng.normal(size=(40, 3)), rng.choice([-1, 1], size=40)
        pla = PLA(max_epochs=12, seed=7).fit(X, y)
        pocket = Pocket(max_epochs=12, seed=7).fit(X, y)
        self.assertEqual(pla.update_digest_, pocket.update_digest_)
        self.assertEqual(pocket.train_errors_, min(r["current_train_errors"] for r in pocket.history_))
        self.assertTrue(np.all(np.diff([r["train_errors"] for r in pocket.history_]) <= 0))
        self.assertLessEqual(pocket.train_errors_, pla.train_errors_)
        np.testing.assert_array_equal(pocket.last_coef_, pla.coef_)

    def test_separable_data_converges_and_xor_does_not(self):
        X, y = np.array([[-2.], [-1.], [1.], [2.]]), np.array([-1, -1, 1, 1])
        for cls in [PLA, Pocket]:
            model = cls(max_epochs=30).fit(X, y)
            self.assertEqual(model.status_, "converged")
            self.assertEqual(model.train_errors_, 0)
            np.testing.assert_array_equal(model.predict(X), y)
        xor = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
        model = PLA(max_epochs=30).fit(xor, [-1, 1, 1, -1])
        self.assertEqual(model.status_, "max_epochs")
        self.assertGreater(model.train_errors_, 0)

    def test_learning_rate_positive_scaling_preserves_path(self):
        X = np.array([[2., 1.], [-1., -1.], [0., 1.], [1., 0.]])
        y = np.array([1, -1, -1, -1])
        for algorithm in ["pla", "pocket"]:
            base = Perceptron(algorithm=algorithm, max_epochs=8).fit(X, y)
            for eta in [0.125, 8.]:
                other = Perceptron(algorithm=algorithm, max_epochs=8, learning_rate=eta).fit(X, y)
                self.assertEqual(base.update_digest_, other.update_digest_)
                np.testing.assert_array_equal(other.coef_ / eta, base.coef_)
                self.assertEqual(other.intercept_ / eta, base.intercept_)
                np.testing.assert_array_equal(other.predict(X), base.predict(X))

    def test_validation_never_selects_pocket_weights(self):
        rng = np.random.default_rng(2)
        X, y = rng.normal(size=(40, 3)), rng.choice([-1, 1], size=40)
        a = Pocket(max_epochs=8).fit(X, y, X_val=X, y_val=y)
        b = Pocket(max_epochs=8).fit(X, y, X_val=X * 3, y_val=-y)
        np.testing.assert_array_equal(a.coef_, b.coef_)
        self.assertEqual(a.intercept_, b.intercept_)
        self.assertEqual(a.best_update_, b.best_update_)
        self.assertEqual(a.update_digest_, b.update_digest_)

    def test_reproducible_refit_and_fixed_order_ignores_seed(self):
        rng = np.random.default_rng(9)
        X, y = rng.normal(size=(30, 2)), rng.choice([-1, 1], size=30)
        model = PLA(max_epochs=6).fit(X, y)
        weights, bias, digest = model.coef_.copy(), model.intercept_, model.update_digest_
        model.fit(X, y)
        np.testing.assert_array_equal(model.coef_, weights)
        self.assertEqual(model.intercept_, bias)
        self.assertEqual(model.update_digest_, digest)
        a = PLA(max_epochs=6, shuffle=False, seed=1).fit(X, y)
        b = PLA(max_epochs=6, shuffle=False, seed=2).fit(X, y)
        np.testing.assert_array_equal(a.coef_, b.coef_)

    def test_invalid_inputs_and_numerical_divergence_are_explicit(self):
        for kwargs in [{"learning_rate": 0}, {"learning_rate": np.inf}, {"max_epochs": 0},
                       {"max_epochs": True}, {"algorithm": "bad"}, {"pocket_check": "val"},
                       {"seed": -1}, {"shuffle": "yes"}]:
            with self.assertRaises(ValueError):
                Perceptron(**kwargs)
        for X, y in [([[1], [2]], [0, 1]), ([[np.nan], [2]], [-1, 1]), ([], [])]:
            with self.assertRaises(ValueError):
                PLA().fit(X, y)
        with self.assertRaises(ValueError):
            PLA().decision_function([[1]])
        with self.assertRaises(ValueError):
            PLA().fit([[1]], [1], X_val=[[1]])
        with self.assertRaises(FloatingPointError):
            PLA(learning_rate=1e308).fit([[2.]], [1])


class SeparabilityContracts(unittest.TestCase):
    def test_lp_allows_negative_weights_and_bias(self):
        result = linear_separability([[1.], [2.]], [1, -1])
        self.assertEqual(result["conclusion"], "linearly_separable")
        self.assertGreaterEqual(result["minimum_margin"], 1 - 1e-7)

    def test_duplicate_contradiction_certifies_full_train_infeasibility(self):
        result = linear_separability([[1.], [2.], [1.]], [1, 1, -1])
        self.assertEqual(result["conclusion"], "not_linearly_separable")
        self.assertEqual(result["solver_status"], 2)
        self.assertEqual(result["opposite_label_duplicate_indices"], [0, 2])
        self.assertEqual(result["lp_constraints"], 2)

    def test_xor_lp_and_time_limit(self):
        X = [[0., 0.], [0., 1.], [1., 0.], [1., 1.]]
        y = [-1, 1, 1, -1]
        self.assertEqual(linear_separability(X, y)["conclusion"], "not_linearly_separable")
        with patch("src.perceptron.linprog", return_value=SimpleNamespace(status=1, success=False, message="Time limit")):
            self.assertEqual(linear_separability(X, y)["conclusion"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
