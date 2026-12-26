# Công dụng: Kiểm thử Logistic và mã hóa WoE nền.
# Hoạt động: Đối chiếu cập nhật, sai phân hữu hạn, thư viện và tính độc lập của Val.

"""Numerical, optimization and leakage contracts for B3."""

import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression as SklearnLogistic
from threadpoolctl import threadpool_limits

from src.optim_linear import LogisticRegression, gradient_check, loss_gradient, sigmoid
from src.woe import WoEEncoder


class LogisticContracts(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[1., 2.], [-1., 0.], [0., -2.], [2., 1.], [-2., 1.]])
        self.y = np.array([1., 0., 0., 1., 0.])

    def test_finite_differences_all_parameters_with_and_without_l2(self):
        for penalty in [0., 0.3]:
            result = gradient_check(self.X, self.y, np.array([0.2, -0.4]), 0.3, penalty)
            self.assertTrue(result["passed"])
            self.assertLess(result["relative_error"], 1e-8)

    def test_stable_extreme_logits_and_unpenalized_bias(self):
        np.testing.assert_array_equal(sigmoid([-1000., 0., 1000.]), [0., 0.5, 1.])
        loss, gw, gb = loss_gradient(np.array([[1000.], [-1000.]]), [0, 1], [1.], 0., 0.)
        self.assertEqual(loss, 1000.)
        self.assertEqual(gw[0], 1000.)
        self.assertEqual(gb, 0.)
        base = loss_gradient(self.X, self.y, [0.2, -0.4], 2., 0.)
        penalized = loss_gradient(self.X, self.y, [0.2, -0.4], 2., 0.3)
        self.assertAlmostEqual(penalized[0] - base[0], 0.3 * 0.2 / 2)
        np.testing.assert_allclose(penalized[1] - base[1], 0.3 * np.array([0.2, -0.4]))
        self.assertEqual(penalized[2], base[2])

    def test_first_gd_step_matches_hand_calculation(self):
        model = LogisticRegression(l2=0., learning_rate=0.1, max_epochs=1).fit(self.X, self.y)
        residual = 0.5 - self.y
        np.testing.assert_allclose(model.coef_, -0.1 * self.X.T @ residual / len(self.y))
        self.assertAlmostEqual(model.intercept_, -0.1 * residual.mean())
        self.assertLess(model.history_[-1]["train_loss"], model.history_[0]["train_loss"])

    def test_momentum_second_step_uses_previous_velocity(self):
        first = LogisticRegression(l2=0.2, learning_rate=0.1, max_epochs=1).fit(self.X, self.y)
        _, initial_gw, initial_gb = loss_gradient(self.X, self.y, [0., 0.], 0., 0.2)
        _, gw, gb = loss_gradient(self.X, self.y, first.coef_, first.intercept_, 0.2)
        momentum = LogisticRegression(optimizer="momentum", l2=0.2, learning_rate=0.1,
                                      momentum=0.8, max_epochs=2).fit(self.X, self.y)
        np.testing.assert_allclose(momentum.coef_, first.coef_ - 0.1 * (0.8 * initial_gw + gw))
        self.assertAlmostEqual(momentum.intercept_, first.intercept_ - 0.1 * (0.8 * initial_gb + gb))

    def test_stochastic_order_is_reproducible_and_tail_is_used(self):
        for algorithm, expected_updates in [("sgd", 15), ("mini_batch", 9)]:
            options = dict(optimizer=algorithm, batch_size=2, max_epochs=3, seed=12)
            a = LogisticRegression(**options).fit(self.X, self.y)
            b = LogisticRegression(**options).fit(self.X, self.y)
            np.testing.assert_array_equal(a.coef_, b.coef_)
            self.assertEqual(a.intercept_, b.intercept_)
            self.assertEqual(a.n_updates_, expected_updates)
            self.assertEqual(a.samples_seen_, 15)

    def test_validation_labels_do_not_change_fitted_parameters(self):
        for optimizer in ["gd", "sgd", "mini_batch", "momentum"]:
            a = LogisticRegression(optimizer=optimizer, max_epochs=4).fit(self.X, self.y, X_val=self.X, y_val=self.y)
            b = LogisticRegression(optimizer=optimizer, max_epochs=4).fit(self.X, self.y, X_val=self.X, y_val=1-self.y)
            np.testing.assert_array_equal(a.coef_, b.coef_)
            self.assertEqual(a.intercept_, b.intercept_)
            self.assertNotEqual(a.history_[-1]["val_loss"], b.history_[-1]["val_loss"])

    def test_matches_sklearn_with_equivalent_penalty(self):
        rng = np.random.default_rng(83)
        X = rng.normal(size=(180, 4))
        y = rng.binomial(1, sigmoid(X @ np.array([1., -2., 0.5, 0.2]) + 0.7))
        with threadpool_limits(limits=1):
            own = LogisticRegression(optimizer="momentum", l2=0.07, max_epochs=2000,
                                     learning_rate=0.1, tol=1e-9).fit(X, y)
            reference = SklearnLogistic(C=1/(len(y)*0.07), l1_ratio=0, solver="lbfgs", tol=1e-11, max_iter=1000).fit(X, y)
        np.testing.assert_allclose(own.coef_, reference.coef_[0], atol=2e-6)
        self.assertAlmostEqual(own.intercept_, reference.intercept_[0], places=6)
        np.testing.assert_allclose(own.predict_proba(X), reference.predict_proba(X)[:, 1], atol=1e-6)
        self.assertEqual(own.predict_proba(X).shape, (len(X),))

    def test_refit_resets_parameters_and_rejects_bad_inputs(self):
        model = LogisticRegression(max_epochs=2).fit(self.X, self.y)
        expected = model.coef_.copy()
        model.fit(self.X, self.y)
        np.testing.assert_array_equal(model.coef_, expected)
        for kwargs in [{"l2": -1}, {"learning_rate": np.nan}, {"max_epochs": 0}, {"batch_size": 1.5}, {"momentum": 1}]:
            with self.assertRaises(ValueError):
                LogisticRegression(**kwargs)
        with self.assertRaises(ValueError):
            model.fit(self.X, [0, 0, 0, 0, 2])
        with self.assertRaises(ValueError):
            model.fit(self.X, self.y, X_val=self.X)
        with self.assertRaises(ValueError):
            model.predict_proba(np.ones((2, 3)))
        with self.assertRaises(ValueError):
            LogisticRegression().predict_proba(self.X)

    def test_divergence_is_explicit_and_keeps_finite_checkpoint(self):
        model = LogisticRegression(learning_rate=1e200, max_epochs=3).fit(self.X, self.y)
        self.assertEqual(model.status_, "non_finite_update")
        self.assertTrue(np.isfinite(model.predict_proba(self.X)).all())
        self.assertEqual(model.n_updates_, 0)
        self.assertEqual(len(model.history_), 1)


class WoEContracts(unittest.TestCase):
    def test_train_only_bins_smoothing_unseen_categories_and_order(self):
        train = pd.DataFrame({"amount": [0., 0., 1., 2., 3., 10.], "code": [0, 0, 1, 1, 2, 2]})
        labels = np.array([0, 0, 0, 1, 1, 1])
        encoder = WoEEncoder(categorical_columns=["code"], n_bins=3).fit(train, labels)
        before = encoder.table_.copy(deep=True)
        edges = encoder.bins_["amount"].copy()
        val = pd.DataFrame({"amount": [-1e10, 1e10], "code": [999, 2]})
        transformed = encoder.transform(val)
        self.assertTrue(np.isfinite(transformed).all())
        self.assertEqual(transformed[0, 1], 0.)
        pd.testing.assert_frame_equal(before, encoder.table_)
        np.testing.assert_array_equal(edges, encoder.bins_["amount"])
        self.assertGreater(encoder.transform(train)[0, 1], 0.)
        self.assertLess(encoder.transform(train)[-1, 1], 0.)
        with self.assertRaises(ValueError):
            encoder.transform(val[["code", "amount"]])

    def test_constant_feature_has_one_neutral_bin(self):
        X = pd.DataFrame({"constant": np.ones(10)})
        encoder = WoEEncoder().fit(X, [0]*7 + [1]*3)
        np.testing.assert_array_equal(encoder.transform(X), np.zeros((10, 1)))
        self.assertEqual(len(encoder.table_), 1)


if __name__ == "__main__":
    unittest.main()
