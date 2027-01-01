# Công dụng: Kiểm thử thuật toán mạng neural NumPy.
# Hoạt động: Dùng bài toán nhỏ để kiểm tra gradient, khởi tạo, tối ưu và early stopping.

"""Unit tests for Role C: pure NumPy float64 MLP (src/mlp.py, B5.1-B5.5)."""

import unittest

import numpy as np

from src.evaluate import binary_metrics
from src.mlp import (
    NumpyMLP,
    gradient_check,
    relu,
    relu_derivative,
    sigmoid,
    sigmoid_derivative,
    tanh,
    tanh_derivative,
)


def _make_nonlinear_dataset(n_samples=240, n_features=6, seed=2033):
    """Tao tap du lieu nhi phan phi tuyen nho de kiem thu hoi tu MLP."""
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=0.0, scale=1.0, size=(n_samples, n_features))
    logits = 1.6 * X[:, 0] - 1.2 * X[:, 1] + 1.4 * (X[:, 0] * X[:, 1]) - 0.8 * (X[:, 2] ** 2) + 0.5
    probs = sigmoid(logits)
    y = (probs >= 0.5).astype(np.float64)
    return X, y


class TestActivationsAndContracts(unittest.TestCase):
    def test_sigmoid_extreme_logits_are_numerically_stable(self):
        z = np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0], dtype=np.float64)
        out = sigmoid(z)
        self.assertTrue(np.isfinite(out).all())
        self.assertAlmostEqual(out[0], 0.0)
        self.assertAlmostEqual(out[2], 0.5)
        self.assertAlmostEqual(out[-1], 1.0)
        self.assertTrue(np.isfinite(sigmoid_derivative(z)).all())
        self.assertTrue(np.isfinite(tanh(z)).all())
        self.assertTrue(np.isfinite(tanh_derivative(z)).all())
        self.assertEqual(relu([-2.0, 0.0, 3.0]).tolist(), [0.0, 0.0, 3.0])
        self.assertEqual(relu_derivative([-2.0, 0.0, 3.0]).tolist(), [0.0, 0.0, 1.0])

    def test_l2_penalizes_weights_only_never_biases(self):
        X, y = _make_nonlinear_dataset(n_samples=20, n_features=4, seed=2033)
        model = NumpyMLP(hidden_sizes=(5,), activation="tanh", init="xavier", l2=0.5, seed=2033)
        model._init_params(4)

        probs, _ = model._forward(X)
        bce, obj = model.compute_loss(y, probs, include_l2=True)
        expected_l2 = 0.5 * model.l2 * sum(float(np.sum(W * W)) for W in model.weights_)
        self.assertAlmostEqual(obj - bce, expected_l2, places=12)

        # Tang bias khong lam thay doi phan phat L2
        model.biases_[0] = model.biases_[0] + 5.0
        model.biases_[1] = model.biases_[1] - 3.0
        probs2, _ = model._forward(X)
        bce2, obj2 = model.compute_loss(y, probs2, include_l2=True)
        self.assertAlmostEqual(obj2 - bce2, expected_l2, places=12)


class TestGradientCheck(unittest.TestCase):
    def test_gradient_check_passes_for_1layer_and_2layer_architectures(self):
        rng = np.random.default_rng(2033)
        X = rng.normal(loc=0.0, scale=1.0, size=(12, 5))
        y = rng.integers(0, 2, size=12).astype(np.float64)

        configs = [
            ((8,), "sigmoid", "xavier"),
            ((6, 4), "tanh", "xavier"),
            ((6, 4), "relu", "he"),
        ]
        for hidden_sizes, activation, init in configs:
            with self.subTest(hidden_sizes=hidden_sizes, activation=activation):
                model = NumpyMLP(
                    hidden_sizes=hidden_sizes,
                    activation=activation,
                    init=init,
                    l2=1e-3,
                    seed=2033,
                )
                max_rel_err, detail_df = gradient_check(model, X, y, eps=1e-5)
                self.assertLessEqual(max_rel_err, 1e-6)
                self.assertEqual(
                    list(detail_df.columns),
                    ["layer", "param", "max_abs_diff", "rel_error"],
                )
                expected_rows = 2 * (len(hidden_sizes) + 1)
                self.assertEqual(len(detail_df), expected_rows)


class TestInitializationAndOptimization(unittest.TestCase):
    def test_zeros_init_preserves_symmetry_while_he_breaks_symmetry(self):
        X, y = _make_nonlinear_dataset(n_samples=160, n_features=6, seed=2033)

        zeros_mlp = NumpyMLP(
            hidden_sizes=(8,),
            activation="tanh",
            init="zeros",
            lr=0.1,
            l2=0.0,
            batch_size=32,
            epochs=10,
            optimizer="sgd",
            seed=2033,
        ).fit(X, y)

        # Khoi tao toan 0: cac cot trong so tang an van doi xung (bang nhau)
        W1_zeros = zeros_mlp.weights_[0]
        for col in range(1, W1_zeros.shape[1]):
            np.testing.assert_allclose(W1_zeros[:, col], W1_zeros[:, 0], atol=1e-12)

        he_mlp = NumpyMLP(
            hidden_sizes=(8,),
            activation="relu",
            init="he",
            lr=0.1,
            l2=0.0,
            batch_size=32,
            epochs=10,
            optimizer="sgd",
            seed=2033,
        ).fit(X, y)

        W1_he = he_mlp.weights_[0]
        self.assertGreater(float(np.max(np.abs(W1_he[:, 1] - W1_he[:, 0]))), 1e-3)
        self.assertLess(he_mlp.history_[-1]["train_loss"], zeros_mlp.history_[-1]["train_loss"])

    def test_sgd_and_momentum_converge_and_are_deterministic(self):
        X, y = _make_nonlinear_dataset(n_samples=200, n_features=6, seed=2033)

        sgd_model = NumpyMLP(
            hidden_sizes=(16, 8),
            activation="relu",
            init="he",
            lr=0.05,
            l2=1e-4,
            batch_size=32,
            epochs=20,
            optimizer="sgd",
            seed=2033,
        ).fit(X, y)

        mom_model = NumpyMLP(
            hidden_sizes=(16, 8),
            activation="relu",
            init="he",
            lr=0.05,
            l2=1e-4,
            batch_size=32,
            epochs=20,
            optimizer="momentum",
            momentum=0.9,
            seed=2033,
        ).fit(X, y)

        mom_model_repeat = NumpyMLP(
            hidden_sizes=(16, 8),
            activation="relu",
            init="he",
            lr=0.05,
            l2=1e-4,
            batch_size=32,
            epochs=20,
            optimizer="momentum",
            momentum=0.9,
            seed=2033,
        ).fit(X, y)

        self.assertLess(sgd_model.history_[-1]["train_loss"], sgd_model.history_[0]["train_loss"])
        self.assertLess(mom_model.history_[-1]["train_loss"], mom_model.history_[0]["train_loss"])
        np.testing.assert_allclose(
            mom_model.predict_proba(X),
            mom_model_repeat.predict_proba(X),
            atol=0.0,
        )

    def test_validation_data_never_leaks_into_weights_without_early_stopping(self):
        X, y = _make_nonlinear_dataset(n_samples=160, n_features=6, seed=2033)
        X_tr, y_tr = X[:120], y[:120]
        X_va, y_va = X[120:], y[120:]

        no_val = NumpyMLP(
            hidden_sizes=(8,),
            activation="relu",
            init="he",
            epochs=5,
            early_stopping=False,
            seed=2033,
        ).fit(X_tr, y_tr)

        with_val = NumpyMLP(
            hidden_sizes=(8,),
            activation="relu",
            init="he",
            epochs=5,
            early_stopping=False,
            seed=2033,
        ).fit(X_tr, y_tr, X_val=X_va, y_val=y_va)

        for W1, W2 in zip(no_val.weights_, with_val.weights_):
            np.testing.assert_array_equal(W1, W2)
        for b1, b2 in zip(no_val.biases_, with_val.biases_):
            np.testing.assert_array_equal(b1, b2)

    def test_early_stopping_stops_early_and_restores_best_weights(self):
        rng = np.random.default_rng(2033)
        X_tr, y_tr = _make_nonlinear_dataset(n_samples=120, n_features=6, seed=2033)
        # Tap Val co nhan dao nguoc de val_loss tang nhanh -> kich hoat Early Stopping
        X_va = rng.normal(loc=0.0, scale=1.0, size=(60, 6))
        y_va = 1.0 - (sigmoid(1.6 * X_va[:, 0] - 1.2 * X_va[:, 1]) >= 0.5).astype(np.float64)

        model = NumpyMLP(
            hidden_sizes=(16,),
            activation="relu",
            init="he",
            lr=0.1,
            l2=0.0,
            batch_size=32,
            epochs=40,
            optimizer="momentum",
            momentum=0.9,
            early_stopping=True,
            patience=3,
            seed=2033,
        ).fit(X_tr, y_tr, X_val=X_va, y_val=y_va)

        self.assertLess(len(model.history_), 40)
        self.assertIsNotNone(model.best_epoch_)
        self.assertIsNotNone(model.best_val_loss_)

        # Trong so duoc khoi phuc phai cho val_loss khop dung best_val_loss_
        restored_probs = model.predict_proba(X_va)
        restored_val_loss, _ = model.compute_loss(y_va, restored_probs, include_l2=False)
        self.assertAlmostEqual(restored_val_loss, model.best_val_loss_, places=12)
        self.assertEqual(model.status_, "early_stopped")

    def test_diverging_learning_rate_keeps_finite_checkpoint(self):
        X_tr, y_tr = _make_nonlinear_dataset(n_samples=64, n_features=4, seed=2033)
        model = NumpyMLP(
            hidden_sizes=(8,),
            activation="relu",
            init="he",
            lr=1e200,
            l2=1.0,
            batch_size=32,
            epochs=4,
            optimizer="sgd",
            seed=2033,
        ).fit(X_tr, y_tr)
        self.assertEqual(model.status_, "non_finite_update")
        self.assertTrue(np.isfinite(model.predict_proba(X_tr)).all())


class TestApiAndMetricsCompatibility(unittest.TestCase):
    def test_predict_proba_predict_and_binary_metrics_contract(self):
        X, y = _make_nonlinear_dataset(n_samples=200, n_features=6, seed=2033)
        X_tr, y_tr = X[:140], y[:140]
        X_va, y_va = X[140:], y[140:]

        model = NumpyMLP(
            hidden_sizes=(16, 8),
            activation="relu",
            init="he",
            lr=0.05,
            l2=1e-3,
            batch_size=32,
            epochs=20,
            optimizer="momentum",
            seed=2033,
        ).fit(X_tr, y_tr, X_val=X_va, y_val=y_va)

        probs = model.predict_proba(X_va)
        self.assertEqual(probs.shape, (len(X_va),))
        self.assertEqual(probs.dtype, np.float64)
        self.assertTrue(np.isfinite(probs).all())
        self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())

        preds = model.predict(X_va, threshold=0.5)
        self.assertEqual(preds.shape, (len(X_va),))
        self.assertTrue(np.isin(preds, [0, 1]).all())
        np.testing.assert_array_equal(preds, (probs >= 0.5).astype(int))

        metrics = binary_metrics(y_va.astype(int), probs, threshold=0.5)
        self.assertGreater(metrics["roc_auc"], 0.8)
        self.assertTrue(np.isfinite(metrics["brier"]))
        self.assertTrue(np.isfinite(metrics["log_loss"]))


if __name__ == "__main__":
    unittest.main()
