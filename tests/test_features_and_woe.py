# Công dụng: Kiểm thử đặc trưng, giảm chiều và WoE.
# Hoạt động: Đối chiếu công thức/thư viện, kiểm tra chọn biến, mã lạ và chống rò rỉ.

"""Unit tests for Role D: src/features.py (B6.1-B6.4) and src/woe.py (R1 Scorecard)."""

import unittest

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as SklearnLDA
from sklearn.preprocessing import StandardScaler

from src.data_prep import BILL_COLUMNS, FEATURE_COLUMNS, PAYMENT_COLUMNS, TARGET, load_split
from src.features import (
    ENGINEERED_COLUMNS,
    NumpyLDA,
    NumpyPCA,
    add_engineered_features,
    compute_iv,
    fisher_score,
    rank_features,
    select_by_iv,
    select_by_l1,
    select_by_sfs,
)
from src.woe import DEFAULT_WOE_FEATURES, WoEBinner, _check_monotonic


def _make_sample_credit_df():
    """Tao DataFrame nho de kiem chung tay cong thuc 7 dac trung tu tao."""
    return pd.DataFrame(
        [
            {
                # Khach hang 1: no tang dan (100 -> 600), tre 2 thang gan nhat lien tiep
                "LIMIT_BAL": 1000.0,
                "PAY_0": 2,
                "PAY_2": 1,
                "PAY_3": 0,
                "PAY_4": 3,
                "PAY_5": 0,
                "PAY_6": 0,
                "BILL_AMT1": 600.0,
                "BILL_AMT2": 500.0,
                "BILL_AMT3": 400.0,
                "BILL_AMT4": 300.0,
                "BILL_AMT5": 200.0,
                "BILL_AMT6": 100.0,
                "PAY_AMT1": 250.0,  # 250 / 500 = 0.5
                "PAY_AMT2": 200.0,  # 200 / 400 = 0.5
                "PAY_AMT3": 150.0,  # 150 / 300 = 0.5
                "PAY_AMT4": 100.0,  # 100 / 200 = 0.5
                "PAY_AMT5": 50.0,   # 50 / 100  = 0.5
                "PAY_AMT6": 0.0,
            },
            {
                # Khach hang 2: khong tre, du no = 0 het -> PAY_RATIO_MEAN_5M mac dinh 1.0
                "LIMIT_BAL": 2000.0,
                "PAY_0": -1,
                "PAY_2": -2,
                "PAY_3": 0,
                "PAY_4": 0,
                "PAY_5": -1,
                "PAY_6": 0,
                "BILL_AMT1": 0.0,
                "BILL_AMT2": 0.0,
                "BILL_AMT3": 0.0,
                "BILL_AMT4": 0.0,
                "BILL_AMT5": 0.0,
                "BILL_AMT6": 0.0,
                "PAY_AMT1": 0.0,
                "PAY_AMT2": 0.0,
                "PAY_AMT3": 0.0,
                "PAY_AMT4": 0.0,
                "PAY_AMT5": 0.0,
                "PAY_AMT6": 0.0,
            },
        ]
    )


class TestWoEBinner(unittest.TestCase):
    def test_check_monotonic(self):
        self.assertTrue(_check_monotonic([0.1, 0.2, 0.5]))
        self.assertTrue(_check_monotonic([0.5, 0.2, 0.2, -0.1]))
        self.assertTrue(_check_monotonic([0.5, -0.5]))
        self.assertFalse(_check_monotonic([0.1, 0.5, 0.2]))

    def test_woe_sign_and_iv_basic(self):
        # Nhom A toan tot (nhieu 0), nhom B toan xau (nhieu 1)
        df_train = pd.DataFrame({"CAT": ["A"] * 80 + ["B"] * 80})
        y_train = np.array([0] * 70 + [1] * 10 + [0] * 10 + [1] * 70)

        binner = WoEBinner(features=["CAT"], categorical_features=["CAT"], n_bins=5)
        X_woe = binner.fit_transform(df_train, y_train)

        self.assertEqual(list(X_woe.columns), ["CAT_woe"])
        # Nhom A tot hon trung binh -> WoE > 0; Nhom B xau hon -> WoE < 0
        self.assertGreater(binner.woe_maps_["CAT"]["A"], 0.0)
        self.assertLess(binner.woe_maps_["CAT"]["B"], 0.0)
        self.assertGreater(binner.iv_summary_.iloc[0]["iv"], 0.5)
        self.assertIsNone(binner.iv_summary_.iloc[0]["is_monotonic"])

    def test_anti_leakage_and_unseen_values_on_val(self):
        rng = np.random.default_rng(2033)
        n = 200
        x_num = rng.normal(loc=10.0, scale=2.0, size=n)
        y_train = (x_num > 10.5).astype(int)
        df_train = pd.DataFrame(
            {
                "NUM": x_num,
                "CAT": rng.choice([1, 2, 3], size=n),
            }
        )

        binner = WoEBinner(features=["NUM", "CAT"], categorical_features=["CAT"], n_bins=5)
        binner.fit(df_train, y_train)

        edges_before = binner.rules_["NUM"]["edges"].copy()
        woe_before = dict(binner.woe_maps_["CAT"])

        # Val chua gia tri ngoai bien (-1e9, +1e9) va ma phan loai la (999)
        df_val = pd.DataFrame(
            {
                "NUM": [-1e9, 10.0, 1e9],
                "CAT": [1, 999, 2],
            }
        )
        X_val_woe = binner.transform(df_val)

        # Khong thay doi quy tac da hoc tren Train
        np.testing.assert_array_equal(binner.rules_["NUM"]["edges"], edges_before)
        self.assertEqual(binner.woe_maps_["CAT"], woe_before)

        # Khong co NaN / Inf tren Val; ma la 999 nhan gia tri trung tinh 0.0
        self.assertTrue(np.isfinite(X_val_woe.to_numpy()).all())
        self.assertEqual(X_val_woe.loc[1, "CAT_woe"], 0.0)

    def test_woe_on_real_train_val_splits(self):
        train_df = add_engineered_features(load_split("train", "data/processed"))
        val_df = add_engineered_features(load_split("val", "data/processed"))

        binner = WoEBinner(n_bins=5)
        X_train_woe = binner.fit_transform(train_df, train_df[TARGET])
        X_val_woe = binner.transform(val_df)

        self.assertEqual(X_train_woe.shape, (len(train_df), len(DEFAULT_WOE_FEATURES)))
        self.assertEqual(X_val_woe.shape, (len(val_df), len(DEFAULT_WOE_FEATURES)))
        self.assertTrue(np.isfinite(X_train_woe.to_numpy()).all())
        self.assertTrue(np.isfinite(X_val_woe.to_numpy()).all())
        self.assertEqual(len(binner.iv_summary_), len(DEFAULT_WOE_FEATURES))
        # Bang IV duoc sap xep giam dan
        ivs = binner.iv_summary_["iv"].to_numpy()
        self.assertTrue(np.all(ivs[:-1] >= ivs[1:]))


class TestEngineeredFeaturesAndScores(unittest.TestCase):
    def test_seven_engineered_features_exact_values(self):
        raw = _make_sample_credit_df()
        fe = add_engineered_features(raw)

        for col in ENGINEERED_COLUMNS:
            self.assertIn(col, fe.columns)
            self.assertNotIn(col, raw.columns)

        # Khach hang 1
        self.assertAlmostEqual(fe.loc[0, "UTIL_RATE_1"], 0.6)
        self.assertAlmostEqual(fe.loc[0, "UTIL_RATE_MEAN_6M"], 0.35)
        self.assertEqual(fe.loc[0, "DELINQ_COUNT_6M"], 3.0)
        self.assertEqual(fe.loc[0, "MAX_DELINQ_6M"], 3.0)
        self.assertEqual(fe.loc[0, "RECENT_CONSEC_DELINQ"], 2.0)
        self.assertAlmostEqual(fe.loc[0, "BILL_TREND_6M"], 100.0)
        self.assertAlmostEqual(fe.loc[0, "PAY_RATIO_MEAN_5M"], 0.5)

        # Khach hang 2
        self.assertAlmostEqual(fe.loc[1, "UTIL_RATE_1"], 0.0)
        self.assertAlmostEqual(fe.loc[1, "UTIL_RATE_MEAN_6M"], 0.0)
        self.assertEqual(fe.loc[1, "DELINQ_COUNT_6M"], 0.0)
        self.assertEqual(fe.loc[1, "MAX_DELINQ_6M"], 0.0)
        self.assertEqual(fe.loc[1, "RECENT_CONSEC_DELINQ"], 0.0)
        self.assertAlmostEqual(fe.loc[1, "BILL_TREND_6M"], 0.0)
        self.assertAlmostEqual(fe.loc[1, "PAY_RATIO_MEAN_5M"], 1.0)

    def test_fisher_score_formula_and_constant_case(self):
        x = np.array([0.0, 2.0, 10.0, 12.0])
        y = np.array([0, 0, 1, 1])
        # mu_0=1, var_0=2; mu_1=11, var_1=2 -> (11-1)^2 / (2+2) = 25.0
        self.assertAlmostEqual(fisher_score(x, y), 25.0)

        x_const = np.array([5.0, 5.0, 5.0, 5.0])
        self.assertEqual(fisher_score(x_const, y), 0.0)
        # Single-sample class returns 0.0 without NaN or warning
        self.assertEqual(fisher_score(np.array([1.0, 2.0, 5.0]), np.array([0, 0, 1])), 0.0)

    def test_zero_limit_bal_produces_finite_zero_utilization(self):
        raw = _make_sample_credit_df()
        raw.loc[0, "LIMIT_BAL"] = 0.0
        fe = add_engineered_features(raw)
        self.assertEqual(fe.loc[0, "UTIL_RATE_1"], 0.0)
        self.assertEqual(fe.loc[0, "UTIL_RATE_MEAN_6M"], 0.0)
        self.assertTrue(np.isfinite(fe[ENGINEERED_COLUMNS].to_numpy()).all())

    def test_compute_iv_and_rank_features(self):
        rng = np.random.default_rng(2033)
        n = 400
        y = rng.integers(0, 2, size=n)
        strong = y * 5.0 + rng.normal(0.0, 0.5, size=n)
        noise = rng.normal(0.0, 1.0, size=n)

        iv_strong = compute_iv(strong, y)
        iv_noise = compute_iv(noise, y)
        self.assertGreater(iv_strong, iv_noise)
        self.assertGreaterEqual(iv_noise, 0.0)

        df = pd.DataFrame({"STRONG": strong, "NOISE": noise, TARGET: y})
        ranking = rank_features(df, ["NOISE", "STRONG"])
        self.assertEqual(ranking.iloc[0]["feature"], "STRONG")
        self.assertGreater(ranking.iloc[0]["iv"], ranking.iloc[1]["iv"])


class TestNumpyPCAAndLDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train_df = load_split("train", "data/processed")
        cls.val_df = load_split("val", "data/processed")

    def test_numpy_pca_matches_sklearn_within_1e6(self):
        for cols in (BILL_COLUMNS, PAYMENT_COLUMNS):
            X_train = self.train_df[cols].to_numpy(dtype=np.float64)
            my_pca = NumpyPCA(standardize=True).fit(X_train)

            X_scaled = StandardScaler().fit_transform(X_train)
            sk_pca = SklearnPCA().fit(X_scaled)

            max_eig_diff = float(np.max(np.abs(my_pca.eigenvalues_ - sk_pca.explained_variance_)))
            self.assertLessEqual(max_eig_diff, 1e-6)
            self.assertAlmostEqual(float(np.sum(my_pca.explained_variance_ratio_)), 1.0, places=6)
            self.assertLessEqual(my_pca.reconstruction_error(X_train), 1e-10)

            # Anti-leakage: transform tren Val khong thay doi mean_/std_ da hoc
            mean_before = my_pca.mean_.copy()
            X_val = self.val_df[cols].to_numpy(dtype=np.float64)
            Z_val = my_pca.transform(X_val)
            self.assertEqual(Z_val.shape, X_val.shape)
            self.assertTrue(np.isfinite(Z_val).all())
            np.testing.assert_array_equal(my_pca.mean_, mean_before)

    def test_numpy_lda_matches_sklearn_correlation(self):
        cols = BILL_COLUMNS + PAYMENT_COLUMNS
        X_train = self.train_df[cols].to_numpy(dtype=np.float64)
        y_train = self.train_df[TARGET].to_numpy()

        my_lda = NumpyLDA().fit(X_train, y_train)
        z_my = my_lda.transform(X_train).ravel()

        sk_lda = SklearnLDA().fit(X_train, y_train)
        z_sk = sk_lda.transform(X_train).ravel()

        corr = float(np.abs(np.corrcoef(z_my, z_sk)[0, 1]))
        self.assertGreaterEqual(corr, 0.999999)
        self.assertAlmostEqual(float(np.linalg.norm(my_lda.w_)), 1.0, places=10)
        self.assertGreaterEqual(float(my_lda.mean_1_ @ my_lda.w_), float(my_lda.mean_0_ @ my_lda.w_))

    def test_numpy_lda_handles_singular_within_scatter(self):
        # 2 cot giong het nhau (ke ca co nhieu so hoc 1e-14) -> S_W suy bien, tu dong cong 1e-3 * I
        X = np.array([[1.0, 1.0], [2.0, 2.0], [5.0, 5.0], [6.0, 6.0]])
        y = np.array([0, 0, 1, 1])
        lda = NumpyLDA().fit(X, y)
        z = lda.transform(X)
        self.assertEqual(z.shape, (4, 1))
        self.assertTrue(np.isfinite(z).all())

        X_noisy = X + np.array([[0.0, 1e-14], [0.0, -1e-14], [0.0, 1e-14], [0.0, -1e-14]])
        lda_noisy = NumpyLDA().fit(X_noisy, y)
        self.assertGreater(float(np.abs(lda.w_ @ lda_noisy.w_)), 0.999999)


class TestFeatureSelectionB64(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(2033)
        n = 500
        y = rng.integers(0, 2, size=n)
        # 2 bien tin hieu manh + 3 bien nhieu thuan tuy
        cls.df_synth = pd.DataFrame(
            {
                "SIGNAL_1": y * 2.5 + rng.normal(0.0, 1.0, size=n),
                "SIGNAL_2": -y * 1.8 + rng.normal(0.0, 1.0, size=n),
                "NOISE_1": rng.normal(0.0, 1.0, size=n),
                "NOISE_2": rng.normal(0.0, 1.0, size=n),
                "NOISE_3": rng.normal(0.0, 1.0, size=n),
                TARGET: y,
            }
        )
        cls.synth_cols = ["SIGNAL_1", "SIGNAL_2", "NOISE_1", "NOISE_2", "NOISE_3"]

    def test_select_by_iv_threshold_and_top_k(self):
        selected, ranking = select_by_iv(self.df_synth, self.synth_cols, min_iv=0.3)
        self.assertIn("SIGNAL_1", selected)
        self.assertIn("SIGNAL_2", selected)
        self.assertNotIn("NOISE_1", selected)
        self.assertEqual(len(ranking), len(self.synth_cols))

        selected_top1, _ = select_by_iv(self.df_synth, self.synth_cols, min_iv=0.0, top_k=1)
        self.assertEqual(len(selected_top1), 1)
        self.assertEqual(selected_top1[0], ranking.iloc[0]["feature"])

    def test_select_by_sfs_picks_signal_features_and_tracks_history(self):
        selected, history = select_by_sfs(
            self.df_synth,
            self.synth_cols,
            max_features=3,
            cv_splits=3,
            seed=2033,
            min_gain=1e-3,
        )
        self.assertGreaterEqual(len(selected), 2)
        self.assertLessEqual(len(selected), 3)
        self.assertEqual(set(selected[:2]), {"SIGNAL_1", "SIGNAL_2"})
        self.assertEqual(
            list(history.columns),
            ["step", "added_feature", "cv_roc_auc", "gain"],
        )
        self.assertEqual(len(history), len(selected))
        self.assertTrue((history["gain"] >= 1e-3).all())
        self.assertGreater(history.iloc[-1]["cv_roc_auc"], 0.85)

    def test_select_by_l1_zeros_out_noise_and_sorts_by_abs_coef(self):
        selected, coef_df = select_by_l1(
            self.df_synth,
            self.synth_cols,
            C=0.05,
            seed=2033,
            tol=1e-4,
        )
        self.assertIn("SIGNAL_1", selected)
        self.assertIn("SIGNAL_2", selected)
        self.assertEqual(set(coef_df.head(2)["feature"]), {"SIGNAL_1", "SIGNAL_2"})
        abs_coefs = coef_df["abs_coef"].to_numpy()
        self.assertTrue(np.all(abs_coefs[:-1] >= abs_coefs[1:]))
        # Chi giu cac cot co abs_coef > tol
        expected_selected = coef_df[coef_df["abs_coef"] > 1e-4]["feature"].tolist()
        self.assertEqual(selected, expected_selected)

    def test_nominal_woe_encoding_in_sfs_and_l1_is_invariant_to_category_relabeling(self):
        # Doi nhan ma so nguyen cua EDUCATION (vi du 1->100, 2->-50, 3->999) khong duoc lam thay doi
        # ket qua cua SFS va L1 vi bien dinh danh duoc ma hoa WoE thay vi dua truc tiep so nguyen vao Logistic.
        rng = np.random.default_rng(2033)
        n = 300
        edu_codes = rng.choice([1, 2, 3], size=n)
        prob = np.where(edu_codes == 2, 0.8, 0.2)
        y = (rng.uniform(size=n) < prob).astype(int)
        df_a = pd.DataFrame(
            {
                "EDUCATION": edu_codes,
                "NOISE": rng.normal(size=n),
                TARGET: y,
            }
        )
        df_b = df_a.copy()
        df_b["EDUCATION"] = df_b["EDUCATION"].map({1: 100, 2: -50, 3: 999})

        sfs_a, hist_a = select_by_sfs(df_a, ["EDUCATION", "NOISE"], max_features=2, seed=2033)
        sfs_b, hist_b = select_by_sfs(df_b, ["EDUCATION", "NOISE"], max_features=2, seed=2033)
        self.assertEqual(sfs_a, sfs_b)
        pd.testing.assert_frame_equal(hist_a, hist_b)

        l1_a, coef_a = select_by_l1(df_a, ["EDUCATION", "NOISE"], C=0.2, seed=2033)
        l1_b, coef_b = select_by_l1(df_b, ["EDUCATION", "NOISE"], C=0.2, seed=2033)
        self.assertEqual(l1_a, l1_b)
        np.testing.assert_allclose(coef_a["abs_coef"].to_numpy(), coef_b["abs_coef"].to_numpy(), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
