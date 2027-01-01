# Công dụng: Kiểm thử dữ liệu và thao tác giao diện.
# Hoạt động: Dùng kết quả đã lưu và AppTest để kiểm tra điều hướng, ngưỡng và xuất báo cáo.

"""Dashboard integration checks using actual generated Val artifacts."""

import importlib.util
from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None

HAS_OPENPYXL = importlib.util.find_spec("openpyxl") is not None

from src.dashboard import (ROOT, comparison_png, csv_bytes, excel_bytes,
                           load_experiments, report_tables, validate_experiment)
from src.evaluate import binary_metrics


@unittest.skipUnless((ROOT / "data/processed/val.csv").exists(), "Run run_all.py first")
class DashboardContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.experiments, cls.errors = load_experiments()
        cls.exp = cls.experiments["baseline_constant_val"]

    def test_baseline_adaptation_and_no_test_reads(self):
        original = pd.read_csv
        reads = []

        def checked(path, *args, **kwargs):
            reads.append(str(path))
            return original(path, *args, **kwargs)

        with patch("src.dashboard.pd.read_csv", side_effect=checked):
            experiments, errors = load_experiments()
        self.assertFalse(errors)
        self.assertFalse(any(path.endswith("test.csv") for path in reads))
        self.assertEqual(experiments["baseline_constant_val"].metrics["roc_auc"], 0.5)
        self.assertEqual(len(self.exp.predictions), 6000)

    def test_rejects_corrupt_rows_metrics_and_test_split(self):
        exp = self.exp
        metrics = {**exp.metadata, **exp.metrics}
        for column, value in [("ID", -1), ("y", 2), ("pd", np.nan), ("predicted", 1), ("threshold", 2)]:
            with self.subTest(column=column):
                bad = exp.predictions.copy()
                bad.loc[0, column] = value
                with self.assertRaises(ValueError):
                    validate_experiment(exp.metadata, metrics, bad)
        with self.assertRaises(ValueError):
            validate_experiment(exp.metadata, {**metrics, "roc_auc": 0.9}, exp.predictions)
        with self.assertRaises(ValueError):
            validate_experiment({**exp.metadata, "split": "test"}, metrics, exp.predictions)

    def test_pla_decision_scores_have_no_probability_metrics(self):
        p = self.exp.predictions.rename(columns={"pd": "decision"}).copy()
        p["decision"] = -0.3
        p["threshold"] = 0.0
        p["predicted"] = 0
        meta = {**self.exp.metadata, "model": "pla", "experiment_id": "pla_test"}
        metrics = {**meta, **binary_metrics(p.y, p.decision, threshold=0, probabilities=False)}
        exp = validate_experiment(meta, metrics, p)
        self.assertIsNone(exp.metrics["log_loss"])
        self.assertIsNone(exp.metrics["brier"])

    def test_report_roundtrip(self):
        tables = report_tables([self.exp], pd.read_csv(ROOT / "results/tables/split_summary.csv"))
        csv = pd.read_csv(BytesIO(csv_bytes(tables["Predictions"])))
        self.assertEqual(len(csv), 6000)
        self.assertEqual(csv.experiment_id.nunique(), 1)
        if HAS_OPENPYXL:
            workbook = pd.read_excel(BytesIO(excel_bytes(tables)), sheet_name=None)
            self.assertEqual(set(workbook), {"Metrics", "Predictions", "Config", "DataSummary"})
            self.assertEqual(workbook["Metrics"].loc[0, "roc_auc"], 0.5)
            self.assertEqual(len(workbook["Predictions"]), 6000)
        self.assertTrue(comparison_png(tables["Metrics"], "roc_auc").startswith(b"\x89PNG"))

    @unittest.skipIf(AppTest is None, "Install requirements-ui.txt to run Streamlit AppTest checks")
    def test_navigation_threshold_and_empty_selection(self):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        app.radio(key="page").set_value("Khám phá dữ liệu").run()
        self.assertFalse(app.exception)
        app.selectbox[0].set_value("Tương quan biến số").run()
        self.assertFalse(app.exception)
        app.radio(key="page").set_value("Kết quả mô hình").run()
        self.assertFalse(app.exception)
        app.checkbox[0].check().run()
        app.number_input[0].set_value(0.1).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[3].value, "4,673")
        app.text_input[0].set_value("-1").run()
        self.assertEqual(len(app.dataframe[0].value), 0)
        app.radio(key="page").set_value("So sánh & xuất báo cáo").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[0].value.loc[0, "cost_total"], 6635)
        app.multiselect[0].set_value([]).run()
        self.assertFalse(app.exception)

    @unittest.skipIf(AppTest is None, "Install requirements-ui.txt to run Streamlit AppTest checks")
    def test_missing_results_does_not_crash(self):
        with patch("src.dashboard.load_experiments", return_value=({}, ["Thiếu kết quả"])):
            app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
            app.radio(key="page").set_value("Kết quả mô hình").run()
            self.assertFalse(app.exception)
            self.assertTrue(app.warning)

    @unittest.skipIf(AppTest is None, "Install requirements-ui.txt to run Streamlit AppTest checks")
    @unittest.skipUnless((ROOT / "results/b3_run_metadata.json").exists(), "Run run_logistic.py first")
    def test_b3_model_and_large_comparison_do_not_generate_downloads_on_render(self):
        chosen = next(key for key in self.experiments if key.startswith("B3_woe_momentum_lr1_"))
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
        app.radio(key="page").set_value("Kết quả mô hình").run()
        app.selectbox(key="experiment").set_value(chosen).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, f"{self.experiments[chosen].metrics['roc_auc']:.4f}")
        with patch("src.dashboard.excel_bytes", side_effect=AssertionError("Excel must be deferred until download")):
            app.radio(key="page").set_value("So sánh & xuất báo cáo").run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe[0].value), len(self.experiments))

    @unittest.skipIf(AppTest is None, "Install requirements-ui.txt to run Streamlit AppTest checks")
    def test_mlp_r2_page_pla_curve_and_session_cache_reload(self):
        with patch("src.dashboard.load_experiments", wraps=load_experiments) as spy:
            app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertEqual(spy.call_count, 1)

            # Switching pages uses session-cached experiments without reloading 81 folders from disk
            app.radio(key="page").set_value("MLP & Phân tích B5 / B6.5").run()
            self.assertFalse(app.exception)
            self.assertEqual(spy.call_count, 1)
            if (ROOT / "results/figures/r2_pd_val.png").exists():
                self.assertFalse(
                    any("Chưa có" in info.value and "r2_pd_val" in info.value for info in app.info)
                )

            pla_keys = [k for k in self.experiments if k.startswith("B4_")]
            if pla_keys:
                app.radio(key="page").set_value("Kết quả mô hình").run()
                app.selectbox(key="experiment").set_value(pla_keys[0]).run()
                self.assertFalse(app.exception)
                self.assertEqual(app.metric[4].value, "Không áp dụng")
                self.assertEqual(app.metric[5].value, "Không áp dụng")
                self.assertEqual(spy.call_count, 1)

            # Clicking sidebar "Đọc lại kết quả" clears cache and triggers a fresh load
            app.sidebar.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(spy.call_count, 2)


if __name__ == "__main__":
    unittest.main()
