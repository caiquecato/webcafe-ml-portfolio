"""Testes automatizados de integridade SQL, ausência de data leakage e contrato do modelo."""

from __future__ import annotations

import json
import sqlite3
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

import train

ROOT = Path(__file__).resolve().parent.parent


class PipelineIntegrityTests(unittest.TestCase):
    def test_sqlite_table_and_row_count(self) -> None:
        with sqlite3.connect(ROOT / "data" / "webcafe.db") as conn:
            count = conn.execute("SELECT COUNT(*) FROM clima_diario").fetchone()[0]
        self.assertEqual(count, 2976)

    def test_all_three_sql_queries_execute_and_return_expected_data(self) -> None:
        with sqlite3.connect(ROOT / "data" / "webcafe.db") as conn:
            q1 = pd.read_sql_query((ROOT / "sql" / "01_limpeza_outliers.sql").read_text(encoding="utf-8"), conn)
            q2 = pd.read_sql_query((ROOT / "sql" / "02_agregacao_mensal.sql").read_text(encoding="utf-8"), conn)
            q3 = pd.read_sql_query((ROOT / "sql" / "03_janela_movel_7d.sql").read_text(encoding="utf-8"), conn)

        self.assertEqual(len(q1), 2976)
        self.assertIn("status_qualidade", q1.columns)
        self.assertGreaterEqual(len(q2), 96)
        self.assertEqual(len(q3), 2928)
        self.assertTrue((q3["precipitacao_acum_7d"] >= 0).all())

    def test_no_temporal_data_leakage_in_cv_splits(self) -> None:
        df, _ = train.load_and_prepare_data()
        unique_dates = np.sort(df["data"].unique())
        cv_dates = unique_dates[:-30]
        holdout_dates = set(unique_dates[-30:])

        self.assertTrue(max(cv_dates) < min(holdout_dates))
        tscv = TimeSeriesSplit(n_splits=5)
        for tr_idx, va_idx in tscv.split(cv_dates):
            self.assertLess(max(cv_dates[tr_idx]), min(cv_dates[va_idx]))

    def test_saved_model_and_metrics_contract(self) -> None:
        metrics = json.loads((ROOT / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
        model = joblib.load(ROOT / "artifacts" / "model.joblib")

        self.assertIn(metrics["best_model"], metrics["cv_summary"])
        self.assertLess(
            metrics["holdout_metrics"][metrics["best_model"]]["rmse"],
            metrics["holdout_metrics"]["Baseline_Persistencia"]["rmse"],
        )

        sample = pd.DataFrame([{col: 1.0 for col in train.FEATURES}])
        pred = model.predict(sample)
        self.assertEqual(pred.shape, (1,))
        self.assertTrue(np.isfinite(pred[0]))


if __name__ == "__main__":
    unittest.main()
