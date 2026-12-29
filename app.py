"""Dashboard Streamlit para previsão de ET0 (D+1), diagnóstico de erros e auditoria SQL."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from data.build_db import build_database
from train import FEATURES, train_and_evaluate

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "webcafe.db"
SQL_DIR = ROOT / "sql"
ARTIFACTS_DIR = ROOT / "artifacts"

st.set_page_config(page_title="WebCafé ML Portfolio - ET0 (D+1)", layout="wide")


@st.cache_resource
def load_assets():
    if not DB_PATH.exists():
        build_database()
    if not (ARTIFACTS_DIR / "metrics.json").exists() or not (ARTIFACTS_DIR / "model.joblib").exists():
        train_and_evaluate()
    metrics = json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    model = joblib.load(ARTIFACTS_DIR / "model.joblib")
    holdout_preds = pd.read_csv(ARTIFACTS_DIR / "holdout_predictions.csv")
    return metrics, model, holdout_preds


@st.cache_data
def run_sql_file(filename: str) -> pd.DataFrame:
    query = (SQL_DIR / filename).read_text(encoding="utf-8")
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(query, conn)


metrics, model, holdout_preds = load_assets()

st.title("WebCafé ML Portfolio: Previsão de Evapotranspiração (ET0 D+1)")
st.caption(
    "Pipeline SQLite + Scikit-learn com validação temporal (TimeSeriesSplit sem data leakage) "
    "sobre séries diárias de 8 municípios do Planalto da Conquista (BA/MG)."
)

tab_ml, tab_sql, tab_sim = st.tabs(["Métricas, Resíduos e Explicabilidade", "Consultas SQL", "Simulador ET0 (D+1)"])

with tab_ml:
    st.subheader("Comparação de Modelos Tunados (TimeSeriesSplit, 5 folds)")
    cv_df = pd.DataFrame.from_dict(metrics["cv_summary"], orient="index").reset_index()
    cv_df.columns = ["Modelo", "Hiperparâmetros", "RMSE médio (mm/d)", "RMSE desvio", "MAE médio (mm/d)", "R² médio"]
    st.dataframe(cv_df.sort_values("RMSE médio (mm/d)"), use_container_width=True, hide_index=True)

    st.subheader(f"Holdout Temporal Final ({metrics['holdout_days']} dias: {metrics['holdout_range'][0]} a {metrics['holdout_range'][1]})")
    ho_df = pd.DataFrame.from_dict(metrics["holdout_metrics"], orient="index").reset_index()
    ho_df.columns = ["Modelo", "RMSE (mm/d)", "MAE (mm/d)", "R²"]
    st.dataframe(ho_df, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        mun_ho = st.selectbox("Município no Holdout", sorted(holdout_preds["municipio"].unique()), key="ho_mun")
        df_ho_m = holdout_preds[holdout_preds["municipio"] == mun_ho].set_index("data")
        st.markdown("**Real vs. Previsto vs. Baseline (Holdout 30d)**")
        st.line_chart(df_ho_m[["target_et0_d1", "pred_best", "et0_hoje"]].rename(
            columns={"target_et0_d1": "Real", "pred_best": metrics["best_model"], "et0_hoje": "Baseline"}
        ))
    with col_b:
        st.markdown("**Top 10 Variáveis por Permutação (ΔRMSE no Holdout)**")
        imp_df = pd.DataFrame(metrics["feature_importance"]).head(10).set_index("feature")
        st.bar_chart(imp_df["importance_mean"])

    st.markdown("**Desempenho por Município no Holdout**")
    st.dataframe(pd.DataFrame(metrics["municipality_holdout"]), use_container_width=True, hide_index=True)

    audit = metrics["audit"]
    st.info(
        f"Auditoria de qualidade: {audit['n_raw']} registros históricos analisados | "
        f"{audit['n_removed_physical']} removidos por regra física | "
        f"{audit['iqr_outliers_flagged_in_cv_train_folds']} ocorrências sinalizadas pelo critério IQR (1.5x) nos folds de treino."
    )

with tab_sql:
    df_clean = run_sql_file("01_limpeza_outliers.sql")
    df_monthly = run_sql_file("02_agregacao_mensal.sql")
    df_rolling = run_sql_file("03_janela_movel_7d.sql")

    mun = st.selectbox("Município", sorted(df_rolling["municipio"].unique()), key="sql_mun")
    df_m_roll = df_rolling[df_rolling["municipio"] == mun].set_index("data")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Janela Móvel de 7 Dias: ET0 diária vs. média 7d (mm/dia)**")
        st.line_chart(df_m_roll[["et0_mm", "et0_media_7d"]])
    with col2:
        st.markdown("**Precipitação acumulada na janela de 7 dias (mm)**")
        st.area_chart(df_m_roll[["precipitacao_acum_7d"]])

    st.markdown("**Agregação Mensal (02_agregacao_mensal.sql)**")
    st.dataframe(df_monthly[df_monthly["municipio"] == mun], use_container_width=True, hide_index=True)

    st.markdown("**Resumo da Auditoria SQL (01_limpeza_outliers.sql)**")
    st.write(df_clean["status_qualidade"].value_counts().rename_axis("status").reset_index(name="registros"))

with tab_sim:
    st.subheader(f"Previsão para o dia seguinte usando {metrics['best_model']}")
    c1, c2, c3 = st.columns(3)
    with c1:
        altitude_m = st.number_input("Altitude (m)", 400.0, 1300.0, 875.0, step=10.0)
        tmax = st.number_input("Tmax hoje (°C)", 12.0, 42.0, 27.5, step=0.5)
        tmin = st.number_input("Tmin hoje (°C)", 5.0, 30.0, 16.5, step=0.5)
        precipitacao = st.number_input("Chuva hoje (mm)", 0.0, 150.0, 0.0, step=1.0)
    with c2:
        umidade_relativa = st.slider("Umidade relativa (%)", 20, 100, 72)
        vento_max = st.number_input("Vento máx. (km/h)", 0.0, 80.0, 14.0, step=1.0)
        radiacao = st.number_input("Radiação solar (MJ/m²/dia)", 1.0, 35.0, 19.5, step=0.5)
        mes = st.slider("Mês", 1, 12, 11)
    with c3:
        et0_hoje = st.number_input("ET0 hoje (mm/dia)", 0.5, 10.0, 4.1, step=0.1)
        et0_lag1 = st.number_input("ET0 ontem (mm/dia)", 0.5, 10.0, 3.9, step=0.1)
        et0_media_7d = st.number_input("Média ET0 últimos 7d (mm/dia)", 0.5, 10.0, 4.0, step=0.1)
        precip_acum_7d = st.number_input("Chuva acumulada 7d (mm)", 0.0, 300.0, 12.0, step=1.0)

    tmed = (tmax + tmin) / 2.0
    row = pd.DataFrame(
        [
            {
                "altitude_m": altitude_m,
                "tmax": tmax,
                "tmin": tmin,
                "tmed": tmed,
                "amplitude_termica": max(0.0, tmax - tmin),
                "precipitacao": precipitacao,
                "umidade_relativa": float(umidade_relativa),
                "vento_max": vento_max,
                "radiacao": radiacao,
                "et0_hoje": et0_hoje,
                "et0_lag1": et0_lag1,
                "et0_media_7d": et0_media_7d,
                "tmed_media_7d": tmed,
                "precip_acum_7d": precip_acum_7d,
                "umidade_media_7d": float(umidade_relativa),
                "mes_sin": float(np.sin(2 * np.pi * mes / 12.0)),
                "mes_cos": float(np.cos(2 * np.pi * mes / 12.0)),
            }
        ]
    )[FEATURES]

    pred = float(model.predict(row)[0])
    st.metric("ET0 Prevista para Amanhã (D+1)", f"{pred:.2f} mm/dia", delta=f"{pred - et0_hoje:+.2f} mm vs hoje")
