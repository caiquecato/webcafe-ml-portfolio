"""Treinamento, tuning temporal (sem data leakage), explicabilidade e figuras científicas.

Critério de limpeza e outliers documentado:
1. Regras físicas: tmax >= tmin, umidade_relativa em [0, 100],
   precipitacao >= 0, vento_max >= 0, radiacao >= 0 e et0 >= 0.
2. Critério estatístico (IQR 1.5x): calculado exclusivamente sobre o conjunto
   de treino de cada fold para auditoria de extremos de et0, evitando vazamento.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "webcafe.db"
ARTIFACTS_DIR = ROOT / "artifacts"

FEATURES = [
    "altitude_m",
    "tmax",
    "tmin",
    "tmed",
    "amplitude_termica",
    "precipitacao",
    "umidade_relativa",
    "vento_max",
    "radiacao",
    "et0_hoje",
    "et0_lag1",
    "et0_media_7d",
    "tmed_media_7d",
    "precip_acum_7d",
    "umidade_media_7d",
    "mes_sin",
    "mes_cos",
]
TARGET = "target_et0_d1"

# Paleta editorial sóbria (carvão, grafite e único acento azul-petróleo)
INK = "#111827"
SLATE_DARK = "#1F2937"
SLATE_MID = "#6B7280"
SLATE_LIGHT = "#D1D5DB"
ACCENT = "#1D4ED8"
ACCENT_MUTED = "#0F766E"
WARN_MUTED = "#991B1B"


def load_and_prepare_data() -> tuple[pd.DataFrame, dict]:
    """Lê série histórica do SQLite, aplica regras físicas e cria features causais."""
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            """
            SELECT municipio, altitude_m, data, tmax, tmin, tmed,
                   precipitacao, umidade_relativa, vento_max, radiacao, et0
            FROM clima_diario
            WHERE is_futuro = 0
            ORDER BY municipio, data
            """,
            conn,
        )

    n_raw = len(df)
    valid_mask = (
        (df["tmax"] >= df["tmin"])
        & (df["umidade_relativa"].between(0, 100))
        & (df["precipitacao"] >= 0)
        & (df["vento_max"] >= 0)
        & (df["radiacao"] >= 0)
        & (df["et0"] >= 0)
    )
    df = df.loc[valid_mask].copy()
    n_after_physical = len(df)

    df["data_dt"] = pd.to_datetime(df["data"])
    df = df.sort_values(["municipio", "data_dt"]).reset_index(drop=True)

    grp = df.groupby("municipio", group_keys=False)
    df["amplitude_termica"] = df["tmax"] - df["tmin"]
    df["et0_hoje"] = df["et0"]
    df["et0_lag1"] = grp["et0"].shift(1)
    df["et0_media_7d"] = grp["et0"].transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["tmed_media_7d"] = grp["tmed"].transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["precip_acum_7d"] = grp["precipitacao"].transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["umidade_media_7d"] = grp["umidade_relativa"].transform(lambda s: s.rolling(7, min_periods=1).mean())

    mes = df["data_dt"].dt.month
    df["mes_sin"] = np.sin(2 * np.pi * mes / 12.0)
    df["mes_cos"] = np.cos(2 * np.pi * mes / 12.0)

    df[TARGET] = grp["et0"].shift(-1)
    df = df.dropna(subset=[TARGET]).sort_values(["data_dt", "municipio"]).reset_index(drop=True)

    audit = {
        "n_raw": int(n_raw),
        "n_removed_physical": int(n_raw - n_after_physical),
        "n_model_rows": int(len(df)),
        "date_start": str(df["data"].min()),
        "date_end": str(df["data"].max()),
        "outlier_criterion": (
            "Regras físicas (tmax>=tmin, UR em [0,100], chuva/vento/radiacao/et0>=0) "
            "+ monitoramento IQR (1.5x) calculado apenas no treino de cada fold."
        ),
    }
    return df, audit


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def build_candidate_grids() -> dict[str, list[tuple[str, callable]]]:
    """Define grades enxutas de hiperparâmetros por família de modelo."""
    return {
        "Ridge": [
            (f"alpha={a}", lambda a=a: Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", Ridge(alpha=a))]))
            for a in (0.1, 1.0, 10.0, 50.0, 100.0)
        ],
        "RandomForest": [
            (
                f"max_depth={d},min_leaf={leaf}",
                lambda d=d, leaf=leaf: Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", RandomForestRegressor(n_estimators=200, max_depth=d, min_samples_leaf=leaf, random_state=42, n_jobs=-1))]),
            )
            for d in (6, 10, None)
            for leaf in (2, 5)
        ],
        "HistGradientBoosting": [
            (
                f"max_depth={d},lr={lr}",
                lambda d=d, lr=lr: Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", HistGradientBoostingRegressor(max_iter=200, max_depth=d, learning_rate=lr, random_state=42))]),
            )
            for d in (4, 6)
            for lr in (0.03, 0.05)
        ],
    }


def generate_architecture_diagram() -> None:
    """Gera diagrama técnico monocromático ortogonal (300 DPI, sem caixas coloridas)."""
    fig, ax = plt.subplots(figsize=(11.5, 3.4), dpi=300, facecolor="#FFFFFF", layout="constrained")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")

    boxes = [
        (2, 12, 17, 13, "1. Ingestão (ETL)\n\nclima_planalto.csv\n(n = 2.976; 8 mun.)\nbuild_db.py -> SQLite"),
        (22.5, 12, 18, 13, "2. SQL Analítico\n\n01_limpeza_outliers.sql\n02_agregacao_mensal.sql\n03_janela_movel_7d.sql"),
        (44, 12, 18.5, 13, "3. Validação Temporal\n\nFeatures causais (t, t-7d)\nTimeSeriesSplit (5 folds)\nHoldout final (30 dias)"),
        (66, 12, 16.5, 13, "4. Seleção (Pipeline)\n\nRidge (alpha = 10,0)\nRF vs. HistGBR\nvs. Persistência"),
        (86, 12, 12, 13, "5. Entrega\n\nmodel.joblib\nmetrics.json\nStreamlit + CI"),
    ]

    for x, y, w, h, label in boxes:
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="square,pad=0.25",
            facecolor="#FFFFFF", edgecolor=INK, linewidth=0.9,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.3, color=INK, linespacing=1.35)

    arrows = [(19.4, 18.5, 22.1, 18.5), (40.9, 18.5, 43.6, 18.5), (62.9, 18.5, 65.6, 18.5), (82.9, 18.5, 85.6, 18.5)]
    for x1, y1, x2, y2 in arrows:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, linewidth=0.9, color=INK))

    ax.plot([2, 98], [8.5, 8.5], color=SLATE_LIGHT, linewidth=0.7)
    ax.text(
        2, 4.5,
        "Prevenção de vazamento: exclusão de is_futuro = 1; divisão por data única (max(data_treino) < min(data_validação)); "
        "auditoria IQR (1,5x) restrita ao treino de cada fold.",
        ha="left", va="center", fontsize=8.0, color=SLATE_MID,
    )

    fig.savefig(ARTIFACTS_DIR / "fig_00_arquitetura_pipeline.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def generate_figures(
    holdout_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    coef_df: pd.DataFrame,
    cv_summary: dict,
    mun_metrics_df: pd.DataFrame,
    best_name: str,
) -> None:
    """Gera figuras científicas sóbrias a 300 DPI, estilo editorial enxuto."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "axes.edgecolor": SLATE_DARK,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "xtick.color": SLATE_DARK,
        "ytick.color": SLATE_DARK,
    })

    generate_architecture_diagram()

    # Figura 1: 3 painéis diagnósticos no Holdout (linhas limpas, dispersão, resíduos)
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2), dpi=300, facecolor="#FFFFFF", layout="constrained")
    vc = holdout_df[holdout_df["municipio"] == "Vitória da Conquista"].sort_values("data")
    dates_vc = pd.to_datetime(vc["data"])

    axes[0].plot(dates_vc, vc[TARGET], label="Real (FAO-56)", color=INK, linewidth=1.6)
    axes[0].plot(dates_vc, vc["pred_best"], label=f"{best_name} (alpha=10)", color=ACCENT, linewidth=1.5)
    axes[0].plot(dates_vc, vc["et0_hoje"], label="Persistência", color=SLATE_MID, linestyle="--", linewidth=1.0)
    axes[0].set_title("A) Vitória da Conquista (n = 30 dias)", fontsize=9.5, fontweight="bold", loc="left", color=INK)
    axes[0].set_ylabel("ET0 D+1 (mm/dia)")
    axes[0].tick_params(axis="x", rotation=25, labelsize=8)
    axes[0].legend(frameon=False, fontsize=7.8, loc="lower left")
    axes[0].grid(axis="y", color="#E5E7EB", linewidth=0.6)

    y_true = holdout_df[TARGET].to_numpy()
    y_pred = holdout_df["pred_best"].to_numpy()
    residuo = holdout_df["residuo"].to_numpy()
    lims = [min(y_true.min(), y_pred.min()) - 0.3, max(y_true.max(), y_pred.max()) + 0.3]

    axes[1].scatter(y_true, y_pred, alpha=0.50, s=18, color=SLATE_DARK, edgecolors="none")
    axes[1].plot(lims, lims, color=ACCENT, linestyle="--", linewidth=1.1, label="y = x")
    axes[1].set_xlim(lims)
    axes[1].set_ylim(lims)
    axes[1].set_title("B) Previsto vs. Real (8 municípios)", fontsize=9.5, fontweight="bold", loc="left", color=INK)
    axes[1].set_xlabel("ET0 Real D+1 (mm/dia)")
    axes[1].set_ylabel("ET0 Prevista D+1 (mm/dia)")
    rmse_ho = root_mean_squared_error(y_true, y_pred)
    mae_ho = mean_absolute_error(y_true, y_pred)
    r2_ho = r2_score(y_true, y_pred)
    axes[1].text(
        0.04, 0.78,
        f"n = {len(y_true)}\nRMSE = {rmse_ho:.3f} mm/d\nMAE = {mae_ho:.3f} mm/d\nR² = {r2_ho:.3f}",
        transform=axes[1].transAxes, fontsize=8.0, color=INK,
    )
    axes[1].legend(frameon=False, loc="lower right", fontsize=8)
    axes[1].grid(color="#E5E7EB", linewidth=0.5)

    sd_res = float(np.std(residuo))
    axes[2].scatter(y_pred, residuo, alpha=0.50, s=18, color=SLATE_DARK, edgecolors="none")
    axes[2].axhline(0.0, color=INK, linestyle="-", linewidth=1.0, label="Erro zero")
    axes[2].axhline(sd_res, color=SLATE_MID, linestyle="--", linewidth=0.9, label=f"±1 DP (±{sd_res:.2f} mm/d)")
    axes[2].axhline(-sd_res, color=SLATE_MID, linestyle="--", linewidth=0.9)
    axes[2].set_title("C) Resíduos no Holdout", fontsize=9.5, fontweight="bold", loc="left", color=INK)
    axes[2].set_xlabel("ET0 Prevista D+1 (mm/dia)")
    axes[2].set_ylabel("Real - Previsto (mm/dia)")
    axes[2].legend(frameon=False, loc="upper right", fontsize=8)
    axes[2].grid(axis="y", color="#E5E7EB", linewidth=0.5)

    fig.savefig(ARTIFACTS_DIR / "fig_01_holdout_previsto_vs_real.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Figura 2: 2 painéis de explicabilidade (estilo sóbrio, sem hachura pesada)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=300, facecolor="#FFFFFF", layout="constrained")
    top_perm = importance_df.head(10).iloc[::-1]
    axes[0].barh(
        top_perm["feature"], top_perm["importance_mean"], xerr=top_perm["importance_std"],
        color=SLATE_DARK, ecolor=SLATE_MID, capsize=2.5, height=0.58,
    )
    axes[0].set_xlim(left=0)
    axes[0].set_title("A) Importância por Permutação (Holdout, 15 rep.)", fontsize=9.5, fontweight="bold", loc="left", color=INK)
    axes[0].set_xlabel("Aumento médio no RMSE ± 1 DP (mm/dia)")
    axes[0].grid(axis="x", color="#E5E7EB", linewidth=0.5)

    top_coef = coef_df.head(10).iloc[::-1]
    colors_coef = [ACCENT if v >= 0 else WARN_MUTED for v in top_coef["coef_padronizado"]]
    axes[1].barh(top_coef["feature"], top_coef["coef_padronizado"], color=colors_coef, height=0.58)
    axes[1].axvline(0.0, color=INK, linewidth=0.8)
    axes[1].set_title("B) Coeficientes Padronizados (Ridge alpha=10,0)", fontsize=9.5, fontweight="bold", loc="left", color=INK)
    axes[1].set_xlabel("Efeito padronizado sobre ET0 D+1 (mm/dia por DP)")
    axes[1].grid(axis="x", color="#E5E7EB", linewidth=0.5)

    fig.savefig(ARTIFACTS_DIR / "fig_02_importancia_variaveis.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Figura 3: Cleveland dot-plot para CV (não-zero) + barras horizontais limpas por município
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4), dpi=300, facecolor="#FFFFFF", layout="constrained")
    order_cv = sorted(cv_summary.keys(), key=lambda k: cv_summary[k]["rmse_mean"], reverse=True)
    labels_cv = [k.replace("_", " ") for k in order_cv]
    means_cv = [cv_summary[k]["rmse_mean"] for k in order_cv]
    stds_cv = [cv_summary[k]["rmse_std"] for k in order_cv]
    y_pos = np.arange(len(order_cv))

    axes[0].errorbar(means_cv, y_pos, xerr=stds_cv, fmt="o", color=INK, ecolor=SLATE_MID, elinewidth=1.2, capsize=3, markersize=6)
    axes[0].scatter([means_cv[-1]], [y_pos[-1]], color=ACCENT, s=55, zorder=4)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels_cv)
    axes[0].set_ylim(-0.45, len(order_cv) - 0.35)
    axes[0].set_xlim(0.55, 0.90)
    axes[0].set_xlabel("RMSE médio ± 1 DP (mm/dia) [eixo não-zero]")
    axes[0].set_title("A) Validação Cruzada Temporal (5 folds)", fontsize=9.5, fontweight="bold", loc="left", color=INK, pad=10)
    axes[0].grid(axis="x", color="#E5E7EB", linewidth=0.6)
    for y_i, m, s in zip(y_pos, means_cv, stds_cv):
        axes[0].text(m, y_i + 0.14, f"{m:.3f} ± {s:.3f}", ha="center", va="bottom", fontsize=7.8, color=SLATE_DARK)

    mun_sorted = mun_metrics_df.sort_values("rmse_best", ascending=False)
    y_m = np.arange(len(mun_sorted))
    h = 0.34
    axes[1].barh(y_m + h / 2, mun_sorted["rmse_baseline"], height=h, label="Persistência", color=SLATE_LIGHT)
    axes[1].barh(y_m - h / 2, mun_sorted["rmse_best"], height=h, label=f"{best_name} (alpha=10)", color=ACCENT_MUTED)
    axes[1].set_yticks(y_m)
    axes[1].set_yticklabels(mun_sorted["municipio"])
    axes[1].set_xlim(0, max(mun_sorted["rmse_baseline"].max(), mun_sorted["rmse_best"].max()) * 1.15)
    axes[1].set_xlabel("RMSE no Holdout de 30 dias (mm/dia)")
    axes[1].set_title("B) Holdout por Município (n = 30 dias/mun.)", fontsize=9.5, fontweight="bold", loc="left", color=INK, pad=16)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    axes[1].grid(axis="x", color="#E5E7EB", linewidth=0.6)

    fig.savefig(ARTIFACTS_DIR / "fig_03_comparacao_modelos_municipios.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def train_and_evaluate() -> dict:
    df, audit = load_and_prepare_data()

    unique_dates = np.sort(df["data"].unique())
    holdout_dates = set(unique_dates[-30:])
    cv_df = df[~df["data"].isin(holdout_dates)].reset_index(drop=True)
    holdout_df = df[df["data"].isin(holdout_dates)].reset_index(drop=True)

    cv_dates = np.sort(cv_df["data"].unique())
    tscv = TimeSeriesSplit(n_splits=5)
    date_folds = list(tscv.split(cv_dates))

    baseline_scores = []
    iqr_outliers_train_total = 0
    for fold_idx, (tr_d_idx, va_d_idx) in enumerate(date_folds, start=1):
        tr_dates = set(cv_dates[tr_d_idx])
        va_dates = set(cv_dates[va_d_idx])
        assert max(tr_dates) < min(va_dates), f"Vazamento temporal detectado no fold {fold_idx}"

        y_tr = cv_df.loc[cv_df["data"].isin(tr_dates), TARGET].to_numpy()
        va_mask = cv_df["data"].isin(va_dates)
        y_va = cv_df.loc[va_mask, TARGET].to_numpy()
        baseline_scores.append(evaluate_predictions(y_va, cv_df.loc[va_mask, "et0_hoje"].to_numpy()))

        q1, q3 = np.quantile(y_tr, [0.25, 0.75])
        iqr = q3 - q1
        iqr_outliers_train_total += int(((y_tr < q1 - 1.5 * iqr) | (y_tr > q3 + 1.5 * iqr)).sum())

    cv_summary = {
        "Baseline_Persistencia": {
            "best_params": "et0_d+1 = et0_hoje",
            "rmse_mean": round(float(np.mean([s["rmse"] for s in baseline_scores])), 4),
            "rmse_std": round(float(np.std([s["rmse"] for s in baseline_scores])), 4),
            "mae_mean": round(float(np.mean([s["mae"] for s in baseline_scores])), 4),
            "r2_mean": round(float(np.mean([s["r2"] for s in baseline_scores])), 4),
        }
    }

    best_factories = {}
    for family, grid in build_candidate_grids().items():
        best_family_rmse = float("inf")
        best_family_summary = None
        best_family_factory = None
        for params_label, factory in grid:
            scores = []
            for tr_d_idx, va_d_idx in date_folds:
                tr_dates = set(cv_dates[tr_d_idx])
                va_dates = set(cv_dates[va_d_idx])
                tr_mask = cv_df["data"].isin(tr_dates)
                va_mask = cv_df["data"].isin(va_dates)
                pipe = factory()
                pipe.fit(cv_df.loc[tr_mask, FEATURES], cv_df.loc[tr_mask, TARGET].to_numpy())
                preds = pipe.predict(cv_df.loc[va_mask, FEATURES])
                scores.append(evaluate_predictions(cv_df.loc[va_mask, TARGET].to_numpy(), preds))

            mean_rmse = float(np.mean([s["rmse"] for s in scores]))
            if mean_rmse < best_family_rmse:
                best_family_rmse = mean_rmse
                best_family_factory = factory
                best_family_summary = {
                    "best_params": params_label,
                    "rmse_mean": round(mean_rmse, 4),
                    "rmse_std": round(float(np.std([s["rmse"] for s in scores])), 4),
                    "mae_mean": round(float(np.mean([s["mae"] for s in scores])), 4),
                    "r2_mean": round(float(np.mean([s["r2"] for s in scores])), 4),
                }
        cv_summary[family] = best_family_summary
        best_factories[family] = best_family_factory

    best_name = min(best_factories, key=lambda k: cv_summary[k]["rmse_mean"])
    best_pipe = best_factories[best_name]()
    best_pipe.fit(cv_df[FEATURES], cv_df[TARGET].to_numpy())

    X_ho, y_ho = holdout_df[FEATURES], holdout_df[TARGET].to_numpy()
    holdout_df = holdout_df.copy()
    holdout_df["pred_best"] = best_pipe.predict(X_ho)
    holdout_df["residuo"] = holdout_df[TARGET] - holdout_df["pred_best"]

    holdout_metrics = {
        "Baseline_Persistencia": {
            k: round(v, 4) for k, v in evaluate_predictions(y_ho, X_ho["et0_hoje"].to_numpy()).items()
        },
        best_name: {
            k: round(v, 4) for k, v in evaluate_predictions(y_ho, holdout_df["pred_best"].to_numpy()).items()
        },
    }

    perm = permutation_importance(
        best_pipe, X_ho, y_ho, n_repeats=15, random_state=42, scoring="neg_root_mean_squared_error"
    )
    importance_df = pd.DataFrame(
        {
            "feature": FEATURES,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    coefs = getattr(best_pipe.named_steps["model"], "coef_", np.zeros(len(FEATURES)))
    coef_df = pd.DataFrame({"feature": FEATURES, "coef_padronizado": coefs})
    coef_df["abs_coef"] = coef_df["coef_padronizado"].abs()
    coef_df = coef_df.sort_values("abs_coef", ascending=False).drop(columns=["abs_coef"])

    mun_rows = []
    for mun, grp in holdout_df.groupby("municipio"):
        m_base = evaluate_predictions(grp[TARGET].to_numpy(), grp["et0_hoje"].to_numpy())
        m_best = evaluate_predictions(grp[TARGET].to_numpy(), grp["pred_best"].to_numpy())
        mun_rows.append(
            {
                "municipio": mun,
                "altitude_m": float(grp["altitude_m"].iloc[0]),
                "rmse_baseline": round(m_base["rmse"], 4),
                "rmse_best": round(m_best["rmse"], 4),
                "mae_best": round(m_best["mae"], 4),
                "r2_best": round(m_best["r2"], 4),
            }
        )
    mun_metrics_df = pd.DataFrame(mun_rows).sort_values("rmse_best")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    # Remove figura antiga se existir para manter artifacts/ limpo
    old_fig3 = ARTIFACTS_DIR / "fig_03_erro_por_municipio.png"
    if old_fig3.exists():
        old_fig3.unlink()

    joblib.dump(best_pipe, ARTIFACTS_DIR / "model.joblib")
    holdout_df[["municipio", "altitude_m", "data", TARGET, "et0_hoje", "pred_best", "residuo"]].to_csv(
        ARTIFACTS_DIR / "holdout_predictions.csv", index=False, encoding="utf-8-sig"
    )
    generate_figures(holdout_df, importance_df, coef_df, cv_summary, mun_metrics_df, best_name)

    report = {
        "target": TARGET,
        "features": FEATURES,
        "audit": {**audit, "iqr_outliers_flagged_in_cv_train_folds": iqr_outliers_train_total},
        "cv_strategy": "TimeSeriesSplit(n_splits=5) agrupado por data única (sem vazamento)",
        "cv_summary": cv_summary,
        "best_model": best_name,
        "holdout_days": 30,
        "holdout_range": [str(holdout_df["data"].min()), str(holdout_df["data"].max())],
        "holdout_metrics": holdout_metrics,
        "feature_importance": importance_df.round(4).to_dict(orient="records"),
        "standardized_coefficients": coef_df.round(4).to_dict(orient="records"),
        "municipality_holdout": mun_metrics_df.to_dict(orient="records"),
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Figuras científicas e métricas regeneradas com sucesso.")
    return report


if __name__ == "__main__":
    train_and_evaluate()
