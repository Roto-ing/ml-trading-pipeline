# Este archivo: analisis exploratorio y figuras (Matplotlib y Seaborn).
"""Análisis exploratorio (R6) y figuras de resultados con Matplotlib + Seaborn.

Todas las funciones guardan PNG a 160 dpi en ``out_dir`` y devuelven la ruta.
Paleta única para todo el proyecto (consistencia visual en paper y dashboard).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy import stats  # noqa: E402

PALETTE = {
    "primary": "#1f5fa8",
    "secondary": "#e07b39",
    "positive": "#2e8b57",
    "negative": "#c0392b",
    "neutral": "#7f8c8d",
    "accent": "#6c4fa3",
}
SESSION_ORDER = ["Asia", "Londres", "Solape LDN-NY", "Nueva York", "Cierre"]


def _style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, out_dir: Path, name: str) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def session_of(hours: pd.Index | np.ndarray) -> np.ndarray:
    h = np.asarray(hours)
    return np.select([h < 7, h < 12, h < 16, h < 21], SESSION_ORDER[:4], default="Cierre")


# ---------------------------------------------------------------------------
# EDA (R6: ≥ 6 visualizaciones)
# ---------------------------------------------------------------------------

def fig_price_volatility(data: pd.DataFrame, out: Path) -> str:
    r = np.log(data["Close"]).diff()
    rv = r.rolling(24 * 5).std() * np.sqrt(24 * 252)
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True, height_ratios=[2, 1])
    axes[0].plot(data.index, data["Close"], color=PALETTE["primary"], lw=0.8)
    axes[0].set_title("EUR/USD H1 – precio de cierre")
    axes[0].set_ylabel("Precio")
    axes[1].fill_between(rv.index, rv, color=PALETTE["secondary"], alpha=0.6, lw=0)
    axes[1].set_ylabel("Vol. anual. (5d)")
    axes[1].set_title("Volatilidad realizada móvil – clustering de volatilidad")
    return _save(fig, out, "eda_01_price_volatility")


def fig_return_distribution(data: pd.DataFrame, out: Path) -> str:
    r = np.log(data["Close"]).diff().dropna() * 1e4
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(r, bins=200, stat="density", ax=axes[0], color=PALETTE["primary"], alpha=0.55, edgecolor=None)
    x = np.linspace(r.quantile(0.001), r.quantile(0.999), 400)
    axes[0].plot(x, stats.norm.pdf(x, r.mean(), r.std()), color=PALETTE["negative"], lw=1.4, label="Normal")
    axes[0].set_xlim(x.min(), x.max())
    axes[0].set_title(f"Retornos H1 (pb) – curtosis exceso = {stats.kurtosis(r):.1f}")
    axes[0].set_xlabel("Log-retorno (puntos básicos)")
    axes[0].legend()
    stats.probplot(r, dist="norm", plot=axes[1])
    axes[1].get_lines()[0].set(markersize=2, color=PALETTE["primary"], alpha=0.5)
    axes[1].get_lines()[1].set(color=PALETTE["negative"])
    axes[1].set_title("Q-Q vs Normal – colas pesadas")
    return _save(fig, out, "eda_02_return_distribution")


_EN = {
    "Rango por vela según hora UTC – estacionalidad de sesiones": "Range per bar by UTC hour – session seasonality",
    "Hora UTC": "UTC hour", "Rango High–Low (pips)": "High–Low range (pips)", "Sesión": "Session",
    "Curva de capital fuera de muestra (walk-forward encadenado)": "Out-of-sample equity (chained walk-forward)",
    "Capital (USD)": "Equity (USD)", "Drawdown (%)": "Drawdown (%)", "Curva underwater": "Underwater curve",
    "Probabilidad predicha": "Predicted probability", "Frecuencia observada TP": "Observed TP frequency",
    "Diagrama de confiabilidad (OOS)": "Reliability diagram (OOS)", "bruta": "raw", "calibrada": "calibrated",
    "Densidad de probabilidades calibradas": "Density of calibrated probabilities",
    "Workers / núcleos (n)": "Workers / cores (n)", "Escalamiento fuerte": "Strong scaling",
    "Ideal (lineal)": "Ideal (linear)", "Eficiencia E_n = S_n/n": "Efficiency E_n = S_n/n",
    "Eficiencia paralela": "Parallel efficiency",
}


def _t(text: str, lang: str) -> str:
    return _EN.get(text, text) if lang == "en" else text


def fig_hourly_boxplot(data: pd.DataFrame, out: Path, lang: str = "es") -> str:
    frame = pd.DataFrame({"hour": data.index.hour, "range_pips": (data["High"] - data["Low"]) * 1e4})
    frame["session"] = session_of(frame["hour"])
    if lang == "en":
        frame["session"] = frame["session"].map({"Asia": "Asia", "Londres": "London", "Solape LDN-NY": "LDN-NY overlap",
                                                 "Nueva York": "New York", "Cierre": "Close"})
        order = ["Asia", "London", "LDN-NY overlap", "New York", "Close"]
    else:
        order = SESSION_ORDER
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.boxplot(data=frame, x="hour", y="range_pips", hue="session", hue_order=order,
                dodge=False, showfliers=False, ax=ax, palette="Set2", linewidth=0.7)
    ax.set_title(_t("Rango por vela según hora UTC – estacionalidad de sesiones", lang))
    ax.set_xlabel(_t("Hora UTC", lang))
    ax.set_ylabel(_t("Rango High–Low (pips)", lang))
    ax.legend(title=_t("Sesión", lang), ncol=5, fontsize=8, loc="upper left")
    return _save(fig, out, "eda_03_hourly_range_boxplot" + ("_en" if lang == "en" else ""))


def fig_correlation_heatmap(X: pd.DataFrame, out: Path, max_features: int = 28) -> str:
    numeric = X.drop(columns=["Open", "High", "Low", "Close", "Volume"], errors="ignore").select_dtypes("number")
    numeric = numeric.loc[:, numeric.std() > 0]
    cols = numeric.var().sort_values(ascending=False).index[:max_features]
    corr = numeric[cols].corr(method="spearman")
    g = sns.clustermap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, figsize=(10, 9),
                       cbar_kws={"label": "ρ de Spearman"}, linewidths=0.2, xticklabels=True, yticklabels=True)
    g.fig.suptitle("Correlación de Spearman entre features (clustering jerárquico)", y=1.02, weight="bold")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "eda_04_feature_correlation.png"
    g.savefig(path, bbox_inches="tight")
    plt.close(g.fig)
    return str(path)


def fig_pairplot(X: pd.DataFrame, y: pd.Series, features: list[str], out: Path) -> str:
    cols = [c for c in features if c in X.columns][:4]
    frame = X[cols].copy()
    frame["meta_label"] = y.reindex(frame.index).map({0: "SL/Tiempo (0)", 1: "TP (1)"})
    frame = frame.dropna().sample(min(2000, len(frame)), random_state=7)
    g = sns.pairplot(frame, hue="meta_label", corner=True, plot_kws={"s": 8, "alpha": 0.45},
                     palette={"SL/Tiempo (0)": PALETTE["neutral"], "TP (1)": PALETTE["positive"]})
    g.fig.suptitle("Pairplot de features seleccionadas por meta-etiqueta", y=1.02, weight="bold")
    path = out / "eda_05_pairplot_selected.png"
    g.savefig(path, bbox_inches="tight")
    plt.close(g.fig)
    return str(path)


def fig_feature_violin(X: pd.DataFrame, y: pd.Series, features: list[str], out: Path) -> str:
    cols = [c for c in features if c in X.columns][:6]
    z = (X[cols] - X[cols].median()) / (X[cols].quantile(0.75) - X[cols].quantile(0.25)).replace(0, np.nan)
    long = z.assign(label=y.reindex(z.index).values).melt(id_vars="label", var_name="feature", value_name="z")
    long = long.dropna()
    long = long[long["z"].between(-4, 4)]
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.violinplot(data=long, x="feature", y="z", hue="label", split=True, inner="quart", ax=ax,
                   palette={0: PALETTE["neutral"], 1: PALETTE["positive"]}, linewidth=0.6, cut=0)
    ax.set_title("Distribución robusta (mediana/IQR) por clase – poder discriminante marginal")
    ax.set_xlabel("")
    ax.set_ylabel("z robusto")
    ax.tick_params(axis="x", rotation=20)
    return _save(fig, out, "eda_06_feature_violin_by_label")


def fig_autocorrelation(data: pd.DataFrame, out: Path, lags: int = 72) -> str:
    r = np.log(data["Close"]).diff().dropna().to_numpy()

    def acf(x: np.ndarray, k: int) -> np.ndarray:
        x = x - x.mean()
        denom = np.dot(x, x)
        return np.array([np.dot(x[:-i], x[i:]) / denom for i in range(1, k + 1)])

    a_r, a_abs = acf(r, lags), acf(np.abs(r), lags)
    band = 1.96 / np.sqrt(len(r))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(np.arange(1, lags + 1) - 0.2, a_r, width=0.4, color=PALETTE["primary"], label="r_t")
    ax.bar(np.arange(1, lags + 1) + 0.2, a_abs, width=0.4, color=PALETTE["secondary"], label="|r_t|")
    ax.axhspan(-band, band, color="grey", alpha=0.2, label="IC 95 % ruido blanco")
    ax.set_title("ACF: retornos ≈ ruido; |retornos| con memoria (picos diarios cada 24 h)")
    ax.set_xlabel("Rezago (horas)")
    ax.legend(ncol=3)
    return _save(fig, out, "eda_07_autocorrelation")


def fig_dow_hour_heatmap(data: pd.DataFrame, out: Path) -> str:
    frame = pd.DataFrame({"dow": data.index.dayofweek, "hour": data.index.hour,
                          "range": (data["High"] - data["Low"]) * 1e4})
    pivot = frame.pivot_table(index="dow", columns="hour", values="range", aggfunc="mean")
    pivot.index = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"][: len(pivot)] if len(pivot) <= 7 else pivot.index
    fig, ax = plt.subplots(figsize=(11, 3.4))
    sns.heatmap(pivot, cmap="mako_r", ax=ax, cbar_kws={"label": "pips"}, linewidths=0.2)
    ax.set_title("Rango medio por día de la semana × hora UTC")
    ax.set_xlabel("Hora UTC")
    ax.set_ylabel("")
    return _save(fig, out, "eda_08_dow_hour_heatmap")


def fig_label_balance(y: pd.Series, out: Path) -> str:
    monthly = y.groupby(y.index.to_period("Q")).agg(["mean", "size"])
    fig, ax1 = plt.subplots(figsize=(10, 3.6))
    ax1.bar(monthly.index.astype(str), monthly["size"], color=PALETTE["neutral"], alpha=0.5, label="Eventos")
    ax1.set_ylabel("Eventos primarios")
    ax2 = ax1.twinx()
    ax2.plot(monthly.index.astype(str), monthly["mean"], color=PALETTE["positive"], marker="o", label="Tasa TP")
    ax2.axhline(0.4, color=PALETTE["negative"], ls="--", lw=1, label="Break-even 1.5:1 (0.40)")
    ax2.set_ylabel("Tasa de meta-etiqueta 1")
    ax1.tick_params(axis="x", rotation=60, labelsize=7)
    ax1.set_title("Eventos y tasa base de la triple barrera por trimestre (desbalance y deriva)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    return _save(fig, out, "eda_09_label_balance")


def run_eda(data: pd.DataFrame, X: pd.DataFrame, y: pd.Series, selected: list[str], out_dir: str | Path) -> list[str]:
    _style()
    out = Path(out_dir)
    return [
        fig_price_volatility(data, out), fig_return_distribution(data, out), fig_hourly_boxplot(data, out),
        fig_correlation_heatmap(X, out), fig_pairplot(X, y, selected, out), fig_feature_violin(X, y, selected, out),
        fig_autocorrelation(data, out), fig_dow_hour_heatmap(data, out), fig_label_balance(y, out),
    ]


# ---------------------------------------------------------------------------
# Figuras de resultados
# ---------------------------------------------------------------------------

def fig_oos_equity(curves: dict[str, pd.Series], folds: pd.DataFrame, out: Path, lang: str = "es") -> str:
    _style()
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, height_ratios=[2.2, 1])
    colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["neutral"], PALETTE["accent"]]
    for (name, s), c in zip(curves.items(), colors):
        if s.empty:
            continue
        axes[0].plot(s.index, s.values, lw=1.2, label=name, color=c)
        dd = (s / s.cummax() - 1) * 100
        axes[1].plot(dd.index, dd.values, lw=0.9, color=c)
    for _, row in folds.drop_duplicates("fold").iterrows():
        axes[0].axvline(pd.Timestamp(row["test_start"]), color="grey", lw=0.6, ls=":")
    axes[0].set_title(_t("Curva de capital fuera de muestra (walk-forward encadenado)", lang))
    axes[0].set_ylabel(_t("Capital (USD)", lang))
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel(_t("Drawdown (%)", lang))
    axes[1].set_title(_t("Curva underwater", lang))
    return _save(fig, out, "res_01_oos_equity_drawdown" + ("_en" if lang == "en" else ""))


def fig_reliability(preds: pd.DataFrame, out: Path, n_bins: int = 10, lang: str = "es") -> str:
    from .advanced_metrics import reliability_table

    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for variant, grp in preds.groupby("variant"):
        for col, ls, lab in (("p_raw", ":", _t("bruta", lang)), ("p", "-", _t("calibrada", lang))):
            t = reliability_table(grp["y"], np.clip(grp[col], 0, 1), n_bins)
            axes[0].plot(t["mean_predicted"], t["fraction_positive"], ls, marker="o", ms=3, label=f"{variant} {lab}")
    axes[0].plot([0, 1], [0, 1], color="k", lw=0.8)
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel(_t("Probabilidad predicha", lang))
    axes[0].set_ylabel(_t("Frecuencia observada TP", lang))
    axes[0].set_title(_t("Diagrama de confiabilidad (OOS)", lang))
    axes[0].legend(fontsize=7)
    sns.kdeplot(data=preds, x="p", hue="variant", ax=axes[1], fill=True, common_norm=False, alpha=0.3)
    axes[1].set_title(_t("Densidad de probabilidades calibradas", lang))
    return _save(fig, out, "res_02_reliability" + ("_en" if lang == "en" else ""))


def fig_speedup(table: pd.DataFrame, out: Path, lang: str = "es") -> str:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for workload, grp in table.groupby("workload"):
        axes[0].plot(grp["workers"], grp["speedup"], marker="o", label=workload)
        axes[1].plot(grp["workers"], grp["efficiency"], marker="o", label=workload)
    mx = int(table["workers"].max())
    axes[0].plot([1, mx], [1, mx], "k--", lw=0.8, label=_t("Ideal (lineal)", lang))
    axes[0].set_xlabel(_t("Workers / núcleos (n)", lang))
    axes[0].set_ylabel("Speedup S_n = T_1/T_n")
    axes[0].set_title(_t("Escalamiento fuerte", lang))
    axes[0].legend(fontsize=7)
    axes[1].axhline(1.0, color="k", ls="--", lw=0.8)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_xlabel(_t("Workers / núcleos (n)", lang))
    axes[1].set_ylabel(_t("Eficiencia E_n = S_n/n", lang))
    axes[1].set_title(_t("Eficiencia paralela", lang))
    return _save(fig, out, "res_03_speedup_efficiency" + ("_en" if lang == "en" else ""))


def fig_montecarlo(mc: pd.DataFrame, out: Path) -> str:
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, col, title in zip(axes, ("return", "sharpe", "brier"),
                              ("Retorno por camino", "Sharpe por camino", "Brier por camino")):
        sns.histplot(data=mc, x=col, hue="variant" if "variant" in mc else None, ax=ax, bins=20, element="step")
        ax.set_title(title)
    return _save(fig, out, "res_04_montecarlo")


def fig_monthly_heatmap(equity: pd.Series, out: Path, name: str = "res_05_monthly_returns") -> str:
    _style()
    monthly = equity.resample("ME").last().pct_change().dropna() * 100
    if monthly.empty:
        monthly = pd.Series([0.0], index=[equity.index[-1]])
    pivot = pd.DataFrame({"year": monthly.index.year, "month": monthly.index.month, "r": monthly.values}).pivot(
        index="year", columns="month", values="r")
    fig, ax = plt.subplots(figsize=(10, 2.8))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn", center=0, ax=ax, cbar_kws={"label": "%"})
    ax.set_title("Retorno mensual OOS (%) – estrategia optimizada")
    return _save(fig, out, name)


def fig_importance(importances: dict[str, float], out: Path) -> str:
    _style()
    s = pd.Series(importances).sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    s.plot.barh(ax=ax, color=PALETTE["primary"])
    ax.set_title("Importancia media de features (folds walk-forward)")
    return _save(fig, out, "res_06_feature_importance")


def fig_folds(folds: pd.DataFrame, out: Path) -> str:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    sns.barplot(data=folds, x="fold", y="return", hue="variant", ax=axes[0])
    axes[0].axhline(0, color="k", lw=0.7)
    axes[0].set_title("Retorno por fold de test")
    long = folds.melt(id_vars=["fold", "variant"], value_vars=["brier", "brier_reference"], var_name="m", value_name="v")
    sns.lineplot(data=long, x="fold", y="v", hue="variant", style="m", markers=True, ax=axes[1])
    axes[1].axhline(0.20, color=PALETTE["negative"], ls="--", lw=0.8)
    axes[1].set_title("Brier OOS vs referencia (tasa base de train)")
    return _save(fig, out, "res_07_fold_metrics")


def save_all_results(context: dict[str, Any], out_dir: str | Path) -> list[str]:
    out = Path(out_dir)
    paths = []
    for fn, args in context.items():
        try:
            paths.append(fn(*args, out))
        except Exception as exc:  # una figura fallida no detiene el pipeline
            print(f"[figuras] {getattr(fn, '__name__', fn)} falló: {exc}")
    return paths
