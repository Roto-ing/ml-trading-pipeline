# Este archivo: analisis exploratorio sobre los datos reales.
"""EDA sobre los datos reales M15 + contexto USD y evidencia de los experimentos (Matplotlib/Seaborn).

Ocho figuras: 1 precio y volatilidad realizada · 2 distribución de retornos M15 (colas) · 3 rango por hora UTC y día ·
4 correlación móvil con DXY/GBPUSD/USDJPY · 5 calidad de datos (cobertura diaria y huecos) · 6 coste de ejecución en R
por hora · 7 tasa positiva neta por horizonte y TP/SL · 8 evidencia de validation por experimento.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy import stats  # noqa: E402

from .data import OHLCVDataLoader  # noqa: E402
from .data_sources import RAW_DIR, load_utc  # noqa: E402
from .eda import PALETTE, _save, _style  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LANG = "es"


def T(es: str, en: str) -> str:
    return en if LANG == "en" else es


def _load(name: str) -> pd.DataFrame:
    return load_utc(RAW_DIR / name)


def fig_price_vol(eur: pd.DataFrame, out: Path) -> str:
    r = np.log(eur["Close"]).diff()
    rv = r.rolling(96 * 5).std() * np.sqrt(96 * 252)
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax[0].plot(eur.index, eur["Close"], color=PALETTE["primary"], lw=0.7)
    ax[0].set_ylabel("EUR/USD (M15)")
    ax[0].set_title(T("Precio y volatilidad realizada anualizada (ventana 5 días)", "Price and annualised realised volatility (5-day window)"))
    ax[1].plot(rv.index, rv * 100, color=PALETTE["secondary"], lw=0.8)
    ax[1].set_ylabel(T("Vol. realizada (%)", "Realised vol. (%)"))
    return _save(fig, out, "real_01_price_volatility")


def fig_returns(eur: pd.DataFrame, out: Path) -> str:
    r = np.log(eur["Close"]).diff().dropna() * 1e4  # pips aprox.
    r = r[(r != 0)]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    sns.histplot(r, bins=120, stat="density", color=PALETTE["primary"], ax=ax[0], edgecolor=None)
    xs = np.linspace(r.quantile(0.001), r.quantile(0.999), 300)
    ax[0].plot(xs, stats.norm.pdf(xs, r.mean(), r.std()), color=PALETTE["negative"], lw=1.2, label=T("Normal ajustada", "Fitted normal"))
    ax[0].set_xlim(xs[0], xs[-1])
    ax[0].set_xlabel(T("Retorno M15 (bp)", "M15 return (bp)"))
    ax[0].set_title(T(f"Colas pesadas: curtosis = {stats.kurtosis(r):.1f}", f"Heavy tails: kurtosis = {stats.kurtosis(r):.1f}"))
    ax[0].legend(frameon=False)
    stats.probplot(r, dist="norm", plot=ax[1])
    ax[1].get_lines()[0].set_markersize(2)
    ax[1].set_title(T("QQ-plot frente a la Normal", "QQ-plot against the normal"))
    return _save(fig, out, "real_02_return_distribution")


def fig_range_heatmap(eur: pd.DataFrame, out: Path) -> str:
    rng_pips = (eur["High"] - eur["Low"]) * 1e4
    pivot = rng_pips.groupby([eur.index.dayofweek, eur.index.hour]).mean().unstack(0)
    names = T("Lun Mar Mié Jue Vie Sáb Dom", "Mon Tue Wed Thu Fri Sat Sun").split()
    pivot.columns = [names[int(c)] for c in pivot.columns]  # por número de día: la sesión del domingo (21–23 UTC) existe, el sábado no
    fig, ax = plt.subplots(figsize=(7, 5.4))
    sns.heatmap(pivot, cmap="YlOrBr", ax=ax, cbar_kws={"label": T("Rango M15 medio (pips)", "Mean M15 range (pips)")})
    ax.set_ylabel(T("Hora UTC", "UTC hour"))
    ax.set_title(T("Rango medio por hora UTC y día: la liquidez concentra la oportunidad (y el coste relativo)", "Mean range by UTC hour and weekday: liquidity concentrates opportunity"), fontsize=9)
    return _save(fig, out, "real_03_range_hour_dow")


def fig_cross_corr(eur: pd.DataFrame, others: dict[str, pd.DataFrame], out: Path) -> str:
    r_eur = np.log(eur["Close"]).diff().resample("1D").sum()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"]]
    for (alias, df), color in zip(others.items(), colors):
        r = np.log(df["Close"]).diff().resample("1D").sum()
        corr = r_eur.rolling(60).corr(r)
        ax.plot(corr.index, corr, lw=1.0, label=alias.upper(), color=color)
    ax.axhline(0, color=PALETTE["neutral"], lw=0.6)
    ax.set_ylabel(T("Correlación móvil (60 días, retornos diarios)", "Rolling correlation (60 d, daily returns)"))
    ax.set_title(T("EUR/USD frente a DXY, GBP/USD y USD/JPY: relaciones cambiantes, no constantes", "EUR/USD vs DXY, GBP/USD and USD/JPY: changing, not constant, relationships"))
    ax.legend(frameon=False, ncol=3)
    return _save(fig, out, "real_04_cross_asset_correlation")


def fig_data_quality(manifest: dict, eur: pd.DataFrame, out: Path) -> str:
    daily = eur.groupby(eur.index.date).size()
    daily.index = pd.to_datetime(daily.index)
    wk = daily[daily.index.dayofweek < 5]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [2, 1.2]})
    ax[0].plot(wk.index, wk.values, lw=0.5, color=PALETTE["primary"])
    ax[0].axhline(96, color=PALETTE["positive"], ls="--", lw=0.8, label=T("96 velas (día completo)", "96 bars (full day)"))
    ax[0].set_ylabel(T("Velas M15 por día laborable", "M15 bars per weekday"))
    ax[0].set_title(T("Cobertura diaria: caídas = festivos (24/12, 31/12) y medios días", "Daily coverage: dips = holidays (Dec 24/31) and half days"), fontsize=9)
    ax[0].legend(frameon=False)
    files = manifest["files"]
    names = [k.replace("_mt5.csv", "").replace(".csv", "") for k in files]
    flags = pd.DataFrame({
        T("duplicados", "duplicates"): [f["audit"]["duplicates"] for f in files.values()],
        T("OHLC inválidas", "invalid OHLC"): [f["audit"]["invalid_ohlc_bars"] for f in files.values()],
        T("huecos intrasemana", "intraweek gaps"): [f["audit"]["unexpected_intraweek_gaps"] for f in files.values()]}, index=names)
    sns.heatmap(flags, annot=True, fmt="d", cmap="Greens_r", cbar=False, ax=ax[1], vmin=0, vmax=max(1, int(flags.values.max())))
    ax[1].set_title(T("Controles de calidad por archivo", "Quality checks per file"))
    return _save(fig, out, "real_05_data_quality")


def fig_cost_in_r(eur: pd.DataFrame, out: Path, atr_period: int = 56, sl_mult: float = 1.0, cost_pips: float = 1.5) -> str:
    tr = pd.concat([eur.High - eur.Low, (eur.High - eur.Close.shift()).abs(), (eur.Low - eur.Close.shift()).abs()], axis=1).max(axis=1)
    atr_pips = tr.rolling(atr_period).mean() * 1e4
    cost_r = cost_pips / (sl_mult * atr_pips)
    df = pd.DataFrame({"hour": eur.index.hour, "cost_r": cost_r}).dropna()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    sns.boxplot(data=df, x="hour", y="cost_r", color=PALETTE["secondary"], fliersize=0, ax=ax, linewidth=0.8)
    ax.set_ylim(0, df["cost_r"].quantile(0.97))
    ax.axhline(0.12, color=PALETTE["negative"], ls="--", lw=0.9, label=T("mediana global ≈ 0.12 R", "global median ≈ 0.12 R"))
    ax.set_xlabel(T("Hora UTC", "UTC hour"))
    ax.set_ylabel(T("Coste ida y vuelta en R (1.5 pips / stop)", "Round-trip cost in R (1.5 pips / stop)"))
    ax.set_title(T("El coste fijo pesa más cuando el stop es estrecho (horas de baja volatilidad)", "A fixed cost weighs more when the stop is narrow (low-volatility hours)"))
    ax.legend(frameon=False)
    return _save(fig, out, "real_06_cost_in_R_by_hour")


def fig_positive_rate_grid(registry: pd.DataFrame, out: Path) -> str:
    reg = registry.copy()
    reg["rr"] = reg["tp"].astype(str) + ":" + reg["sl"].astype(str)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for a, cross in zip(ax, (False, True)):
        sub = reg[reg["cross"] == cross].pivot_table(index="rr", columns="horizon", values="positive_rate_dev")
        sns.heatmap(sub, annot=True, fmt=".3f", cmap="Blues", ax=a, cbar=cross, vmin=0.25, vmax=0.5)
        a.set_title("+ DXY/GBP/JPY" if cross else T("solo EUR/USD", "EUR/USD only"))
        a.set_xlabel(T("Horizonte (velas M15)", "Horizon (M15 bars)"))
        a.set_ylabel(T("TP:SL (× ATR)", "TP:SL (× ATR)") if not cross else "")
    fig.suptitle(T("Tasa positiva NETA de costes por experimento (desarrollo)", "Net-of-cost positive rate per experiment (development)"), fontweight="bold")
    return _save(fig, out, "real_07_positive_rate_grid")


def fig_validation_evidence(registry: pd.DataFrame, out: Path) -> str:
    reg = registry.sort_values("val_rank_lcb_r").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = [PALETTE["positive"] if r["selected_for_holdout"] else (PALETTE["accent"] if r["val_folds_accepted"] > 0 else PALETTE["neutral"])
              for _, r in reg.iterrows()]
    ax.barh(reg["exp_id"], reg["val_rank_lcb_r"], color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(T("Mejor límite inferior de expectativa neta en VALIDATION (R, media de folds)", "Best lower bound of net expectancy on VALIDATION (R, fold mean)"))
    ax.set_title(T("Evidencia de validation por experimento: ninguno supera 0 de forma sostenida\n(verde = elegido; morado = ≥1 fold con umbral aceptado)", "Validation evidence per experiment: none sustainably exceeds 0\n(green = chosen; purple = ≥1 fold with an accepted threshold)"))
    ax.tick_params(axis="y", labelsize=7)
    return _save(fig, out, "real_08_validation_evidence")


def run_eda_real(out_dir: str | Path, experiments_dir: str | Path | None = None, lang: str = "es") -> list[str]:
    global LANG
    LANG = lang
    _style()
    out = Path(out_dir)
    manifest = json.loads((RAW_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    eur = _load("eurusd_m15_mt5.csv")
    others = {"dxy": _load("dxy_m15_mt5.csv"), "gbpusd": _load("gbpusd_m15_mt5.csv"), "usdjpy": _load("usdjpy_m15_mt5.csv")}
    paths = [fig_price_vol(eur, out), fig_returns(eur, out), fig_range_heatmap(eur, out), fig_cross_corr(eur, others, out),
             fig_data_quality(manifest, eur, out), fig_cost_in_r(eur, out)]
    if experiments_dir is not None and (Path(experiments_dir) / "registry.csv").exists():
        reg = pd.read_csv(Path(experiments_dir) / "registry.csv")
        paths += [fig_positive_rate_grid(reg, out), fig_validation_evidence(reg, out)]
    return paths
