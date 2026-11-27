# Este archivo: dibuja las figuras del paper: el diagrama del sistema y la topologia de red.
"""Figuras esquemáticas del paper: diagrama de bloques del sistema y topología de red."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#1f5fa8", "#e07b39", "#2e8b57", "#7f8c8d"


def _box(ax, x, y, w, h, text, color, fs=7.2, fc=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc or "white", ec=color, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def _arrow(ax, x0, y0, x1, y1, color="black", style="-|>", ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=color, lw=1.0, linestyle=ls, shrinkA=2, shrinkB=2))


def system_diagram(path: Path, lang: str = "en", tags: bool = True) -> str:
    # tags=False quita las etiquetas (R1)..(R4) del avance; el informe final usa otra numeracion de requisitos
    T = {
        "en": ["Zone 1 · Ingestion (R1)", "Zone 2 · Parallel / distributed processing (R2)",
               "Zone 3 · Storage & visualization (R3) · DMZ (R4)", "MT5 broker\n(NAT, R4)", "Export + manifest\nSHA-256 · UTC QC",
               "Causal features\n+ DXY/GBP/JPY", "Net-cost triple\nbarrier", "24 pre-registered\nexperiments (MP)",
               "Walk-forward\n+ embargo (VAL)", "Decision gate\n(3 states)", "Sealed holdout\n(evaluated once)",
               "Real panel\n≥100k rows", "Apache Spark\nETL local[n]", "Serial vs MP\nvs Spark",
               "S_n · E_n ·\nthroughput", "Star schema\n(BI CSV)", "Registry +\nfrozen decision", "Streamlit", "Power BI /\nTableau"],
        "es": ["Zona 1 · Ingesta (R1)", "Zona 2 · Procesamiento paralelo / distribuido (R2)",
               "Zona 3 · Almacenamiento y visualización (R3) · DMZ (R4)", "Broker MT5\n(NAT, R4)", "Export + manifiesto\nSHA-256 · QC UTC",
               "Features causales\n+ DXY/GBP/JPY", "Triple barrera\nneta de costes", "24 experimentos\npre-registrados (MP)",
               "Walk-forward\n+ embargo (VAL)", "Compuerta de\ndecisión (3 estados)", "Holdout sellado\n(evaluado una vez)",
               "Panel real\n≥100k filas", "Apache Spark\nETL local[n]", "Serial vs MP\nvs Spark",
               "S_n · E_n ·\nthroughput", "Star schema\n(CSV BI)", "Registro +\ndecisión congelada", "Streamlit", "Power BI /\nTableau"],
    }[lang]
    if not tags:
        T = [re.sub(r" \(R\d\)", "", t).replace(", R4)", ")") for t in T]
    fig, ax = plt.subplots(figsize=(7.4, 3.7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for (y, h, label, c) in ((0.80, 0.19, T[0], BLUE), (0.30, 0.48, T[1], ORANGE), (0.01, 0.27, T[2], GREEN)):
        ax.add_patch(FancyBboxPatch((0.005, y), 0.99, h, boxstyle="round,pad=0.004", fc=c, alpha=0.07, ec=c, lw=0.8))
        ax.text(0.99, y + h - 0.02, label, fontsize=7, color=c, weight="bold", va="top", ha="right")
    w, h, fs = 0.148, 0.095, 6.3
    step = 0.1645
    xs = [0.012 + i * step for i in range(6)]
    # Zona 1
    _box(ax, xs[0], 0.83, w, h, T[3], BLUE, fs)
    _box(ax, xs[1], 0.83, w, h, T[4], BLUE, fs)
    _arrow(ax, xs[0] + w, 0.877, xs[1], 0.877)
    _arrow(ax, xs[1] + w / 2, 0.83, xs[0] + w / 2, 0.675)
    # Zona 2 – pipeline principal
    for x, t in zip(xs, T[5:11]):
        _box(ax, x, 0.58, w, h, t, ORANGE, fs)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        _arrow(ax, x0 + w, 0.627, x1, 0.627)
    # Zona 2 – fila secundaria
    sec = {xs[0]: T[11], xs[1]: T[12], xs[3]: T[13], xs[4]: T[14]}
    for x, t in sec.items():
        _box(ax, x, 0.36, w, h, t, ORANGE, fs)
    _arrow(ax, xs[0] + w / 2, 0.58, xs[0] + w / 2, 0.455)
    _arrow(ax, xs[0] + w, 0.407, xs[1], 0.407)
    _arrow(ax, xs[5] + 0.02, 0.58, xs[3] + w * 0.75, 0.455)
    _arrow(ax, xs[3] + w, 0.407, xs[4], 0.407)
    # Zona 3
    zx = {"star": 0.26, "st": 0.47, "pbi": 0.65, "art": xs[5]}
    _box(ax, zx["star"], 0.07, w, h, T[15], GREEN, fs)
    _box(ax, zx["st"], 0.07, w, h, T[17], GREEN, fs)
    _box(ax, zx["pbi"], 0.07, w, h, T[18], GREEN, fs)
    _box(ax, zx["art"], 0.07, w, h, T[16], GREEN, fs)
    _arrow(ax, xs[1] + w / 2, 0.36, zx["star"] + w * 0.35, 0.165)
    _arrow(ax, xs[4] + w / 2, 0.36, zx["star"] + w * 0.8, 0.165)
    _arrow(ax, xs[5] + w / 2, 0.58, zx["art"] + w / 2, 0.165)
    _arrow(ax, zx["star"] + w, 0.117, zx["st"], 0.117)
    _arrow(ax, zx["star"] + w / 2, 0.07, zx["pbi"] + w / 2, 0.07, ls=":")
    out = path / f"sys_architecture{'' if tags else '_final'}_{lang}.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def speedup_figure(path: Path, lang: str, raw, scaling, physical_cpus: int | None = None) -> str:
    """Curvas de speedup y eficiencia medidas sobre el panel real (mediana de las repeticiones; barras = mín–máx).

    ``raw`` = ``benchmark_raw.csv`` (una fila por repetición) y ``scaling`` = ``scaling.csv`` (mediana, S_n, E_n).
    """
    import numpy as np

    style = {"real_feature_engineering": ("Feature engineering (MP)", BLUE, "o"),
             "real_triple_barrier_decomp": ("Triple barrier (MP)", GREY, "s"),
             "real_walkforward_m15": ("Walk-forward (MP)", ORANGE, "^"),
             "spark_etl_features_labels": ("Spark ETL", GREEN, "D")}
    en = lang == "en"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    max_n = int(scaling["workers"].max())
    a1.plot([1, max_n], [1, max_n], ls=":", color="black", lw=1, label="Ideal" if en else "Ideal")
    for w, (label, color, marker) in style.items():
        g = scaling[scaling["workload"] == w].sort_values("workers")
        if g.empty:
            continue
        n = g["workers"].to_numpy(float)
        t1 = float(g["wall_time_s"].iloc[0])
        lo, hi = [], []
        for k in g["workers"]:
            reps = raw[(raw["workload"] == w) & (raw["workers"] == k)]["wall_time_s"].to_numpy(float)
            sp = t1 / reps
            lo.append(sp.min())
            hi.append(sp.max())
        s = g["speedup"].to_numpy(float)
        yerr = np.vstack([np.maximum(s - np.array(lo), 0), np.maximum(np.array(hi) - s, 0)])
        a1.errorbar(n, s, yerr=yerr, color=color, marker=marker, ms=4, lw=1.3, capsize=2, label=label)
        a2.plot(n, g["efficiency"].to_numpy(float), color=color, marker=marker, ms=4, lw=1.3, label=label)
    a2.axhline(1.0, ls=":", color="black", lw=1)
    for ax, ylab in ((a1, "Speedup  $S_n=T_1/T_n$"), (a2, "Efficiency  $E_n=S_n/n$" if en else "Eficiencia  $E_n=S_n/n$")):
        ax.set_xlabel("Workers / cores $n$" if en else "Procesos / núcleos $n$", fontsize=8)
        ax.set_ylabel(ylab, fontsize=8)
        ax.set_xticks(sorted({int(v) for v in scaling["workers"]}))
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
        if physical_cpus and physical_cpus < max_n:
            ax.axvline(physical_cpus, ls="--", color="#c0392b", lw=0.8)
    a1.text(physical_cpus or max_n, 0.02, ("  physical cores" if en else "  núcleos físicos"), color="#c0392b", fontsize=6.3,
            transform=a1.get_xaxis_transform(), va="bottom", ha="left")
    a1.legend(fontsize=6.3, loc="upper left", frameon=False)
    a1.set_title("(a) " + ("Speedup (median, min–max bars)" if en else "Speedup (mediana, barras mín–máx)"), fontsize=8)
    a2.set_title("(b) " + ("Parallel efficiency" if en else "Eficiencia paralela"), fontsize=8)
    a2.set_ylim(0, 1.08)
    fig.tight_layout()
    out = path / f"perf_speedup_efficiency_{lang}.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def topology_diagram(path: Path, lang: str = "en") -> str:
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    routers = {"R1": (0.30, 0.62), "R2": (0.62, 0.80), "R3": (0.62, 0.40), "R4": (0.08, 0.62)}
    for name, (x, y) in routers.items():
        ax.add_patch(plt.Circle((x, y), 0.045, color=BLUE if name != "R4" else ORANGE, zorder=3))
        ax.text(x, y, name, color="white", ha="center", va="center", fontsize=9, weight="bold", zorder=4)
    from ml_trading_pipeline import network

    plan = network.plan()
    n = {k: str(v.network) for k, v in plan.items()}
    links = [("R1", "R2", f"GigE {n['WAN-R1-R2']} · c=10", "-"), ("R2", "R3", f"GigE {n['WAN-R2-R3']} · c=10", "-"),
             ("R1", "R3", f"Serial {n['WAN-R1-R3']} · backup", "--"), ("R4", "R1", f"Serial {n['WAN-R1-R4']}", "-")]
    offsets = {("R1", "R2"): (-0.02, 0.06), ("R2", "R3"): (0.10, 0.0), ("R1", "R3"): (0.0, -0.07),
               ("R4", "R1"): (0.0, 0.05)}
    for a, b, lab, ls in links:
        (x0, y0), (x1, y1) = routers[a], routers[b]
        ax.plot([x0, x1], [y0, y1], ls=ls, color="black", lw=2 if ls == "-" else 1.2, zorder=1)
        dx, dy = offsets[(a, b)]
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, lab, fontsize=6.3, ha="center", zorder=5,
                bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.5))
    lans = [
        ("R1", (0.44, 0.18), f"SW1 · VLAN 10\n{n['LAN-INGESTA']}\nMT5 polling ×2, buffer, NTP" if lang == "en"
         else f"SW1 · VLAN 10\n{n['LAN-INGESTA']}\nPolling MT5 ×2, buffer, NTP"),
        ("R2", (0.88, 0.86), f"SW2 · VLAN 20 + 99\n{n['LAN-PROCESAMIENTO']} · {n['LAN-GESTION']}\nSpark ×5, MP ×2, NOC"),
        ("R3", (0.88, 0.30), f"SW3 · VLAN 30/31/40\n{n['LAN-ALMACENAMIENTO']} DB · {n['LAN-VISUALIZACION']} Web/BI\n"
         f"{n['LAN-ANALISTAS']} " + ("analysts (DHCP, ACL)" if lang == "en" else "analistas (DHCP, ACL)")),
        ("R4", (0.08, 0.20), f"Broker MT5 {network.EDGE_NETWORK}\nNAT overload · ACL_BORDE_IN"),
        ("R4", (0.08, 0.92), f"DMZ {n['LAN-DMZ']}\nproxy HTTPS · SFTP · ACL_DMZ_IN"),
    ]
    for r, (x, y), text in lans:
        rx, ry = routers[r]
        ax.plot([rx, x], [ry, y], color=GREY, lw=1, zorder=0)
        ax.text(x, y, text, ha="center", va="center", fontsize=6.4,
                bbox=dict(boxstyle="round,pad=0.3", fc="#eef3fb", ec=BLUE if r != "R4" else ORANGE))
    ax.text(0.58, 1.0, "OSPFv2 area 0 · MD5 · reference-bandwidth 10 Gb/s · VLSM 172.16.0.0/23" if lang == "en"
            else "OSPFv2 área 0 · MD5 · reference-bandwidth 10 Gb/s · VLSM 172.16.0.0/23",
            ha="center", va="top", fontsize=7.5, weight="bold")
    out = path / f"net_topology_{lang}.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(out)
