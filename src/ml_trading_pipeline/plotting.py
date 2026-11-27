# Este archivo: graficas opcionales.
"""Visualizaciones opcionales; se mantienen fuera del core de cálculo."""

from __future__ import annotations

import pandas as pd


def plot_equity_curve(equity: pd.Series, show: bool = True):
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(14, 6))
    axis.plot(equity.index, equity.values)
    axis.set(title="Equity Curve — EUR/USD", xlabel="Fecha", ylabel="Equity")
    axis.grid(alpha=0.30)
    figure.tight_layout()
    if show:
        plt.show()
    return figure, axis
