# Este archivo: colores y estilos que comparten todas las paginas del dashboard.
"""Sistema visual compartido ("warm charcoal") para el dashboard de trading.

Convenciones de color (semanticas, nunca decorativas):
  * esmeralda  -> ganancias, LONG, estado saludable
  * coral      -> perdidas, SHORT, alertas / fuera de linea
  * ambar      -> advertencias, modo PAPER, elementos de atencion
  * turquesa / violeta apagados -> unicamente acento secundario
Todo el CSS usa clases propias (prefijo ``mt-``) para no depender de selectores
internos de Streamlit; el tema de widgets nativos vive en ``.streamlit/config.toml``.
"""

from __future__ import annotations

from html import escape
from typing import Any

import streamlit as st

PALETTE = {
    "bg": "#151412",
    "surface": "#1e1c1a",
    "surface_2": "#262421",
    "border": "#34312c",
    "text": "#ece7dc",
    "muted": "#a39e92",
    "dim": "#6f6a60",
    "emerald": "#3fbf8f",
    "coral": "#e8685a",
    "amber": "#d9a441",
    "teal": "#5aa9a3",
    "violet": "#9087c7",
    "ivory": "#e6e0d2",
    "grid": "rgba(236,231,220,0.07)",
}
TONE_VAR = {
    "neutral": "var(--mt-text)",
    "gain": "var(--mt-emerald)",
    "loss": "var(--mt-coral)",
    "warn": "var(--mt-amber)",
    "muted": "var(--mt-muted)",
    "accent": "var(--mt-teal)",
}

_CSS = """
:root {
  --mt-bg: %(bg)s; --mt-surface: %(surface)s; --mt-surface-2: %(surface_2)s; --mt-border: %(border)s;
  --mt-text: %(text)s; --mt-muted: %(muted)s; --mt-dim: %(dim)s;
  --mt-emerald: %(emerald)s; --mt-coral: %(coral)s; --mt-amber: %(amber)s;
  --mt-teal: %(teal)s; --mt-violet: %(violet)s;
  --mt-mono: "Cascadia Mono", "JetBrains Mono", "SFMono-Regular", Consolas, "Liberation Mono", monospace;
  --mt-radius: 10px;
}
.mt-header { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px 24px;
  padding:16px 20px; background:var(--mt-surface); border:1px solid var(--mt-border); border-radius:var(--mt-radius);
  box-shadow:0 1px 2px rgba(0,0,0,.35); margin-bottom:14px; }
.mt-brand { display:flex; flex-direction:column; gap:2px; }
.mt-brand-name { font-size:1.15rem; font-weight:650; letter-spacing:.02em; color:var(--mt-text); }
.mt-brand-sub { font-size:.78rem; color:var(--mt-muted); letter-spacing:.04em; text-transform:uppercase; }
.mt-chips { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
.mt-chip { display:inline-flex; align-items:center; gap:6px; padding:4px 10px; border-radius:999px;
  font-size:.74rem; font-weight:600; letter-spacing:.06em; text-transform:uppercase;
  border:1px solid var(--mt-border); color:var(--mt-muted); background:var(--mt-surface-2); white-space:nowrap; }
.mt-chip.mono { font-family:var(--mt-mono); }
.mt-chip.gain { color:var(--mt-emerald); border-color:rgba(63,191,143,.45); background:rgba(63,191,143,.08); }
.mt-chip.loss { color:var(--mt-coral); border-color:rgba(232,104,90,.45); background:rgba(232,104,90,.08); }
.mt-chip.warn { color:var(--mt-amber); border-color:rgba(217,164,65,.5); background:rgba(217,164,65,.09); }
.mt-chip.accent { color:var(--mt-teal); border-color:rgba(90,169,163,.4); }
.mt-dot { width:7px; height:7px; border-radius:50%%; background:currentColor; display:inline-block; }
.mt-stamp { font-size:.76rem; color:var(--mt-muted); font-family:var(--mt-mono); text-align:right; }

.mt-banner { border:1px solid var(--mt-border); border-left-width:3px; border-radius:var(--mt-radius);
  padding:10px 14px; margin:0 0 10px 0; background:var(--mt-surface); font-size:.88rem; color:var(--mt-text); }
.mt-banner strong { letter-spacing:.03em; }
.mt-banner.warn { border-left-color:var(--mt-amber); background:rgba(217,164,65,.07); }
.mt-banner.loss { border-left-color:var(--mt-coral); background:rgba(232,104,90,.07); }
.mt-banner.info { border-left-color:var(--mt-teal); }

.mt-section { margin:22px 0 10px 0; display:flex; align-items:baseline; justify-content:space-between; gap:12px; }
.mt-section h3 { margin:0; padding:0; font-size:.82rem; font-weight:650; letter-spacing:.1em;
  text-transform:uppercase; color:var(--mt-muted); }
.mt-section span { font-size:.76rem; color:var(--mt-dim); }

.mt-grid { display:grid; gap:10px; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); }
.mt-grid.wide { grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); }
.mt-card { background:var(--mt-surface); border:1px solid var(--mt-border); border-radius:var(--mt-radius);
  padding:12px 14px; box-shadow:0 1px 2px rgba(0,0,0,.3); min-width:0; }
.mt-card .mt-label { font-size:.7rem; letter-spacing:.09em; text-transform:uppercase; color:var(--mt-muted); }
.mt-card .mt-value { font-family:var(--mt-mono); font-variant-numeric:tabular-nums; font-size:1.4rem;
  font-weight:600; margin-top:4px; color:var(--mt-text); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.mt-card .mt-sub { font-size:.74rem; color:var(--mt-dim); margin-top:2px; overflow:hidden; text-overflow:ellipsis; }
.mt-card.tile .mt-value { font-size:1.02rem; font-family:inherit; }

.mt-empty { border:1px dashed var(--mt-border); border-radius:var(--mt-radius); padding:22px 18px;
  text-align:center; color:var(--mt-muted); background:rgba(255,255,255,.015); }
.mt-empty .mt-empty-title { color:var(--mt-text); font-weight:600; margin-bottom:4px; }
.mt-empty code { color:var(--mt-amber); }
.mt-footer { margin-top:20px; font-size:.74rem; color:var(--mt-dim); }

@media (max-width: 640px) {
  .mt-header { padding:12px 14px; }
  .mt-stamp { text-align:left; }
  .mt-card .mt-value { font-size:1.15rem; }
  .mt-grid { grid-template-columns:repeat(2, minmax(0, 1fr)); }
  .mt-grid.wide { grid-template-columns:minmax(0, 1fr); }
}
""" % PALETTE


def inject_css() -> None:
    st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)


def _e(value: Any) -> str:
    return escape("" if value is None else str(value))


def chip(text: str, tone: str = "", *, dot: bool = False, mono: bool = False) -> str:
    classes = " ".join(c for c in ("mt-chip", tone, "mono" if mono else "") if c)
    marker = '<span class="mt-dot"></span>' if dot else ""
    return f'<span class="{classes}">{marker}{_e(text)}</span>'


def header(product: str, subtitle: str, chips: list[str], stamp: str) -> str:
    return (
        '<div class="mt-header">'
        f'<div class="mt-brand"><span class="mt-brand-name">{_e(product)}</span>'
        f'<span class="mt-brand-sub">{_e(subtitle)}</span></div>'
        f'<div class="mt-chips">{"".join(chips)}</div>'
        f'<div class="mt-stamp">{_e(stamp)}</div></div>'
    )


def banner(title: str, body: str, tone: str = "info") -> str:
    return f'<div class="mt-banner {tone}"><strong>{_e(title)}</strong> &nbsp;{_e(body)}</div>'


def section(title: str, note: str = "") -> str:
    right = f"<span>{_e(note)}</span>" if note else ""
    return f'<div class="mt-section"><h3>{_e(title)}</h3>{right}</div>'


def card(label: str, value: str, sub: str = "", tone: str = "neutral", *, tile: bool = False) -> str:
    color = TONE_VAR.get(tone, TONE_VAR["neutral"])
    sub_html = f'<div class="mt-sub">{_e(sub)}</div>' if sub else ""
    classes = "mt-card tile" if tile else "mt-card"
    return (
        f'<div class="{classes}"><div class="mt-label">{_e(label)}</div>'
        f'<div class="mt-value" style="color:{color}" title="{_e(value)}">{_e(value)}</div>{sub_html}</div>'
    )


def grid(cards: list[str], *, wide: bool = False) -> str:
    return f'<div class="mt-grid{" wide" if wide else ""}">{"".join(cards)}</div>'


def empty_state(title: str, body: str, command: str | None = None) -> str:
    code = f"<div><code>{_e(command)}</code></div>" if command else ""
    return (
        f'<div class="mt-empty"><div class="mt-empty-title">{_e(title)}</div>'
        f'<div>{_e(body)}</div>{code}</div>'
    )


def render(html: str) -> None:
    st.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Plotly
# ---------------------------------------------------------------------------
COLORWAY = [PALETTE["teal"], PALETTE["violet"], PALETTE["ivory"], PALETTE["dim"], "#b9a98a"]


def style_figure(fig: Any, height: int = 360, *, legend: bool = True, **layout: Any) -> Any:
    """Aplica el tema oscuro calido: fondos transparentes, grid discreto y tooltips legibles."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, system-ui, -apple-system, sans-serif", "size": 12, "color": PALETTE["muted"]},
        colorway=COLORWAY,
        margin={"l": 8, "r": 8, "t": 28, "b": 8},
        hovermode=layout.pop("hovermode", "x unified"),
        hoverlabel={"bgcolor": PALETTE["surface_2"], "bordercolor": PALETTE["border"],
                    "font": {"color": PALETTE["text"], "size": 12}},
        showlegend=legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "left", "x": 0,
                "title": {"text": ""}, "bgcolor": "rgba(0,0,0,0)", "font": {"size": 11}},
        **layout,
    )
    fig.update_xaxes(gridcolor=PALETTE["grid"], zeroline=False, linecolor=PALETTE["border"],
                     tickfont={"color": PALETTE["dim"]}, title_font={"color": PALETTE["dim"]})
    fig.update_yaxes(gridcolor=PALETTE["grid"], zeroline=False, linecolor="rgba(0,0,0,0)", automargin=True,
                     tickfont={"color": PALETTE["dim"]}, title_font={"color": PALETTE["dim"]})
    return fig


DIVERGING = [[0.0, PALETTE["coral"]], [0.5, "#4a463f"], [1.0, PALETTE["emerald"]]]
PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
