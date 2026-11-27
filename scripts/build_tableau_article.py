# Este archivo: arma un dashboard de Tableau con siete gráficas del artículo final (final_es), con la misma forma.
"""Dashboard de Tableau «Artículo final»: réplica nativa de siete figuras del informe, sobre los mismos datos.

  1 speedup y eficiencia (barras mín–máx, línea ideal, núcleos físicos) · 2 precio y volatilidad realizada ·
  3 histograma de retornos M15 con normal ajustada + QQ-plot · 4 correlación móvil de 60 días ·
  5 diagrama de caja del coste en R por hora · 6 tasa positiva neta (dos universos) · 7 rango medio por hora UTC y día.

Barras de error, líneas punteadas, cajas y barras del histograma se calculan aquí como geometría (segmentos y
polígonos) y Tableau solo las dibuja. Los cálculos siguen ``paper_figures.py`` y ``eda_real.py``.

Los CSV salen de ``data/raw`` (con ``load_utc``) y de ``reports/`` (los mismos archivos que lee el generador del informe),
se escriben en ``data/processed/bi/article`` y el libro queda en ``docs/dashboards/tableau``:

    python -P scripts/build_tableau_article.py
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ml_trading_pipeline.data_sources import RAW_DIR, load_utc  # noqa: E402

import build_ieee_paper_v2 as v2  # noqa: E402

DATA_DIR = ROOT / "data" / "processed" / "bi" / "article"
OUT_DIR = ROOT / "docs" / "dashboards" / "tableau"
WB_NAME = "Articulo_Final_Dashboard"
DASH = "Articulo final"

BLUE, ORANGE, GREY, GREEN, RED, PURPLE = "#1f5aa6", "#e07b39", "#7f8c8d", "#2e8b57", "#c0392b", "#6a51a3"
BOX_FILL = "#cb7c4a"
YLORBR = ["#ffffe5", "#fff7bc", "#fee391", "#fec44f", "#fe9929", "#ec7014", "#cc4c02", "#993404", "#662506"]
BLUES = ["#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"]
DOW = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
PHYSICAL_CPUS_LABEL = "Núcleos físicos"
WORKLOADS = {"real_feature_engineering": "Feature engineering (MP)", "real_triple_barrier_decomp": "Triple barrier (MP)",
             "real_walkforward_m15": "Walk-forward (MP)", "spark_etl_features_labels": "Spark ETL"}
SPEED_PAL = {"Ideal": "#000000", "Feature engineering (MP)": BLUE, "Triple barrier (MP)": GREY, "Walk-forward (MP)": ORANGE,
             "Spark ETL": GREEN, PHYSICAL_CPUS_LABEL: RED}
CORR_PAL = {"DXY": BLUE, "GBPUSD": ORANGE, "USDJPY": PURPLE}
# fuente de datos → (campo, colores)
PALETTES = {"speedup": ("serie", SPEED_PAL), "efficiency": ("serie", SPEED_PAL), "corr": ("activo", CORR_PAL),
            "cost": ("serie", {"Caja": "#3d3d3d", "Mediana global": RED})}
FIELD_CAPTIONS = {"tp_sl": "TP:SL", "horizonte": "Horizonte (velas M15)", "universo": "Universo", "hora_utc": "Hora UTC",
                  "dia": "Día", "rango_pips": "Rango (pips)", "tasa_positiva": "Tasa positiva neta", "activo": "Activo"}


# ---------------------------------------------------------------------------
# Geometría
# ---------------------------------------------------------------------------

def segment(seg: str, x0: float, y0: float, x1: float, y1: float, **extra) -> list[dict]:
    """Un tramo suelto: dos puntos que comparten ``tramo`` (Detalle) y se ordenan con ``punto`` (Ruta)."""
    return [{"tramo": seg, "punto": 1, "x": x0, "y_tramo": y0, **extra}, {"tramo": seg, "punto": 2, "x": x1, "y_tramo": y1, **extra}]


def dashed(prefix: str, x0: float, y0: float, x1: float, y1: float, n: int, duty: float, **extra) -> list[dict]:
    """Línea discontinua entre (x0, y0) y (x1, y1) hecha de ``n`` tramos."""
    rows = []
    for i in range(n):
        a, b = i / n, (i + duty) / n
        rows += segment(f"{prefix}{i:03d}", x0 + (x1 - x0) * a, y0 + (y1 - y0) * a, x0 + (x1 - x0) * b, y0 + (y1 - y0) * b, **extra)
    return rows


# ---------------------------------------------------------------------------
# Datos: un CSV por gráfica
# ---------------------------------------------------------------------------

def scaling_frames(D: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    sc = D["sc"]
    raw = pd.read_csv(D["bench_dir"] / "benchmark_raw.csv")
    physical = int(D["B"].get("environment", {}).get("physical_cpus", 0) or 8)
    max_n = int(sc["workers"].max())
    speed, eff = [], []
    for w, label in WORKLOADS.items():
        g = sc[sc["workload"] == w].sort_values("workers")
        t1 = float(g["wall_time_s"].iloc[0])
        for k, (_, row) in enumerate(g.iterrows(), start=1):
            for rows_, col in ((speed, "speedup"), (eff, "efficiency")):
                rows_.append({"serie": label, "tramo": f"{w}_linea", "punto": k, "x": float(row["workers"]), "y_tramo": float(row[col])})
            n, s = float(row["workers"]), float(row["speedup"])
            reps = t1 / raw[(raw["workload"] == w) & (raw["workers"] == row["workers"])]["wall_time_s"].to_numpy(float)
            lo, hi = min(float(reps.min()), s), max(float(reps.max()), s)
            speed.append({"serie": label, "x": n, "y_serie": s})
            speed += segment(f"{w}{int(n)}e", n, lo, n, hi, serie=label)  # barra mín–máx y sus dos topes
            speed += segment(f"{w}{int(n)}a", n - 0.12, lo, n + 0.12, lo, serie=label)
            speed += segment(f"{w}{int(n)}b", n - 0.12, hi, n + 0.12, hi, serie=label)
            eff.append({"serie": label, "x": n, "y_serie": float(row["efficiency"])})
    speed += dashed("ideal", 1, 1, max_n, max_n, 60, 0.35, serie="Ideal")
    speed += dashed("fis", physical, 0.2, physical, max_n + 0.5, 28, 0.62, serie=PHYSICAL_CPUS_LABEL)
    eff += dashed("ideal", 1, 1, max_n, 1, 60, 0.35, serie="Ideal")
    eff += dashed("fis", physical, 0.0, physical, 1.08, 28, 0.62, serie=PHYSICAL_CPUS_LABEL)
    return pd.DataFrame(speed), pd.DataFrame(eff)


def export_data() -> tuple[dict[str, pd.DataFrame], dict]:
    D = v2.load()
    eur = load_utc(RAW_DIR / "eurusd_m15_mt5.csv")
    others = {a: load_utc(RAW_DIR / f"{a.lower()}_m15_mt5.csv") for a in CORR_PAL}
    out: dict[str, pd.DataFrame] = {}
    meta: dict = {}

    # 1. speedup y eficiencia
    out["speedup"], out["efficiency"] = scaling_frames(D)

    # 2. precio y volatilidad realizada anualizada (ventana 5 días sobre M15), muestreada cada 4 horas
    r = np.log(eur["Close"]).diff()
    rv = r.rolling(96 * 5).std() * np.sqrt(96 * 252) * 100
    pv = pd.DataFrame({"close": eur["Close"].resample("4h").last(), "rv_pct": rv.resample("4h").last()}).dropna(subset=["close"])
    out["price_vol"] = pv.rename_axis("fecha_hora").reset_index().assign(fecha_hora=lambda d: d["fecha_hora"].dt.strftime("%Y-%m-%d %H:%M:%S"))

    # 3a. histograma (120 clases sobre todo el rango, recortado a los cuantiles 0,1 %–99,9 %) y normal ajustada
    rb = r.dropna() * 1e4
    rb = rb[rb != 0]
    meta["kurtosis"] = float(stats.kurtosis(rb))
    lo, hi = float(rb.quantile(0.001)), float(rb.quantile(0.999))
    meta["hist_xlim"] = (lo, hi)
    dens, edges = np.histogram(rb, bins=120, density=True)
    hist = []
    for i, (a, b, h) in enumerate(zip(edges[:-1], edges[1:], dens)):
        if b <= lo or a >= hi:
            continue
        a, b = max(a, lo), min(b, hi)
        pad = (b - a) * 0.04
        for p, (px, py) in enumerate([(a + pad, 0.0), (a + pad, h), (b - pad, h), (b - pad, 0.0)], start=1):
            hist.append({"tramo": f"b{i:03d}", "punto": p, "x": px, "y_barra": py})
    xs = np.linspace(lo, hi, 300)
    normal = pd.DataFrame({"tramo": "normal", "punto": np.arange(1, 301), "x": xs, "y_normal": stats.norm.pdf(xs, rb.mean(), rb.std())})
    out["hist"] = pd.concat([pd.DataFrame(hist), normal], ignore_index=True)

    # 3b. QQ-plot: colas completas y centro submuestreado (la forma no cambia, Tableau no dibuja 100 000 puntos)
    (osm, osr), (slope, intercept, _) = stats.probplot(rb.to_numpy(), dist="norm")
    n = len(osm)
    keep = np.unique(np.concatenate([np.arange(400), np.arange(400, n - 400, 60), np.arange(n - 400, n)]))
    out["qq"] = pd.DataFrame({"punto": keep, "x": osm[keep], "y_punto": osr[keep], "y_ajuste": slope * osm[keep] + intercept})

    # 4. correlación móvil de 60 días (retornos diarios)
    r_eur = np.log(eur["Close"]).diff().resample("1D").sum()
    parts = []
    for alias, df in others.items():
        c = r_eur.rolling(60).corr(np.log(df["Close"]).diff().resample("1D").sum())
        c = c.replace([np.inf, -np.inf], np.nan).dropna()
        parts.append(pd.DataFrame({"fecha": c.index.strftime("%Y-%m-%d"), "activo": alias, "correlacion": c.values}))
    out["corr"] = pd.concat(parts, ignore_index=True)

    # 5. diagrama de caja del coste ida y vuelta en R (1,5 pips / stop de 1 ATR) por hora UTC
    tr_ = pd.concat([eur.High - eur.Low, (eur.High - eur.Close.shift()).abs(), (eur.Low - eur.Close.shift()).abs()], axis=1).max(axis=1)
    cost = (1.5 / (tr_.rolling(56).mean() * 1e4)).dropna()
    meta["cost_ylim"] = float(cost.quantile(0.97))
    meta["cost_median"] = float(cost.median())
    boxes, lines = [], []
    for h, v in cost.groupby(cost.index.hour):
        q1, med, q3 = (float(v.quantile(q)) for q in (0.25, 0.5, 0.75))
        wlo = float(v[v >= q1 - 1.5 * (q3 - q1)].min())
        whi_real = float(v[v <= q3 + 1.5 * (q3 - q1)].max())
        whi = min(whi_real, meta["cost_ylim"])
        for p, (px, py) in enumerate([(h - 0.4, q1), (h - 0.4, q3), (h + 0.4, q3), (h + 0.4, q1)], start=1):
            boxes.append({"tramo": f"c{h:02d}", "punto": p, "x": float(px), "y_caja": py})
        # borde de la caja, bigotes, topes y mediana
        for k, (x0, y0, x1, y1) in enumerate([(h - 0.4, q1, h + 0.4, q1), (h - 0.4, q3, h + 0.4, q3), (h - 0.4, q1, h - 0.4, q3),
                                              (h + 0.4, q1, h + 0.4, q3), (h - 0.4, med, h + 0.4, med), (h, wlo, h, q1), (h, q3, h, whi),
                                              (h - 0.2, wlo, h + 0.2, wlo)] + ([(h - 0.2, whi, h + 0.2, whi)] if whi_real <= whi else [])):
            lines += segment(f"l{h:02d}_{k}", float(x0), y0, float(x1), y1, serie="Caja")
    # mediana global calculada (la figura del informe rotula 0,12 R, un valor escrito a mano que no es el de M15)
    lines += dashed("ref", -0.6, meta["cost_median"], 23.6, meta["cost_median"], 90, 0.6, serie="Mediana global")
    out["cost"] = pd.concat([pd.DataFrame(boxes), pd.DataFrame(lines)], ignore_index=True)

    # 6. tasa positiva neta de costes por TP:SL y horizonte (desarrollo), un panel por universo
    reg = D["reg"]
    out["posrate"] = pd.DataFrame({"tp_sl": reg["tp"].astype(str) + ":" + reg["sl"].astype(str), "horizonte": reg["horizon"],
                                   "universo": np.where(reg["cross"], "+ DXY/GBP/JPY", "solo EUR/USD"), "tasa_positiva": reg["positive_rate_dev"]})

    # 7. rango M15 medio (pips) por hora UTC y día (por número de día: hay sesión el domingo, no el sábado)
    rng = ((eur["High"] - eur["Low"]) * 1e4).groupby([eur.index.dayofweek, eur.index.hour]).mean()
    out["range"] = pd.DataFrame({"dia": [DOW[d] for d, _ in rng.index], "hora_utc": [h for _, h in rng.index], "rango_pips": rng.values})

    for k, df in out.items():
        if "punto" in df:
            df["punto"] = df["punto"].astype("Int64")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for old in DATA_DIR.glob("art_*.csv"):
        old.unlink()
    for k, df in out.items():
        df.to_csv(DATA_DIR / f"art_{k}.csv", index=False, encoding="utf-8")
    return out, meta


# ---------------------------------------------------------------------------
# XML de Tableau
# ---------------------------------------------------------------------------

CONTINUOUS_DIMS = {"x", "fecha", "fecha_hora"}
ORDINAL_DIMS = {"hora_utc", "horizonte", "punto"}
CAPTIONS = {"speedup": "1a Speedup", "efficiency": "1b Eficiencia", "price_vol": "2 Precio y volatilidad", "hist": "3a Histograma",
            "qq": "3b QQ-plot", "corr": "4 Correlación móvil", "cost": "5 Coste en R", "posrate": "6 Tasa positiva neta",
            "range": "7 Rango hora-día"}


def ttype(df: pd.DataFrame, c: str) -> str:
    if c == "fecha":
        return "date"
    if c == "fecha_hora":
        return "datetime"
    return {"i": "integer", "f": "real", "b": "boolean"}.get(df[c].dtype.kind, "string")


class Src:
    def __init__(self, key: str, df: pd.DataFrame, directory: str) -> None:
        self.key, self.dir, self.file, self.caption = key, directory, f"art_{key}.csv", CAPTIONS[key]
        self.cols = {c: ttype(df, c) for c in df.columns}

    def decl(self, c: str) -> str:
        t = self.cols[c]
        if c in ORDINAL_DIMS:
            role, kind = "dimension", "ordinal"
        elif c in CONTINUOUS_DIMS:
            role, kind = "dimension", "ordinal" if t.startswith("date") else "quantitative"
        elif t in ("string", "boolean"):
            role, kind = "dimension", "nominal"
        else:
            role, kind = "measure", "quantitative"
        caption = f"caption={quoteattr(FIELD_CAPTIONS[c])} " if c in FIELD_CAPTIONS else ""
        return f"<column {caption}datatype='{t}' name='[{c}]' role='{role}' type='{kind}' />"

    def inst(self, c: str, agg: str | None = None) -> tuple[str, str]:
        if agg:
            n, deriv, kind = f"[{agg.lower()}:{c}:qk]", agg, "quantitative"
        elif c in CONTINUOUS_DIMS:
            n, deriv, kind = f"[none:{c}:qk]", "None", "quantitative"
        elif c in ORDINAL_DIMS:
            n, deriv, kind = f"[none:{c}:ok]", "None", "ordinal"
        else:
            n, deriv, kind = f"[none:{c}:nk]", "None", "nominal"
        return n, f"<column-instance column='[{c}]' derivation='{deriv}' name='{n}' pivot='key' type='{kind}' />"

    def ref(self, c: str, agg: str | None = None) -> str:
        return f"[{self.key}].{self.inst(c, agg)[0]}"

    def xml(self) -> str:
        cols = "\n".join(f"            <column datatype='{t}' name={quoteattr(c)} ordinal='{i}' />" for i, (c, t) in enumerate(self.cols.items()))
        defs = "\n".join(f"      {self.decl(c)}" for c in self.cols)
        inst, style = "", ""
        if self.key in PALETTES:
            field, mapping = PALETTES[self.key]
            name, x = self.inst(field)
            maps = "".join(f"<map to='{v}'><bucket>&quot;{escape(k)}&quot;</bucket></map>" for k, v in mapping.items())
            inst = f"\n      {x}"
            style = f"\n      <style><style-rule element='mark'><encoding attr='color' field='{name}' type='palette'>{maps}</encoding></style-rule></style>"
        return f"""    <datasource caption={quoteattr(self.caption)} inline='true' name='{self.key}' version='18.1'>
      <connection class='federated'>
        <named-connections>
          <named-connection name='{self.key}leaf'>
            <connection class='textscan' directory={quoteattr(self.dir)} filename={quoteattr(self.file)} password='' server='' />
          </named-connection>
        </named-connections>
        <relation connection='{self.key}leaf' name={quoteattr(self.file)} table='[{self.file.replace('.', '#')}]' type='table'>
          <columns character-set='UTF-8' header='yes' locale='en_US' separator=','>
{cols}
          </columns>
        </relation>
      </connection>
      <aliases enabled='yes' />
{defs}{inst}
      <layout dim-ordering='alphabetic' dim-percentage='0.5' measure-ordering='alphabetic' measure-percentage='0.5' show-structure='true' />{style}
    </datasource>"""


def pane(s: Src, mark: str, *, color: str | tuple | None = None, detail: tuple = (), path: str | None = None, text: tuple | None = None,
         tooltip: tuple = (), mark_color: str | None = None, size: float | None = None, extra: dict | None = None) -> dict:
    return {"mark": mark, "color": color, "detail": detail, "path": path, "text": text, "tooltip": tooltip,
            "mark_color": mark_color, "size": size, "extra": extra or {}}


def sheet(s: Src, name: str, title: str, rows: list, cols: list, panes: list, *, dual: bool = False, axes: dict | None = None,
 ramp: tuple | None = None, sorts: dict | None = None, text_format: tuple | None = None) -> str:
    """Una hoja. ``rows``/``cols`` = [(campo, agregación)]; ``panes`` = uno solo, o uno por medida de filas.

    ``axes`` = {(campo, agg, 'rows'|'cols'): {'title':, 'min':, 'max':}}; ``dual`` superpone las dos medidas de filas.
    """
    used: dict[str, tuple[str, str]] = {}

    def reg(c: str, a: str | None = None) -> str:
        n, x = s.inst(c, a)
        used[n] = (c, x)
        return f"[{s.key}].{n}"

    row_refs = [reg(*i) for i in rows]
    col_refs = [reg(*i) for i in cols]

    def shelf(refs: list, op: str) -> str:
        return "" if not refs else (refs[0] if len(refs) == 1 else "(" + op.join(refs) + ")")

    def pane_xml(p: dict, attrs: str) -> str:
        enc = []
        if p["color"]:
            c = p["color"] if isinstance(p["color"], tuple) else (p["color"], None)
            enc.append(f"<color column='{reg(*c)}' />")
        if p["text"]:
            enc.append(f"<text column='{reg(*p['text'])}' />")
        enc += [f"<lod column='{reg(d)}' />" for d in p["detail"]]
        enc += [f"<tooltip column='{reg(c, a)}' />" for c, a in p["tooltip"]]
        if p["path"]:
            enc.append(f"<path column='{reg(p['path'])}' />")
        fmts = dict(p["extra"])
        if p["mark_color"]:
            fmts["mark-color"] = p["mark_color"]
        if p["size"] is not None:
            fmts["size"] = str(p["size"])
        style = ""
        if fmts:
            style = ("\n            <style><style-rule element='mark'>" +
                     "".join(f"<format attr='{k}' value='{v}' />" for k, v in fmts.items()) + "</style-rule></style>")
        return f"""          <pane {attrs}selection-relaxation-option='selection-relaxation-allow'>
            <view><breakdown value='auto' /></view>
            <mark class='{p["mark"]}' />
            <encodings>{''.join(enc)}</encodings>{style}
          </pane>"""

    # el primer panel es el genérico; con dos medidas siguen uno por eje (y-axis-name)
    body = [pane_xml(panes[0], "")]
    body += [pane_xml(p, f"id='{i}' y-axis-name='{row_refs[i - 1]}' ") for i, p in enumerate(panes[1:], start=1)]

    # estilo de la hoja: ejes, paletas y formato de texto
    axis_rules = []
    for (c, a, scope), opt in (axes or {}).items():
        f = reg(c, a)
        if "min" in opt:
            axis_rules.append(f"<encoding attr='space' class='0' field='{f}' field-type='quantitative' max='{opt['max']}' min='{opt['min']}' "
                              f"range-type='fixed' scope='{scope}' type='space' />")
        if "title" in opt:
            axis_rules.append(f"<format attr='title' class='0' field='{f}' scope='{scope}' value={quoteattr(opt['title'])} />")
    if dual:
        f = row_refs[1]
        axis_rules.append(f"<encoding attr='space' class='0' field='{f}' field-type='quantitative' fold='true' scope='rows' synchronized='true' type='space' />")
        axis_rules.append(f"<format attr='display' class='0' field='{f}' scope='rows' value='false' />")
    mark_rules = []
    if ramp:
        c, a, colors, vmin, vmax = ramp
        stops = "".join(f"<color>{x}</color>" for x in colors)
        mark_rules.append(f"<encoding attr='color' field='{reg(c, a)}' max='{vmax}' min='{vmin}' type='custom-interpolated'>"
                          f"<color-palette custom='true' name='' type='ordered-sequential'>{stops}</color-palette></encoding>")
    cell_rules = []
    if text_format:
        c, a, fmt_ = text_format
        cell_rules.append(f"<format attr='text-format' field='{reg(c, a)}' value='{fmt_}' />")
    rules = "<style-rule element='table'><format attr='show-null-value-warning' value='false' /></style-rule>"
    if axis_rules:
        rules += "<style-rule element='axis'>" + "".join(axis_rules) + "</style-rule>"
    if cell_rules:
        rules += "<style-rule element='cell'>" + "".join(cell_rules) + "</style-rule>"
    if mark_rules:
        rules += "<style-rule element='mark'>" + "".join(mark_rules) + "</style-rule>"

    sort_xml = ""
    for c, values in (sorts or {}).items():
        buckets = "".join(f"<bucket>&quot;{escape(v)}&quot;</bucket>" for v in values)
        sort_xml += f"          <sort class='manual' column='{reg(c)}' direction='ASC'><dictionary>{buckets}</dictionary></sort>\n"

    decl = "\n".join(f"            {s.decl(c)}" for c in sorted({v[0] for v in used.values()}))
    insts = "\n".join(f"            {v[1]}" for v in used.values())
    return f"""    <worksheet name={quoteattr(name)}>
      <layout-options>
        <title><formatted-text><run bold='true' fontsize='11' fontcolor='#262626'>{escape(title)}</run></formatted-text></title>
      </layout-options>
      <table>
        <view>
          <datasources><datasource caption={quoteattr(s.caption)} name='{s.key}' /></datasources>
          <datasource-dependencies datasource='{s.key}'>
{decl}
{insts}
          </datasource-dependencies>
{sort_xml}          <aggregation value='true' />
        </view>
        <style>{rules}</style>
        <panes>
{chr(10).join(body)}
        </panes>
        <rows>{shelf(row_refs, " + " if len(panes) > 1 else " / ")}</rows>
        <cols>{shelf(col_refs, " / ")}</cols>
      </table>
    </worksheet>"""


def build_sheets(S: dict[str, Src], meta: dict) -> list[tuple[str, str]]:
    sheets: list[tuple[str, str]] = []

    def add(name: str, *args, **kw) -> None:
        sheets.append((name, sheet(args[0], name, *args[1:], **kw)))

    # 1. speedup y eficiencia: serie con marcadores + geometría auxiliar en el eje superpuesto
    for key, name, title, ytitle, ylim in (
            ("speedup", "1a Speedup", "(a) Speedup (mediana, barras mín–máx)", "Speedup Sn = T1/Tn", (0, 16.8)),
            ("efficiency", "1b Eficiencia", "(b) Eficiencia paralela", "Eficiencia En = Sn/n", (0, 1.08))):
        s = S[key]
        add(name, s, title, [("y_serie", "Avg"), ("y_tramo", "Avg")], [("x", None)],
            [pane(s, "Automatic", color="serie"),
             pane(s, "Circle", color="serie", size=1.2),
             pane(s, "Line", color="serie", detail=("tramo",), path="punto", size=0.6)],
            dual=True,
            axes={("y_serie", "Avg", "rows"): {"title": ytitle, "min": ylim[0], "max": ylim[1]},
                  ("x", None, "cols"): {"title": "Procesos / núcleos n", "min": 0.3, "max": 16.7}})

    # 2. precio y volatilidad: dos paneles apilados con el eje de fechas compartido
    s = S["price_vol"]
    add("2 Precio y volatilidad", s, "Precio y volatilidad realizada anualizada (ventana 5 días)",
        [("close", "Avg"), ("rv_pct", "Avg")], [("fecha_hora", None)],
        [pane(s, "Line", mark_color=BLUE, size=0.4), pane(s, "Line", mark_color=BLUE, size=0.4),
         pane(s, "Line", mark_color=ORANGE, size=0.4)],
        axes={("close", "Avg", "rows"): {"title": "EUR/USD (M15)", "min": 0.96, "max": 1.22},
              ("rv_pct", "Avg", "rows"): {"title": "Vol. realizada (%)", "min": 0, "max": 21},
              ("fecha_hora", None, "cols"): {"title": ""}})

    # 3a. histograma con normal ajustada
    s = S["hist"]
    lo, hi = meta["hist_xlim"]
    add("3a Histograma", s, f"Colas pesadas: curtosis = {meta['kurtosis']:.1f}  (línea roja: normal ajustada)",
        [("y_barra", "Avg"), ("y_normal", "Avg")], [("x", None)],
        [pane(s, "Polygon", detail=("tramo",), path="punto", mark_color="#4c7dbc"),
         pane(s, "Polygon", detail=("tramo",), path="punto", mark_color="#4c7dbc"),
         pane(s, "Line", detail=("tramo",), path="punto", mark_color=RED, size=0.7)],
        dual=True, axes={("y_barra", "Avg", "rows"): {"title": "Densidad", "min": 0, "max": 0.147},
                         ("x", None, "cols"): {"title": "Retorno M15 (bp)", "min": round(lo, 2), "max": round(hi, 2)}})

    # 3b. QQ-plot
    s = S["qq"]
    add("3b QQ-plot", s, "QQ-plot frente a la Normal", [("y_punto", "Avg"), ("y_ajuste", "Avg")], [("x", None)],
        [pane(s, "Circle", detail=("punto",), mark_color=BLUE, size=0.5),
         pane(s, "Circle", detail=("punto",), mark_color=BLUE, size=0.5),
         pane(s, "Line", mark_color=RED, size=0.7)],
        dual=True, axes={("y_punto", "Avg", "rows"): {"title": "Valores ordenados (bp)", "min": -115, "max": 170},
                         ("x", None, "cols"): {"title": "Cuantiles teóricos", "min": -4.8, "max": 4.8}})

    # 4. correlación móvil
    s = S["corr"]
    add("4 Correlacion movil", s, "EUR/USD frente a DXY, GBP/USD y USD/JPY: relaciones cambiantes, no constantes",
        [("correlacion", "Avg")], [("fecha", None)], [pane(s, "Line", color="activo", size=0.6)],
        axes={("correlacion", "Avg", "rows"): {"title": "Correlación móvil (60 días, retornos diarios)", "min": -1.05, "max": 1.0},
              ("fecha", None, "cols"): {"title": ""}})

    # 5. diagrama de caja: polígonos (cajas) + segmentos (bordes, bigotes, mediana y referencia)
    s = S["cost"]
    add("5 Coste en R", s, f"El coste fijo pesa más cuando el stop es estrecho  (línea roja: mediana global = {meta['cost_median']:.2f} R)",
        [("y_caja", "Avg"), ("y_tramo", "Avg")], [("x", None)],
        [pane(s, "Polygon", detail=("tramo",), path="punto", mark_color=BOX_FILL),
         pane(s, "Polygon", detail=("tramo",), path="punto", mark_color=BOX_FILL),
         pane(s, "Line", color="serie", detail=("tramo",), path="punto", size=0.35)],
        dual=True,
        axes={("y_caja", "Avg", "rows"): {"title": "Coste ida y vuelta en R (1.5 pips / stop)", "min": 0, "max": round(meta["cost_ylim"], 3)},
              ("x", None, "cols"): {"title": "Hora UTC", "min": -0.6, "max": 23.6}})

    # 6. tasa positiva neta: dos paneles (universo) con la cifra en cada celda
    s = S["posrate"]
    add("6 Tasa positiva neta", s, "Tasa positiva NETA de costes por experimento (desarrollo) · TP:SL (× ATR) por horizonte (velas M15)",
        [("tp_sl", None)], [("universo", None), ("horizonte", None)],
        [pane(s, "Square", color=("tasa_positiva", "Avg"), text=("tasa_positiva", "Avg"), size=8,
              extra={"mark-labels-show": "true", "mark-labels-cull": "false"})],
        ramp=("tasa_positiva", "Avg", BLUES, 0.25, 0.5), sorts={"universo": ["solo EUR/USD", "+ DXY/GBP/JPY"]},
        text_format=("tasa_positiva", "Avg", "n0.000"))

    # 7. rango medio por hora UTC (filas) y día (columnas)
    s = S["range"]
    add("7 Rango hora-dia", s, "Rango M15 medio (pips) por hora UTC y día: la liquidez concentra la oportunidad (y el coste relativo)",
        [("hora_utc", None)], [("dia", None)], [pane(s, "Square", color=("rango_pips", "Avg"), size=8)],
        ramp=("rango_pips", "Avg", YLORBR, 2.5, 13.0), sorts={"dia": DOW})
    return sheets


# zona = (tipo, hoja, x, y, ancho, alto, extra)
LAYOUT_W, LAYOUT_H = 1600, 2060
LAYOUT = [
    ("title", None, 12, 8, 1576, 40, "Artículo final · Analítica de riesgo cambiario EUR/USD"),
    ("speedkey", None, 12, 52, 1576, 44, None),
    ("sheet", "1a Speedup", 12, 100, 782, 440, None),
    ("sheet", "1b Eficiencia", 806, 100, 782, 440, None),
    ("sheet", "2 Precio y volatilidad", 12, 552, 782, 500, None),
    ("sheet", "3a Histograma", 806, 552, 391, 500, None),
    ("sheet", "3b QQ-plot", 1197, 552, 391, 500, None),
    ("legend", "4 Correlacion movil", 12, 1064, 782, 44, ("corr", "activo", None)),
    ("sheet", "4 Correlacion movil", 12, 1108, 782, 414, None),
    ("sheet", "5 Coste en R", 806, 1064, 782, 458, None),
    ("sheet", "6 Tasa positiva neta", 12, 1534, 760, 434, None),
    ("legend", "6 Tasa positiva neta", 12, 1976, 340, 72, ("posrate", "tasa_positiva", "Avg")),
    ("sheet", "7 Rango hora-dia", 784, 1534, 640, 514, None),
    ("legend", "7 Rango hora-dia", 1436, 1534, 152, 90, ("range", "rango_pips", "Avg")),
]


def build_xml(data: dict[str, pd.DataFrame], meta: dict, directory: str, layout: list = LAYOUT,
              size: tuple[int, int] = (LAYOUT_W, LAYOUT_H)) -> str:
    S = {k: Src(k, df, directory) for k, df in data.items()}
    sheets = build_sheets(S, meta)
    names = [n for n, _ in sheets]
    W, H = size
    zid = [100]

    def pos(x, y, w, h):
        zid[0] += 1
        return f"h='{round(h / H * 100000)}' id='{zid[0]}' w='{round(w / W * 100000)}' x='{round(x / W * 100000)}' y='{round(y / H * 100000)}'"

    zones, shown, legend_deps = [], [], {}
    for kind, name, x, y, w, h, extra in layout:
        if kind == "speedkey":
            keys = [("●  Feature engineering (MP)", BLUE), ("●  Triple barrier (MP)", GREY), ("●  Walk-forward (MP)", ORANGE),
                    ("●  Spark ETL", GREEN), ("- - -  Ideal", "#000000"), ("- - -  " + PHYSICAL_CPUS_LABEL, RED)]
            runs = "".join(f"<run fontcolor='{c}' fontsize='10'>{escape(t)}          </run>" for t, c in keys)
            zones.append(f"          <zone {pos(x, y, w, h)} type-v2='text'><formatted-text>{runs}</formatted-text></zone>")
        elif kind == "title":
            zones.append(f"          <zone {pos(x, y, w, h)} type-v2='text'><formatted-text><run bold='true' fontcolor='#262626' fontsize='17'>"
                         f"{escape(extra)}</run></formatted-text></zone>")
        elif kind == "sheet":
            shown.append(name)
            zones.append(f"          <zone {pos(x, y, w, h)} name={quoteattr(name)} show-title='true' />")
        else:
            key, col, agg = extra
            legend_deps[key] = (col, agg)
            horz = "leg-item-layout='horz' " if agg is None else ""
            zones.append(f"          <zone {pos(x, y, w, h)} {horz}name={quoteattr(name)} pane-specification-id='0' "
                         f"param='{S[key].ref(col, agg)}' show-title='{'false' if agg is None else 'true'}' type-v2='color' />")
    deps = "\n".join(f"      <datasource-dependencies datasource='{k}'>\n        {S[k].decl(c)}\n        {S[k].inst(c, a)[1]}\n      </datasource-dependencies>"
                     for k, (c, a) in legend_deps.items())
    dash_sources = "\n".join(f"        <datasource caption={quoteattr(S[k].caption)} name='{k}' />" for k in legend_deps)
    wins = "\n".join(f"    <window class='worksheet' name={quoteattr(n)}><cards><edge name='left'><strip size='160'><card type='pages' /><card type='filters' /><card type='marks' /></strip></edge>"
                     f"<edge name='top'><strip size='2147483647'><card type='columns' /></strip><strip size='2147483647'><card type='rows' /></strip><strip size='31'><card type='title' /></strip></edge></cards></window>"
                     for n in names)
    fit = {"6 Tasa positiva neta", "7 Rango hora-dia"}
    views = "".join(f"<viewpoint name={quoteattr(n)}><zoom type='entire-view' /></viewpoint>" if n in fit
                    else f"<viewpoint name={quoteattr(n)} />" for n in shown)
    return f"""<?xml version='1.0' encoding='utf-8' ?>

<workbook locale='en_US' source-build='0.0.0 (0000.0.0.0)' source-platform='win' version='18.1' xmlns:user='http://www.tableausoftware.com/xml/user'>
  <preferences>
    <preference name='ui.encoding.shelf.height' value='24' />
    <preference name='ui.shelf.height' value='26' />
  </preferences>
  <datasources>
{chr(10).join(s.xml() for s in S.values())}
  </datasources>
  <worksheets>
{chr(10).join(x for _, x in sheets)}
  </worksheets>
  <dashboards>
    <dashboard name={quoteattr(DASH)}>
      <style />
      <size maxheight='{H}' maxwidth='{W}' minheight='{H}' minwidth='{W}' />
      <datasources>
{dash_sources}
      </datasources>
{deps}
      <zones>
        <zone h='100000' id='3' type-v2='layout-basic' w='100000' x='0' y='0'>
{chr(10).join(zones)}
        </zone>
      </zones>
    </dashboard>
  </dashboards>
  <windows source-height='30'>
    <window class='dashboard' maximized='true' name={quoteattr(DASH)}>
      <viewpoints>{views}</viewpoints>
      <active id='-1' />
    </window>
{wins}
  </windows>
</workbook>
"""


def main() -> int:
    data, meta = export_data()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    twb = OUT_DIR / f"{WB_NAME}.twb"  # rutas absolutas: abre directo en esta máquina
    twb.write_text(build_xml(data, meta, str(DATA_DIR)), encoding="utf-8")
    twbx = OUT_DIR / f"{WB_NAME}.twbx"  # empaquetado: portable, con los CSV dentro
    with zipfile.ZipFile(twbx, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{WB_NAME}.twb", build_xml(data, meta, "Data/article"))
        for k in data:
            zf.write(DATA_DIR / f"art_{k}.csv", f"Data/article/art_{k}.csv")
    print(f"escrito {twb}\nescrito {twbx}\nCSV en {DATA_DIR}")
    for k, df in data.items():
        print(f"  art_{k}.csv: {len(df)} filas")
    print({k: v for k, v in meta.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
