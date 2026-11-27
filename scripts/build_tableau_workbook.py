# Este archivo: arma el libro de Tableau (.twb/.twbx) con los datos del proyecto.
"""Genera el libro de Tableau (.twb y .twbx empaquetado) del Command Center de búsqueda de señal.

Fuentes: ``data/processed/bi/fact_alpha_*.csv`` (las produce ``python -m ml_trading_pipeline.alpha_report``).
Contenido: 7 hojas (KPIs, decisiones, validación vs OOS, expectativa por target/modelo, mapa horizonte×TP, coste sin edge, curva OOS),
1 dashboard con filtros rápidos (target, modelo, variables, horizonte), acciones de resaltado cruzado y jerarquías de *drill-down*
(horizonte → TP/SL; target → modelo). Sin verde: el estado ABSTAIN/REJECTED nunca se colorea como éxito.

    python scripts/build_tableau_workbook.py [--out docs/dashboards/tableau]
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BI_DIR = ROOT / "data" / "processed" / "bi"
WB_NAME = "EURUSD_Command_Center_Alpha"

SOURCES = {
    "exp": ("fact_alpha_experiments.csv", "Experimentos pre-registrados"),
    "trd": ("fact_alpha_oos_trades_top.csv", "Operaciones OOS (top 30 por validation)"),
    "drag": ("fact_alpha_cost_drag.csv", "Coste de operar sin edge"),
    "kpi": ("fact_alpha_kpi.csv", "KPIs"),
}
ORDINAL_DIMS = {"exp": {"horizon", "tp_atr", "sl_atr", "validation_rank", "val_folds_accepted"}, "drag": {"horizon", "tp_atr", "sl_atr"}}
DATETIME_COLS = {"signal_time"}
DRILL = {"exp": [("Horizonte > TP > SL", ["horizon", "tp_atr", "sl_atr"]), ("Target > Modelo > Variables", ["target", "model", "feature_set"])]}


def tab_type(dtype: str, name: str) -> str:
    if name in DATETIME_COLS:
        return "datetime"
    if dtype.startswith("int"):
        return "integer"
    if dtype.startswith("float"):
        return "real"
    if dtype == "bool":
        return "boolean"
    return "string"


class Source:
    def __init__(self, key: str, directory: str) -> None:
        self.key, self.directory = key, directory
        self.file, self.caption = SOURCES[key]
        df = pd.read_csv(BI_DIR / self.file, nrows=2000)
        self.columns = [(c, tab_type(str(df[c].dtype), c)) for c in df.columns]

    def is_dim(self, col: str) -> bool:
        t = dict(self.columns)[col]
        return t in ("string", "boolean", "datetime") or col in ORDINAL_DIMS.get(self.key, set())

    def xml(self) -> str:
        cols = "\n".join(f"            <column datatype='{t}' name={quoteattr(c)} ordinal='{i}' />" for i, (c, t) in enumerate(self.columns))
        defs = []
        for c, t in self.columns:
            if c in ORDINAL_DIMS.get(self.key, set()):
                defs.append(f"      <column datatype='{t}' name={quoteattr('[' + c + ']')} role='dimension' type='ordinal' />")
            elif t == "datetime":
                defs.append(f"      <column datatype='datetime' name={quoteattr('[' + c + ']')} role='dimension' type='ordinal' />")
        drills = ""
        if self.key in DRILL:
            paths = "\n".join(f"        <drill-path name={quoteattr(n)}>" + "".join(f"<field>[{f}]</field>" for f in fs) + "</drill-path>" for n, fs in DRILL[self.key])
            drills = f"      <drill-paths>\n{paths}\n      </drill-paths>\n"
        tname = self.file.replace(".", "#")
        return f"""    <datasource caption={quoteattr(self.caption)} inline='true' name='{self.key}' version='18.1'>
      <connection class='federated'>
        <named-connections>
          <named-connection name='{self.key}leaf'>
            <connection class='textscan' directory={quoteattr(self.directory)} filename={quoteattr(self.file)} password='' server='' />
          </named-connection>
        </named-connections>
        <relation connection='{self.key}leaf' name={quoteattr(self.file)} table='[{tname}]' type='table'>
          <columns character-set='UTF-8' header='yes' locale='en_US' separator=','>
{cols}
          </columns>
        </relation>
      </connection>
      <aliases enabled='yes' />
      <column datatype='integer' name='[Number of Records]' role='measure' type='quantitative' user:auto-column='numrec'>
        <calculation class='tableau' formula='1' />
      </column>
{chr(10).join(defs)}
{drills}      <layout dim-ordering='alphabetic' dim-percentage='0.5' measure-ordering='alphabetic' measure-percentage='0.5' show-structure='true' />
    </datasource>"""


# ---------------------------------------------------------------------------
# Hojas
# ---------------------------------------------------------------------------

def inst(src: Source, col: str, agg: str | None = None) -> tuple[str, str]:
    """(nombre de instancia, XML de dependencia). ``agg`` = None → dimensión; 'Avg'/'Sum'/'Max'/'Count'."""
    t = dict(src.columns)[col] if col != "Number of Records" else "integer"
    if agg == "Attr":  # texto: ATTR() de una dimensión (tarjetas KPI)
        name = f"[attr:{col}:nk]"
        return name, f"<column-instance column='[{col}]' derivation='Attribute' name='{name}' pivot='key' type='nominal' />"
    if agg:
        short = {"Avg": "avg", "Sum": "sum", "Max": "max", "Count": "cnt"}[agg]
        name = f"[{short}:{col}:qk]"
        return name, f"<column-instance column='[{col}]' derivation='{agg}' name='{name}' pivot='key' type='quantitative' />"
    if t == "datetime":
        name = f"[none:{col}:qk]"
        return name, f"<column-instance column='[{col}]' derivation='None' name='{name}' pivot='key' type='quantitative' />"
    if src.is_dim(col) and col in ORDINAL_DIMS.get(src.key, set()):
        name = f"[none:{col}:ok]"
        return name, f"<column-instance column='[{col}]' derivation='None' name='{name}' pivot='key' type='ordinal' />"
    name = f"[none:{col}:nk]"
    return name, f"<column-instance column='[{col}]' derivation='None' name='{name}' pivot='key' type='nominal' />"


def column_decl(src: Source, col: str) -> str:
    if col == "Number of Records":
        return "<column datatype='integer' name='[Number of Records]' role='measure' type='quantitative' user:auto-column='numrec'><calculation class='tableau' formula='1' /></column>"
    t = dict(src.columns)[col]
    if col in ORDINAL_DIMS.get(src.key, set()):
        return f"<column datatype='{t}' name='[{col}]' role='dimension' type='ordinal' />"
    if t == "datetime":
        return f"<column datatype='datetime' name='[{col}]' role='dimension' type='ordinal' />"
    if t in ("string", "boolean"):
        return f"<column datatype='{t}' name='[{col}]' role='dimension' type='nominal' />"
    return f"<column datatype='{t}' name='[{col}]' role='measure' type='quantitative' />"


def worksheet(src: Source, name: str, title: str, mark: str, rows: list[tuple[str, str | None]], cols: list[tuple[str, str | None]],
              color: tuple[str, str | None] | None = None, detail: list[str] | None = None, text: tuple[str, str | None] | None = None,
              filters: list[str] | None = None, palette: dict[str, str] | None = None) -> str:
    used: dict[str, tuple[str, str]] = {}

    def reg(col: str, agg: str | None) -> str:
        n, x = inst(src, col, agg)
        used[n] = (col, x)
        return f"[{src.key}].{n}"

    row_s = " / ".join(reg(c, a) for c, a in rows)
    col_s = " / ".join(reg(c, a) for c, a in cols)
    enc = []
    if color:
        enc.append(f"<color column='{reg(*color)}' />")
    if text:
        enc.append(f"<text column='{reg(*text)}' />")
    for d in detail or []:
        enc.append(f"<lod column='{reg(d, None)}' />")
    flt = ""
    for f in filters or []:
        n, _ = inst(src, f, None)
        reg(f, None)
        flt += (f"          <filter class='categorical' column='[{src.key}].{n}'>\n            <groupfilter function='level-members' level='{n}' "
                f"user:ui-enumeration='all' user:ui-marker='enumerate' />\n          </filter>\n")
    palette_xml = ""
    if palette and color:
        maps = "".join(f"<map to='{c}'><bucket>&quot;{k}&quot;</bucket></map>" for k, c in palette.items())
        palette_xml = (f"<style><style-rule element='mark'><encoding attr='color' field='[{src.key}].{inst(src, color[0], color[1])[0]}' type='palette'>"
                       f"{maps}</encoding></style-rule></style>")
    decl = "\n".join(f"            {column_decl(src, c)}" for c in sorted({v[0] for v in used.values()}))
    insts = "\n".join(f"            {v[1]}" for v in used.values())
    return f"""    <worksheet name={quoteattr(name)}>
      <layout-options>
        <title><formatted-text><run fontsize='12'>{escape(title)}</run></formatted-text></title>
      </layout-options>
      <table>
        <view>
          <datasources><datasource caption={quoteattr(src.caption)} name='{src.key}' /></datasources>
          <datasource-dependencies datasource='{src.key}'>
{decl}
{insts}
          </datasource-dependencies>
{flt}          <aggregation value='true' />
        </view>
        <style />
        <panes>
          <pane selection-relaxation-option='selection-relaxation-allow'>
            <view><breakdown value='auto' /></view>
            <mark class='{mark}' />
            <encodings>{''.join(enc)}</encodings>
            {palette_xml}
          </pane>
        </panes>
        <rows>{row_s}</rows>
        <cols>{col_s}</cols>
      </table>
    </worksheet>"""


def build_xml(directory: str) -> str:
    S = {k: Source(k, directory) for k in SOURCES}
    e, t, d, k = S["exp"], S["trd"], S["drag"], S["kpi"]
    flt = ["target", "model", "feature_set"]
    pal = {"REJECTED": "#c0392b", "ABSTAIN": "#7f8c8d", "VALIDATED_DEV": "#e67e22"}
    sheets = [
        worksheet(k, "KPIs", "KPIs de la búsqueda (estado, experimentos, Reality Check, holdout)", "Text", [("kpi", None)], [], text=("value", "Attr")),
        worksheet(e, "Decisiones", "Decisión por experimento (sin verde: nada está validado)", "Bar", [("decision", None)], [("Number of Records", "Sum")],
                  color=("decision", None), palette=pal, filters=flt),
        worksheet(e, "Validacion vs OOS", "Evidencia de validation vs expectativa OOS neta (R)", "Circle", [("oos_expectancy_r", "Avg")],
                  [("val_rank_lcb_r", "Avg")], color=("target", None), detail=["experiment_id"], filters=flt),
        worksheet(e, "Expectativa por target", "Expectativa OOS neta media por target y modelo (R/operación)", "Bar", [("oos_expectancy_r", "Avg")],
                  [("target", None), ("model", None)], color=("model", None), filters=flt),
        worksheet(e, "Mapa horizonte x TP", "Expectativa OOS media por horizonte × TP (ATR)", "Square", [("horizon", None)], [("tp_atr", None)],
                  color=("oos_expectancy_r", "Avg"), text=("oos_expectancy_r", "Avg"), filters=flt),
        worksheet(d, "Coste sin edge", "R medio de una entrada aleatoria por barrera (rojo = SL 1 ATR)", "Bar", [("random_entry_mean_r", "Avg")],
                  [("sl_atr", None), ("horizon", None), ("tp_atr", None)], color=("sl_atr", None)),
        worksheet(t, "Curva OOS", "R neto acumulado OOS (costes 1×) de los 30 mejores por validation", "Line", [("cum_r", "Max")],
                  [("signal_time", None)], detail=["experiment_id"]),
    ]
    actions = """  <actions>
    <action caption='Resaltar target' name='[Action1]'>
      <activation auto-clear='true' type='on-select' />
      <source dashboard='Command Center' type='sheet' />
      <command command='tsc:brush'>
        <param name='field-captions' value='target' />
        <param name='target' value='Command Center' />
      </command>
    </action>
    <action caption='Resaltar experimento' name='[Action2]'>
      <activation auto-clear='true' type='on-select' />
      <source dashboard='Command Center' type='sheet' />
      <command command='tsc:brush'>
        <param name='field-captions' value='experiment_id' />
        <param name='target' value='Command Center' />
      </command>
    </action>
  </actions>"""
    # Dashboard (coordenadas en 1/100000 del lienzo)
    z = [
        ("title", None, 0, 0, 100000, 6000), ("filter", "[exp].[none:target:nk]", 0, 6000, 22000, 7000),
        ("filter", "[exp].[none:model:nk]", 22000, 6000, 22000, 7000), ("filter", "[exp].[none:feature_set:nk]", 44000, 6000, 22000, 7000),
        ("sheet", "KPIs", 0, 13000, 34000, 22000), ("sheet", "Decisiones", 34000, 13000, 33000, 22000), ("sheet", "Coste sin edge", 67000, 13000, 33000, 22000),
        ("sheet", "Validacion vs OOS", 0, 35000, 50000, 32000), ("sheet", "Mapa horizonte x TP", 50000, 35000, 50000, 32000),
        ("sheet", "Expectativa por target", 0, 67000, 50000, 33000), ("sheet", "Curva OOS", 50000, 67000, 50000, 33000),
    ]
    zid = 10
    zones = []
    for kind, ref, x, y, w, h in z:
        zid += 1
        if kind == "title":
            zones.append(f"          <zone h='{h}' id='{zid}' type='title' w='{w}' x='{x}' y='{y}' />")
        elif kind == "filter":
            zones.append(f"          <zone h='{h}' id='{zid}' mode='checkdropdown' name='Experimentos pre-registrados' param='{ref}' type-v2='filter' w='{w}' x='{x}' y='{y}' />")
        else:
            zones.append(f"          <zone h='{h}' id='{zid}' name={quoteattr(ref)} show-title='true' w='{w}' x='{x}' y='{y}' />")
    dash_deps = "\n".join(f"      <datasource-dependencies datasource='{k_}'>\n        {column_decl(S[k_], c)}\n        {inst(S[k_], c, None)[1]}\n      </datasource-dependencies>"
                          for k_, c in (("exp", "target"), ("exp", "model"), ("exp", "feature_set")))
    wins = "\n".join(f"    <window class='worksheet' name={quoteattr(n)}><cards><edge name='left'><strip size='160'><card type='pages' /><card type='filters' /><card type='marks' /></strip></edge>"
                     f"<edge name='top'><strip size='2147483647'><card type='columns' /></strip><strip size='2147483647'><card type='rows' /></strip><strip size='31'><card type='title' /></strip></edge></cards></window>"
                     for n in ("KPIs", "Decisiones", "Validacion vs OOS", "Expectativa por target", "Mapa horizonte x TP", "Coste sin edge", "Curva OOS"))
    views = "".join(f"<viewpoint name={quoteattr(n)} />" for n in ("KPIs", "Decisiones", "Validacion vs OOS", "Expectativa por target", "Mapa horizonte x TP", "Coste sin edge", "Curva OOS"))
    return f"""<?xml version='1.0' encoding='utf-8' ?>

<workbook locale='es_ES' source-build='0.0.0 (0000.0.0.0)' source-platform='win' version='18.1' xmlns:user='http://www.tableausoftware.com/xml/user'>
  <preferences>
    <preference name='ui.encoding.shelf.height' value='24' />
    <preference name='ui.shelf.height' value='26' />
  </preferences>
  <datasources>
{chr(10).join(s.xml() for s in S.values())}
  </datasources>
{actions}
  <worksheets>
{chr(10).join(sheets)}
  </worksheets>
  <dashboards>
    <dashboard name='Command Center'>
      <layout-options>
        <title><formatted-text><run fontsize='14'>EUR/USD · búsqueda de señal · Sin edge neto validado: el sistema continúa investigando y no abre operaciones</run></formatted-text></title>
      </layout-options>
      <size maxheight='900' maxwidth='1500' minheight='900' minwidth='1500' />
      <datasources>
        <datasource caption={quoteattr(e.caption)} name='exp' />
      </datasources>
{dash_deps}
      <zones>
        <zone h='100000' id='3' type='layout-basic' w='100000' x='0' y='0'>
{chr(10).join(zones)}
        </zone>
      </zones>
    </dashboard>
  </dashboards>
  <windows source-height='30'>
    <window class='dashboard' maximized='true' name='Command Center'>
      <viewpoints>{views}</viewpoints>
      <active id='-1' />
    </window>
{wins}
  </windows>
</workbook>
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(ROOT / "docs" / "dashboards" / "tableau"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # .twb "suelto": rutas absolutas a data/processed/bi (abre directamente en esta máquina)
    twb = out / f"{WB_NAME}.twb"
    twb.write_text(build_xml(str(BI_DIR)), encoding="utf-8")
    # .twbx: libro + CSV en Data/bi (portátil, se puede mover o compartir)
    twbx = out / f"{WB_NAME}.twbx"
    with zipfile.ZipFile(twbx, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{WB_NAME}.twb", build_xml("Data/bi"))
        for f, _ in SOURCES.values():
            z.write(BI_DIR / f, f"Data/bi/{f}")
    print(f"escrito {twb}\nescrito {twbx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
