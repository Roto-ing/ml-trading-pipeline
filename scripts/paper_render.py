# Este archivo: convierte los bloques de texto del paper a LaTeX y a Word.
"""Motor mínimo de documentos: bloques → LaTeX (IEEEtran conference) y DOCX (2 columnas).

Bloques soportados::

    ("title", str) · ("authors", [(name, affil)]) · ("abstract", str) · ("keywords", str)
    ("h1", str) · ("h2", str) · ("p", str) · ("eq", latex, plain) · ("bullets", [str])
    ("table", caption, header, rows, label[, wide[, columnas_latex[, anchos_docx]]]) · ("fig", path, caption, label, wide: bool)
    ("refs", [str])
    ("decl", titulo, [parrafos])   # apartado final (despues de las referencias), p. ej. la declaracion de uso de IA

En los párrafos, el texto entre ``$...$`` es LaTeX matemático. Fuera de ``$`` se escapan
``% & _ # $``. Las citas se escriben como ``[n]``.
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

_MATH = re.compile(r"(\$[^$]+\$)")
_SYMBOLS = {r"\le": "≤", r"\ge": "≥", r"\times": "×", r"\cdot": "·", r"\sigma": "σ", r"\hat{R}": "R̂",
            r"\hat R": "R̂", r"\Delta": "Δ", r"\approx": "≈", r"\sum": "Σ", r"\infty": "∞", r"\rightarrow": "→",
            r"\in": "∈", r"\neq": "≠", r"\pm": "±", r"\gamma": "γ", r"\Phi": "Φ", r"\mathrm": "", r"\text": "",
            r"\operatorname": "", r"\left": "", r"\right": "", r"\,": " ", r"\;": " ", r"\!": "", r"\frac": "",
            r"\mathbb{1}": "1", r"\lvert": "|", r"\rvert": "|", r"\_": "_", r"\%": "%", r"\&": "&"}


def esc(text: str) -> str:
    out = []
    for part in _MATH.split(text):
        if part.startswith("$") and part.endswith("$") and len(part) > 1:
            out.append(part)
        else:
            out.append(part.replace("\\", r"\textbackslash{}").replace("%", r"\%").replace("&", r"\&")
                       .replace("_", r"\_").replace("#", r"\#").replace("~", r"\textasciitilde{}")
                       .replace("→", r"$\rightarrow$").replace("≈", r"$\approx$").replace("≥", r"$\geq$")
                       .replace("≤", r"$\leq$").replace("×", r"$\times$").replace("±", r"$\pm$")
                       .replace("₂", r"$_2$").replace("ₙ", r"$_n$").replace("₁", r"$_1$"))
    return "".join(out)


def plain_math(tex: str) -> str:
    s = tex.strip("$")
    for k, v in sorted(_SYMBOLS.items(), key=lambda kv: -len(kv[0])):
        s = s.replace(k, v)
    s = re.sub(r"\^\{([^}]*)\}", r"^\1", s)
    s = re.sub(r"_\{([^}]*)\}", r"_\1", s)
    return s.replace("{", "").replace("}", "")


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------

def to_latex(blocks: list, lang: str) -> str:
    babel = "spanish,es-noshorthands" if lang == "es" else "english"
    head = [r"\documentclass[conference]{IEEEtran}", r"\IEEEoverridecommandlockouts",
            r"\usepackage[utf8]{inputenc}", r"\usepackage[T1]{fontenc}", rf"\usepackage[{babel}]{{babel}}",
            r"\usepackage{amsmath,amssymb}", r"\usepackage{graphicx}", r"\usepackage{booktabs}",
            r"\usepackage{xcolor}", r"\usepackage[hidelinks]{hyperref}", r"\usepackage{cite}",
            r"\graphicspath{{figures/}}", r"\begin{document}"]
    body: list[str] = []
    refs: list[str] = []
    decl = None
    title = authors = abstract = keywords = None
    for b in blocks:
        kind = b[0]
        if kind == "title":
            title = b[1]
        elif kind == "authors":
            authors = b[1]
        elif kind == "abstract":
            abstract = b[1]
        elif kind == "keywords":
            keywords = b[1]
        elif kind == "h1":
            body.append(rf"\section{{{esc(b[1])}}}")
        elif kind == "h2":
            body.append(rf"\subsection{{{esc(b[1])}}}")
        elif kind == "p":
            body.append(re.sub(r"\[(\d+(?:[,–-]\s?\d+)*)\]", lambda m: r"\cite{" + ",".join(
                f"r{x.strip()}" for x in re.split(r"[,]", m.group(1).replace("–", ",").replace("-", ","))) + "}",
                esc(b[1])) + "\n")
        elif kind == "eq":
            body.append(r"\begin{equation}" + "\n" + b[1] + "\n" + r"\end{equation}")
        elif kind == "bullets":
            body.append(r"\begin{itemize}" + "".join(rf"\item {esc(x)}" + "\n" for x in b[1]) + r"\end{itemize}")
        elif kind == "table":
            _, caption, header, rows, label = b[:5]
            wide = len(b) > 5 and b[5]
            env = "table*" if wide else "table"
            cols = b[6] if len(b) > 6 and b[6] else "l" + "r" * (len(header) - 1)   # b[6]: columnas LaTeX propias (p{..}) para tablas de texto
            t = [rf"\begin{{{env}}}[!t]", r"\centering", r"\footnotesize", rf"\caption{{{esc(caption)}}}",
                 rf"\label{{{label}}}", r"\setlength{\tabcolsep}{3pt}", rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
                 " & ".join(rf"\textbf{{{esc(h)}}}" for h in header) + r" \\", r"\midrule"]
            t += [" & ".join(esc(str(c)) for c in row) + r" \\" for row in rows]
            t += [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}"]
            body.append("\n".join(t))
        elif kind == "fig":
            _, path, caption, label = b[:4]
            wide = len(b) > 4 and b[4]
            env = "figure*" if wide else "figure"
            width = r"0.92\textwidth" if wide else r"\columnwidth"
            body.append("\n".join([rf"\begin{{{env}}}[!t]", r"\centering",
                                   rf"\includegraphics[width={width}]{{{Path(path).name}}}",
                                   rf"\caption{{{esc(caption)}}}", rf"\label{{{label}}}", rf"\end{{{env}}}"]))
        elif kind == "refs":
            refs = b[1]
        elif kind == "decl":
            decl = (b[1], b[2])
    out = head + [rf"\title{{{esc(title)}}}"]
    if authors:
        if len(authors) > 1 and len({a for _, a in authors}) == 1:
            # varios autores con la misma afiliacion: nombres de 3 en 3 y la afiliacion una sola vez
            filas = [", ".join(esc(n) for n, _ in authors[i:i + 3]) for i in range(0, len(authors), 3)]
            blocks_a = [r"\IEEEauthorblockN{" + r"\\".join(filas) + "}" + "\n" +
                        r"\IEEEauthorblockA{" + r"\\".join(esc(x) for x in authors[0][1].split("\\\\")) + "}"]
        else:
            blocks_a = [rf"\IEEEauthorblockN{{{esc(n)}}}" + "\n" +
                        r"\IEEEauthorblockA{" + r"\\".join(esc(x) for x in a.split("\\\\")) + "}" for n, a in authors]
        out.append(r"\author{" + r"\and ".join(blocks_a) + "}")
    out += [r"\maketitle"]
    if abstract:
        out.append(r"\begin{abstract}" + esc(abstract) + r"\end{abstract}")
    if keywords:
        out.append(r"\begin{IEEEkeywords}" + esc(keywords) + r"\end{IEEEkeywords}")
    out += body
    if refs:
        out.append(r"\begin{thebibliography}{99}")
        out += [rf"\bibitem{{r{i}}} {esc(r)}" for i, r in enumerate(refs, start=1)]
        out.append(r"\end{thebibliography}")
    if decl:
        out.append(rf"\section*{{{esc(decl[0])}}}")
        out += [esc(par) + "\n" for par in decl[1]]
    out.append(r"\end{document}")
    return "\n\n".join(out)


# ---------------------------------------------------------------------------
# DOCX (aproximación de la plantilla IEEE: Times 10 pt, 2 columnas)
# ---------------------------------------------------------------------------

def _columns(section, n: int) -> None:
    cols = section._sectPr.xpath("./w:cols")
    col = cols[0] if cols else OxmlElement("w:cols")
    col.set(qn("w:num"), str(n))
    col.set(qn("w:space"), "360")
    if not cols:
        section._sectPr.append(col)


def _runs(par, text: str, size: float = 10, italic_math: bool = True) -> None:
    for part in _MATH.split(text):
        if not part:
            continue
        is_math = part.startswith("$") and part.endswith("$") and len(part) > 1
        run = par.add_run(plain_math(part) if is_math else part)
        run.font.size = Pt(size)
        run.italic = is_math and italic_math


def to_docx(blocks: list, path: Path, fig_dir: Path, lang: str) -> None:
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.font.size = Pt(10)
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Inches(0.62))
    sec.top_margin, sec.bottom_margin = Inches(0.75), Inches(1.0)
    fig_n = tab_n = sec_n = sub_n = 0
    roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII",
             "XIX", "XX"]
    started_cols = False
    refs: list[str] = []
    decl = None

    def ensure_cols():
        nonlocal started_cols
        if not started_cols:
            new = doc.add_section(WD_SECTION.CONTINUOUS)
            _columns(new, 2)
            started_cols = True

    for b in blocks:
        kind = b[0]
        if kind == "title":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(b[1])
            r.font.size = Pt(22)
        elif kind == "authors":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            autores = b[1]
            if len(autores) > 1 and len({a for _, a in autores}) == 1:
                # misma afiliacion: nombres de 3 en 3 y la afiliacion una sola vez
                for i in range(0, len(autores), 3):
                    r = p.add_run(",  ".join(n for n, _ in autores[i:i + 3]) + "\n")
                    r.font.size = Pt(11)
                r2 = p.add_run(autores[0][1].replace(r"\\", "\n") + "\n")
                r2.italic = True
                r2.font.size = Pt(9)
            else:
                for name, affil in autores:
                    r = p.add_run(name + "\n")
                    r.font.size = Pt(11)
                    r2 = p.add_run(affil.replace(r"\\", "\n") + "\n")
                    r2.italic = True
                    r2.font.size = Pt(9)
        elif kind == "abstract":
            ensure_cols()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            r = p.add_run(("Resumen—" if lang == "es" else "Abstract—"))
            r.bold, r.italic = True, True
            r.font.size = Pt(9)
            _runs(p, b[1], 9)
            for run in p.runs[1:]:
                run.bold = True
        elif kind == "keywords":
            p = doc.add_paragraph()
            r = p.add_run(("Palabras clave—" if lang == "es" else "Index Terms—"))
            r.bold, r.italic = True, True
            r.font.size = Pt(9)
            _runs(p, b[1], 9)
        elif kind == "h1":
            ensure_cols()
            sub_n = 0
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            label = b[1] if b[1].lower().startswith(("referenc", "apéndice")) else f"{roman[sec_n]}. {b[1]}"
            if not b[1].lower().startswith("referenc"):
                sec_n += 1
            r = p.add_run(label.upper())
            r.font.size = Pt(10)
        elif kind == "h2":
            sub_n += 1
            p = doc.add_paragraph()
            r = p.add_run(f"{chr(64 + sub_n)}. {b[1]}")
            r.italic = True
            r.font.size = Pt(10)
        elif kind == "p":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Inches(0.14)
            p.paragraph_format.space_after = Pt(2)
            _runs(p, b[1])
        elif kind == "eq":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(b[2])
            r.italic = True
        elif kind == "bullets":
            for x in b[1]:
                p = doc.add_paragraph(style="List Bullet")
                _runs(p, x)
        elif kind == "table":
            _, caption, header, rows, _label = b[:5]
            wide = len(b) > 5 and b[5]
            if wide:
                _columns(doc.add_section(WD_SECTION.CONTINUOUS), 1)
            tab_n += 1
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True   # el titulo de la tabla va pegado a la tabla
            r = p.add_run(f"TABLE {roman[tab_n - 1]}\n{caption.upper()}" if lang == "en"
                          else f"TABLA {roman[tab_n - 1]}\n{caption.upper()}")
            r.font.size = Pt(8)
            t = doc.add_table(rows=1, cols=len(header))
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for i, h in enumerate(header):
                cell = t.rows[0].cells[i]
                cell.text = ""
                run = cell.paragraphs[0].add_run(str(h))
                run.bold = True
                run.font.size = Pt(7.5)
            for row in rows:
                cells = t.add_row().cells
                for i, v in enumerate(row):
                    cells[i].text = ""
                    run = cells[i].paragraphs[0].add_run(plain_math(str(v)) if "$" in str(v) else str(v))
                    run.font.size = Pt(7.5)
            for ri, row in enumerate(t.rows):  # una fila no se parte entre páginas; el encabezado se repite si la tabla cruza página
                if not wide and ri < len(t.rows) - 1:  # tablas de una columna: las filas van juntas para no partir la tabla entre columnas
                    for cell in row.cells:
                        for par in cell.paragraphs:
                            par.paragraph_format.keep_with_next = True
                trPr = row._tr.get_or_add_trPr()
                trPr.append(OxmlElement("w:cantSplit"))
                if ri == 0:
                    trPr.append(OxmlElement("w:tblHeader"))
            widths = b[7] if len(b) > 7 and b[7] else None   # b[7]: anchos de columna en pulgadas (suman ≈ 7.2 si es ancha, ≈ 3.4 si no)
            if widths:
                t.autofit = False
                for row in t.rows:
                    for ci, cell in enumerate(row.cells):
                        cell.width = Inches(widths[ci])
            elif wide and len(header) > 4:  # primera columna (texto) más ancha: evita que los nombres se partan en varias líneas
                t.autofit = False
                first_w, total_w = 1.7, 7.2
                other_w = (total_w - first_w) / (len(header) - 1)
                for row in t.rows:
                    for ci, cell in enumerate(row.cells):
                        cell.width = Inches(first_w if ci == 0 else other_w)
            if wide:
                doc.add_paragraph().paragraph_format.space_after = Pt(2)
                _columns(doc.add_section(WD_SECTION.CONTINUOUS), 2)
        elif kind == "fig":
            _, fpath, caption, _label = b[:4]
            wide = len(b) > 4 and b[4]
            if wide:
                _columns(doc.add_section(WD_SECTION.CONTINUOUS), 1)
            fig_n += 1
            src = fig_dir / Path(fpath).name
            if src.exists():
                doc.add_picture(str(src), width=Inches(6.4 if wide else 3.4))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                doc.paragraphs[-1].paragraph_format.keep_with_next = True   # la figura y su pie no se separan
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if wide else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(f"Fig. {fig_n}. ")
            r.font.size = Pt(8)
            _runs(p, caption, 8)
            if wide:
                _columns(doc.add_section(WD_SECTION.CONTINUOUS), 2)
        elif kind == "refs":
            refs = b[1]
        elif kind == "decl":
            decl = (b[1], b[2])
    if refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run("REFERENCIAS" if lang == "es" else "REFERENCES").font.size = Pt(10)
        for i, ref in enumerate(refs, start=1):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.first_line_indent = Inches(-0.25)
            _runs(p, f"[{i}] {ref}", 8)
    if decl:  # apartado final (despues de las referencias)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.keep_with_next = True   # que el titulo no quede solo al final de una pagina
        p.add_run(decl[0].upper()).font.size = Pt(10)
        for par in decl[1]:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_after = Pt(2)
            _runs(p, par, 9)
    doc.core_properties.title = next((b[1] for b in blocks if b[0] == "title"), "")
    doc.core_properties.author = ", ".join(n for b in blocks if b[0] == "authors" for n, _ in b[1])  # si no, el PDF dice "python-docx"
    doc.core_properties.comments = ""  # quita el "generated by python-docx" de la plantilla
    doc.save(path)
