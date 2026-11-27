# Este archivo: arma la carpeta de entrega: el PDF del informe y el .zip del codigo con los nombres pedidos.
#
# Uso (desde la raiz del proyecto):
#     python scripts/package_delivery.py
#
# Antes hay que tener hechos los PDF del informe final (scripts/build_ieee_paper_final.py y scripts/export_paper_pdf.ps1).
# El informe sale en un solo PDF con la version en ingles y luego la version en espanol. Salen dos archivos en entrega/:
#     <Nombres>_informe.pdf   y   <Nombres>_codigo.zip
import os
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import team  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "entrega"
# (pdf, marcador que se ve en el indice del PDF)
INFORMES = [(ROOT / "docs" / "ieee" / "final_en.pdf", "English version"),
            (ROOT / "docs" / "ieee" / "final_es.pdf", "Versión en español")]

# Carpetas que no van en el zip (entornos, cache, claves y datos pesados que se vuelven a generar con los comandos del README)
CARPETAS_FUERA = {".git", ".claude", "venv", ".venv", "__pycache__", ".pytest_cache", ".ipynb_checkpoints",
                  "runtime", "entrega", "qa_article", "qa_article2", "node_modules"}
RUTAS_FUERA = {"data/processed/alpha", "data/processed/scenarios", "data/processed/real_panel"}


def va_fuera(rel: str, es_dir: bool) -> bool:
    nombre = rel.rsplit("/", 1)[-1]
    if es_dir:
        return nombre in CARPETAS_FUERA or rel in RUTAS_FUERA or nombre.endswith(".egg-info")
    # archivos: nunca se sube un .env con claves (el .env.example si), ni .pyc ni logs
    if nombre == ".env" or (nombre.startswith(".env.") and nombre != ".env.example"):
        return True
    return nombre.endswith((".pyc", ".log", ".aux", ".out")) or nombre == "desktop.ini"


def armar_zip(destino: Path) -> int:
    raiz_zip = team.delivery_stem() + "_codigo"   # carpeta que se ve al abrir el zip
    n = 0
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for carpeta, subdirs, archivos in os.walk(ROOT):
            rel_dir = Path(carpeta).relative_to(ROOT).as_posix()
            rel_dir = "" if rel_dir == "." else rel_dir
            subdirs[:] = sorted(d for d in subdirs if not va_fuera(f"{rel_dir}/{d}".lstrip("/"), True))
            for f in sorted(archivos):
                rel = f"{rel_dir}/{f}".lstrip("/")
                if va_fuera(rel, False):
                    continue
                z.write(Path(carpeta) / f, f"{raiz_zip}/{rel}")
                n += 1
    return n


def unir_pdf(destino: Path) -> int:
    # junta los PDF de INFORMES en uno solo y devuelve el total de paginas
    import pymupdf

    out = pymupdf.open()
    toc = []
    for ruta, marcador in INFORMES:
        doc = pymupdf.open(ruta)
        toc.append([1, marcador, out.page_count + 1])
        out.insert_pdf(doc)
        doc.close()
    out.set_toc(toc)
    out.set_metadata({"title": "Informe final – Proyecto Integrador / Final report – Integrative Project",
                      "author": ", ".join(full for full, _, _ in team.MEMBERS)})
    out.save(destino, garbage=3, deflate=True)
    n = out.page_count
    out.close()
    return n


def main() -> int:
    faltan = [str(r) for r, _ in INFORMES if not r.exists()]
    if faltan:
        print("Faltan", faltan, "- genera los PDF primero (scripts/build_ieee_paper_final.py y scripts/export_paper_pdf.ps1)")
        return 1
    OUT.mkdir(exist_ok=True)
    pdf = OUT / team.pdf_name()
    paginas = unir_pdf(pdf)
    zpath = OUT / team.zip_name()
    if zpath.exists():
        zpath.unlink()
    n = armar_zip(zpath)
    print(f"{pdf.name}  ({pdf.stat().st_size / 2**20:.1f} MB, {paginas} paginas)")
    print(f"{zpath.name}  ({zpath.stat().st_size / 2**20:.1f} MB, {n} archivos)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
