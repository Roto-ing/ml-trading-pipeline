# Este archivo: lista de integrantes del grupo; de aqui salen los autores y los nombres de los archivos de entrega.
# Integrantes del grupo.
# De aqui salen los autores del informe y los nombres de los archivos de entrega.
import unicodedata

# (nombre completo, primer nombre, primer apellido)
MEMBERS = [
    ("Jerónimo Avendaño Becerra", "Jerónimo", "Avendaño"),
    ("Alvaro Javier Avendaño Bernal", "Alvaro", "Avendaño"),
    ("Sharon Dayana Castiblanco Achury", "Sharon", "Castiblanco"),
    ("Cristian Camilo Chaparro Suárez", "Cristian", "Chaparro"),
    ("Laura Ximena Rubio Buitrago", "Laura", "Rubio"),
    ("Diego Alejandro Soler Soler", "Diego", "Soler"),
]

# Afiliacion que sale debajo de los nombres en el informe (\\ = salto de linea en LaTeX)
AFFIL = (r"Ingeniería de Datos e Inteligencia Artificial\\Universidad Santo Tomás, Colombia\\"
         r"Proyecto Integrador – IV semestre, 2026-2")

AUTHORS = [(full, AFFIL) for full, _, _ in MEMBERS]


# Declaracion de uso de IA (va al final de cada informe). Si el grupo uso otra herramienta, se agrega aqui.
AI_DECL = {
    "en": ["The group used artificial intelligence tools to support this project. Tool: Claude (Anthropic), used through Claude Code. "
           "Purposes: (i) help with structuring and drafting the report and the repository documentation; (ii) help with writing, debugging "
           "and refactoring the source code and the automated tests; (iii) generating the scripts that build the figures, the tables and this "
           "document from the results saved in reports/.",
           "The numerical results in this report are not written by the tool: they are computed by the programs in the repository and read "
           "from the files in reports/ when the document is generated. The group remains responsible for the quality, accuracy and "
           "authorship of all the material delivered."],
    "es": ["El grupo utilizó herramientas de inteligencia artificial como apoyo en este proyecto. Herramienta: Claude (Anthropic), usado a "
           "través de Claude Code. Propósitos: (i) apoyo en la estructuración y la redacción de borradores del informe y de la documentación "
           "del repositorio; (ii) apoyo en la escritura, la depuración y la refactorización del código fuente y de las pruebas automáticas; "
           "(iii) generación de los scripts que arman las figuras, las tablas y este documento a partir de los resultados guardados en "
           "reports/.",
           "Los resultados numéricos de este informe no los escribe la herramienta: los calculan los programas del repositorio y se leen de "
           "los archivos de reports/ al generar el documento. El grupo sigue siendo responsable de la calidad, la veracidad y la autoría de "
           "todo el material entregado."],
}


def _sin_tildes(texto: str) -> str:
    # "Jerónimo" -> "Jeronimo", "Avendaño" -> "Avendano"
    base = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in base if not unicodedata.combining(c))


def delivery_stem() -> str:
    # PrimerNombrePrimerApellido de cada integrante, separados por guion bajo
    return "_".join(_sin_tildes(nombre) + _sin_tildes(apellido) for _, nombre, apellido in MEMBERS)


def pdf_name() -> str:
    return delivery_stem() + "_informe.pdf"


def zip_name() -> str:
    return delivery_stem() + "_codigo.zip"


if __name__ == "__main__":
    print(pdf_name())
    print(zip_name())
