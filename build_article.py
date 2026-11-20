from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path

OUT = Path(r"C:\Users\USUARIO\OneDrive\Desktop\ml_trading_pipeline\Articulo_Pipeline_Trading_Algoritmico.docx")

def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), fill)
    tc_pr.append(shd)

def set_cell_margins(cell, top=100, start=120, bottom=100, end=120):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcMar = tcPr.first_child_found_in('w:tcMar')
    if tcMar is None:
        tcMar = OxmlElement('w:tcMar')
        tcPr.append(tcMar)
    for m, val in [('top', top), ('start', start), ('bottom', bottom), ('end', end)]:
        node = tcMar.find(qn(f'w:{m}'))
        if node is None:
            node = OxmlElement(f'w:{m}')
            tcMar.append(node)
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')

def set_cell_borders(cell, color='D9D9D9'):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.first_child_found_in('w:tcBorders')
    if borders is None:
        borders = OxmlElement('w:tcBorders')
        tcPr.append(borders)
    for edge in ('top','left','bottom','right','insideH','insideV'):
        tag = qn(f'w:{edge}')
        el = borders.find(tag)
        if el is None:
            el = OxmlElement(f'w:{edge}')
            borders.append(el)
        el.set(qn('w:val'), 'single'); el.set(qn('w:sz'), '6'); el.set(qn('w:color'), color)

def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run('Página ')
    fld = OxmlElement('w:fldSimple')
    fld.set(qn('w:instr'), 'PAGE')
    paragraph._p.append(fld)
    run.font.size = Pt(9)

def add_body(doc, text, bold_start=None):
    p = doc.add_paragraph()
    p.style = doc.styles['Normal']
    p.paragraph_format.first_line_indent = Inches(0.28)
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_after = Pt(7)
    if bold_start and text.startswith(bold_start):
        r = p.add_run(bold_start); r.bold = True
        p.add_run(text[len(bold_start):])
    else:
        p.add_run(text)
    return p

def add_heading(doc, text, level=1):
    p = doc.add_paragraph(text, style=f'Heading {level}')
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(6)
    return p

doc = Document()
section = doc.sections[0]
section.top_margin = Inches(0.78); section.bottom_margin = Inches(0.75)
section.left_margin = Inches(0.85); section.right_margin = Inches(0.85)

normal = doc.styles['Normal']
normal.font.name = 'Times New Roman'; normal._element.rPr.rFonts.set(qn('w:ascii'), 'Times New Roman'); normal._element.rPr.rFonts.set(qn('w:hAnsi'), 'Times New Roman')
normal.font.size = Pt(11)
for style_name, size in [('Title', 16), ('Heading 1', 13), ('Heading 2', 11.5)]:
    s = doc.styles[style_name]; s.font.name = 'Times New Roman'; s._element.rPr.rFonts.set(qn('w:ascii'),'Times New Roman'); s._element.rPr.rFonts.set(qn('w:hAnsi'),'Times New Roman'); s.font.size = Pt(size); s.font.color.rgb = RGBColor(0,0,0)
    s.font.bold = True

footer = section.footer.paragraphs[0]
add_page_number(footer)

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(12)
r = p.add_run('Pipeline de trading algorítmico con aprendizaje automático y calibración probabilística no lineal para EUR USD')
r.bold = True; r.font.name = 'Times New Roman'; r._element.rPr.rFonts.set(qn('w:ascii'), 'Times New Roman'); r._element.rPr.rFonts.set(qn('w:hAnsi'), 'Times New Roman'); r.font.size = Pt(16)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.add_run('Diego Alejandro Soler Soler').bold = True
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.add_run('Universidad Santo Tomás Colombia\nPregrado en Ingeniería de Datos e Inteligencia Artificial')

add_heading(doc, 'Resumen', 1)
abstract = ('Esta investigación diseña y evalúa un pipeline de trading algorítmico para el par EUR USD en velas de quince minutos, orientado a transformar indicadores técnicos dispersos en decisiones reproducibles de entrada y abstención. El problema surge de la elevada participación minorista y de una práctica extendida en la que la lectura discrecional del gráfico, la presión emocional y una gestión de riesgo poco formal se superponen. Se adopta un enfoque cuantitativo no experimental, con evaluación temporal y arquitectura en cascada. La ingesta asíncrona desde MetaTrader 5 alimenta un proceso de ingeniería de variables compuesto por cuatro familias: momentum, volumen, tendencia y volatilidad. Las variables se depuran mediante disminución media de la precisión para atenuar redundancias. El etiquetado utiliza Triple Barrera con ATR de catorce periodos, una relación beneficio riesgo de 1.5 a 1 y barreras adaptadas a la volatilidad local. Luego se ajusta un Random Forest y sus probabilidades se recalibran con B Splines cúbicos mediante PrefitSplineCalibratorWrapper. La decisión final se restringe a probabilidades superiores al umbral financiero T igual a 0.3389. En una muestra fuera de tiempo de 920 velas consecutivas, la estrategia registró retorno acumulado de 5.13 %, PnL neto de USD 512.58, profit factor de 1.20, Sharpe de 3.32 y drawdown máximo de -5.78 %. Los resultados sugieren que filtrar señales de baja convicción es más útil que maximizar la frecuencia operativa, aunque no constituye evidencia de rentabilidad futura.')
add_body(doc, abstract).paragraph_format.first_line_indent = Inches(0)
p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(10)
r = p.add_run('Palabras clave: '); r.bold = True
p.add_run('trading algorítmico, aprendizaje automático, calibración probabilística, EUR USD, backtesting, gestión del riesgo.')

add_heading(doc, '1 Introducción', 1)
for t in [
'La expansión de las plataformas digitales ha reducido la distancia entre una persona interesada en los mercados y la posibilidad de abrir una operación. En Colombia, el incremento de la participación de personas naturales ilustra ese cambio. La información reportada para 2021 registró 544.891 inversionistas en el mercado público, luego de un crecimiento anual de 4.9 % (Salazar Sierra, 2022). Esta cifra no equivale a operadores de Forex ni permite inferir su experiencia; sí muestra un entorno de mayor acceso, exposición a contenidos financieros y toma de decisiones de inversión por parte del público minorista.',
'Ese acceso no resuelve la dificultad esencial. El operador minorista suele enfrentarse a series ruidosas, costos de transacción, cambios abruptos de volatilidad y una disponibilidad limitada de información para validar su método. La conducta también pesa. Acción Latina (2023) describe cómo el estrés y la presión por no perder una oportunidad alteran la ejecución incluso cuando existe una idea técnica inicial. En estas condiciones, los indicadores tradicionales pueden ser útiles como lenguaje descriptivo, pero no garantizan una regla de decisión consistente. Dos medias móviles o un oscilador no administran por sí solos la incertidumbre, el tamaño de la posición ni el momento de abstenerse.',
'El antecedente directo de esta propuesta fue el estudio exploratorio previo “Rentabilidad y estrategias de trading”, desarrollado en Tunja mediante encuestas y un grupo focal con voluntarios interesados en el trading. El diagnóstico empírico mostró una dependencia marcada de señales aisladas, entradas poco documentadas y dificultades para sostener una gestión del riesgo cuando el precio se movía en contra. La conclusión no fue reemplazar el criterio humano por una caja negra, sino construir un sistema lógico de confirmación que conserve trazabilidad y establezca cuándo no operar.',
'Bajo esta perspectiva, el propósito de la investigación consistió en diseñar y evaluar un pipeline de aprendizaje automático que clasifique oportunidades de trading con indicadores técnicos, respete el orden temporal de los datos y traduzca las probabilidades del modelo en una política de riesgo verificable. El par EUR USD se eligió por su profundidad y por la disponibilidad de datos de velas de quince minutos. No se plantea una promesa de rentabilidad; se examina un procedimiento para someter una hipótesis operativa a evidencia fuera de muestra.'
]: add_body(doc,t)

add_heading(doc, '2 Metodología y arquitectura experimental', 1)
add_heading(doc, '2.1 Enfoque y diseño', 2)
for t in [
'Se empleó un enfoque cuantitativo con diseño no experimental. Las observaciones corresponden a series históricas OHLCV del par EUR USD y el tratamiento analítico no modifica las condiciones del mercado. La validez se buscó mediante una separación temporal entre entrenamiento, validación y prueba, en lugar de una partición aleatoria que pudiera mezclar información futura con patrones pasados. Esta precaución responde a un problema frecuente en finanzas: una métrica predictiva atractiva puede surgir de filtraciones de información y no de una relación explotable (López de Prado, 2018).',
'La arquitectura se organizó en cascada: adquisición de datos, control de calidad, cálculo de variables, selección, etiquetado, entrenamiento, calibración, optimización del umbral y simulación financiera. Cada etapa recibe únicamente la información disponible al cierre de la barra correspondiente. Esta regla es modesta, pero decisiva: evita usar máximos, mínimos o indicadores que todavía no existían cuando se habría tomado la decisión.'
]: add_body(doc,t)
add_heading(doc, '2.2 Ingesta y construcción de variables', 2)
for t in [
'La ingesta se ejecuta de manera asíncrona a partir de la API de MetaTrader 5. El proceso espera el cierre estricto de cada vela M15 antes de solicitar y transformar el nuevo registro. Se conservan apertura, máximo, mínimo, cierre y volumen disponible, y se validan continuidad temporal, valores faltantes y orden cronológico. La asincronía no aumenta la capacidad predictiva; permite que la actualización no bloquee los componentes de monitoreo y reduce el riesgo de procesar una barra aún incompleta.',
'La ingeniería de variables se estructuró en cuatro familias operativas. Momentum incluye retornos y osciladores en ventanas múltiples, con el fin de representar aceleración o agotamiento del precio. Volumen incorpora medidas del flujo relativo y confirmaciones derivadas del volumen reportado por el bróker, interpretado con prudencia por tratarse de volumen de ticks. Tendencia reúne medias móviles, pendientes, cruces y distancias entre precio y referencias dinámicas. Volatilidad integra ATR, amplitud de bandas y dispersión de retornos. No se asumió que más indicadores fueran mejores. La selección por Mean Decrease Accuracy MDA evalúa cuánto cae el desempeño de validación al permutar una variable y permite descartar rasgos redundantes o de aporte marginal.',
'El objetivo se definió con el esquema Triple Barrera. Para cada instante candidato se fijó una barrera superior de toma de ganancias equivalente a 1.5 ATR 14 y una barrera inferior de pérdida equivalente a 1.0 ATR 14; la primera barrera alcanzada determina la etiqueta. Así se obtuvo una relación beneficio riesgo de 1.5 a 1, adaptada a la volatilidad local. La tercera barrera corresponde al horizonte temporal de observación y evita que una posición hipotética permanezca abierta indefinidamente. Este etiquetado vincula la tarea de clasificación con una consecuencia financiera explícita, en contraste con predecir sin contexto el signo de la siguiente vela.'
]: add_body(doc,t)
add_heading(doc, '2.3 Modelado, calibración y umbral', 2)
for t in [
'El clasificador base fue Random Forest. Su uso responde a la capacidad de modelar relaciones no lineales e interacciones entre indicadores sin exigir una forma funcional única (Breiman, 2001). Se entrenó con la muestra histórica definida y se validó respetando la secuencia temporal. El modelo entrega una probabilidad bruta de que la barrera de beneficio se alcance antes que la barrera de pérdida, pero una probabilidad emitida por un clasificador no siempre está calibrada. En mercados con clases desbalanceadas o señales débiles, es común que las probabilidades se concentren alrededor de la tasa base.',
'Para corregir esta limitación se incorporó PrefitSplineCalibratorWrapper. El envoltorio recibe el modelo ya ajustado y aprende, sobre la muestra de validación, una transformación no lineal de sus probabilidades mediante B Splines cúbicos. En vez de suponer una corrección monótona simple, el calibrador puede representar curvaturas locales entre la confianza estimada y la frecuencia observada de acierto. La calibración se separó del entrenamiento del bosque para reducir el optimismo de evaluar una transformación con los mismos datos que la ajustaron. Su calidad puede controlarse con medidas como Brier Score, que cuantifica el error cuadrático de las probabilidades (Brier, 1950).',
'La probabilidad calibrada no activa una orden de manera automática. Se optimizó un umbral de alta convicción a partir de percentiles financieros de la validación y se seleccionó T = 0.3389. Por encima de ese valor se habilita una señal; por debajo se registra abstención. El criterio no pretende identificar todas las oportunidades, sino conservar aquellas cuya evidencia relativa sostiene la política de riesgo. La estrategia se ejecuta al cierre de la barra y su simulación incorpora la lógica de barreras, de modo que la señal y la gestión de salida permanezcan conectadas.'
]: add_body(doc,t)

add_heading(doc, '3 Resultados y discusión', 1)
for t in [
'La evaluación final se realizó sobre 920 velas consecutivas reservadas como muestra fuera de tiempo. Esta prueba es relevante porque enfrenta al sistema con datos posteriores a las fases de construcción, selección y calibración. El retorno acumulado fue de 5.13 % y el PnL neto alcanzó USD 512.58 en la configuración reportada. El profit factor de 1.20 indica que los beneficios brutos superaron a las pérdidas brutas, aunque el margen es moderado y no permite presentar el resultado como una ventaja definitiva.',
'La Tabla 1 condensa los indicadores de rendimiento. El Sharpe de 3.32 sugiere una relación favorable entre retorno y variabilidad dentro de la ventana analizada; sin embargo, su lectura requiere prudencia porque la anualización y el tamaño de la muestra influyen de forma importante. El drawdown máximo de -5.78 % representa la contracción más intensa de la curva de capital desde un máximo previo. Es una métrica más cercana a la experiencia del operador que el retorno aislado: una estrategia que gana, pero exige tolerar pérdidas incompatibles con el capital disponible, no es operacionalmente viable.',
]: add_body(doc,t)

p = doc.add_paragraph('Tabla 1. Desempeño fuera de muestra del pipeline en EUR USD M15')
p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.runs[0].italic = True; p.paragraph_format.space_before = Pt(5); p.paragraph_format.space_after = Pt(5)
table = doc.add_table(rows=1, cols=2); table.alignment = WD_TABLE_ALIGNMENT.CENTER; table.style = 'Table Grid'
table.autofit = False
headers = ['Indicador', 'Resultado']
for i, h in enumerate(headers):
    cell=table.rows[0].cells[i]; cell.width=Inches(3.15); cell.text=h; set_cell_shading(cell,'1F4E78'); set_cell_margins(cell); set_cell_borders(cell)
    cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for run in cell.paragraphs[0].runs: run.font.bold=True; run.font.color.rgb=RGBColor(255,255,255)
    cell.paragraphs[0].alignment=WD_ALIGN_PARAGRAPH.CENTER
for row_i, (a,b) in enumerate([('Muestra de prueba', '920 velas consecutivas'),('Retorno acumulado', '5.13 %'),('PnL neto', 'USD 512.58'),('Profit factor', '1.20'),('Tasa de aciertos', 'No especificada en el insumo'),('Ratio de Sharpe', '3.32'),('Drawdown máximo', '-5.78 %'),('Umbral de decisión', 'T = 0.3389')]):
    cells=table.add_row().cells
    for idx, val in enumerate((a,b)):
        cells[idx].width=Inches(3.15); cells[idx].text=val; set_cell_margins(cells[idx]); set_cell_borders(cells[idx]); cells[idx].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
        if row_i % 2 == 1: set_cell_shading(cells[idx],'EAF2F8')
        cells[idx].paragraphs[0].alignment=WD_ALIGN_PARAGRAPH.LEFT if idx==0 else WD_ALIGN_PARAGRAPH.CENTER

for t in [
'La tasa de aciertos no se consignó en el resumen ni en los artefactos disponibles; por esa razón no se estimó retrospectivamente para completar la tabla. Esta ausencia importa. La tasa de acierto debe interpretarse junto con la magnitud media de ganancias y pérdidas, los costos y la frecuencia de operaciones; por sí sola puede ocultar un perfil negativo. La relación de barreras 1.5 a 1 permite que una tasa de acierto moderada sea compatible con una expectativa positiva, siempre que el control de costos y la ejecución real conserven esa asimetría.',
'El rasgo central de los resultados no es la cantidad de señales, sino el efecto de la abstención. Filtrar probabilidades por debajo de T reduce la exposición a estados en los que el modelo tiene poca evidencia relativa. Eso puede disminuir el número de entradas y, con él, la ilusión de actividad constante. También limita la acumulación de decisiones marginales, que suele deteriorar el desempeño cuando las comisiones, el spread y los falsos positivos se agregan. A diferencia de un sistema que opera ante cada cruce de indicador, el pipeline utiliza la probabilidad calibrada como una condición de calidad.',
'No obstante, el filtrado no elimina el sobreajuste. La configuración todavía puede estar influida por el régimen de mercado de la muestra, por los parámetros de ATR y por el proceso de selección de características. El desempeño fuera de tiempo de 920 velas es una evidencia inicial, no una validación definitiva. Antes de llevarlo a capital real sería necesario repetir la evaluación en períodos con distinta volatilidad, incorporar spreads y deslizamientos representativos, y contrastar la curva con referencias simples, por ejemplo comprar y mantener o reglas técnicas sin aprendizaje automático.'
]: add_body(doc,t)

add_heading(doc, '4 Conclusiones', 1)
for t in [
'El estudio demuestra la viabilidad técnica de articular datos de mercado, ingeniería de variables, etiquetado dependiente de volatilidad, clasificación y gestión del riesgo en un único flujo reproducible. El aporte práctico no se limita a usar Random Forest. Se concreta en la disciplina de separar tiempos, calibrar probabilidades y permitir que el sistema se abstenga cuando la convicción es insuficiente. Para un contexto de operadores minoristas, esa abstención tiene valor: convierte una intuición técnica en una decisión auditable.',
'La calibración no lineal con B Splines aporta una capa que los modelos tradicionales de señales estáticas no ofrecen. Un indicador convencional suele producir una condición binaria o un valor sin interpretación probabilística directa. El calibrador busca que la salida del clasificador sea más coherente con la frecuencia observada de éxito y, por tanto, más útil para fijar un umbral financiero. La evidencia obtenida, con retorno de 5.13 %, Sharpe de 3.32 y drawdown máximo de -5.78 % en la muestra reservada, respalda la hipótesis de que una política selectiva puede mejorar la relación entre oportunidad y riesgo dentro del período analizado.',
'La principal limitación es la dependencia de una ventana, un activo y una parametrización concreta. Los resultados no deben extrapolarse a otros pares, horizontes ni condiciones de liquidez sin nuevas pruebas. Como líneas futuras se propone implementar MLOps para versionar datos, modelos y métricas; ejecutar reentrenamiento Walk Forward con criterios de deriva y Brier Score; extender el análisis a un universo multiactivo; comparar Gradient Boosting y modelos probabilísticos alternativos; y desplegar monitoreo de ejecución con alertas para fallas de conexión, barreras alcanzadas y cambios de desempeño. El siguiente avance no consiste necesariamente en hacer más operaciones. Consiste en medir mejor cuándo una regla deja de ser confiable.'
]: add_body(doc,t)

add_heading(doc, 'Referencias', 1)
refs = [
'Acción Latina. (2023, 26 de abril). Control de las emociones en el trading. https://accionlatina.com/control-de-las-emociones-en-el-trading/',
'Bolsa de Valores de Colombia. (2025). Comportamiento retail. https://media.graphassets.com/a5Ofzg0XRHa34NZeF3B8',
'Breiman, L. (2001). Random forests. Machine Learning, 45, 5-32. https://doi.org/10.1023/A:1010933404324',
'Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. Monthly Weather Review, 78(1), 1-3. https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2',
'Graham, B. (2003). The intelligent investor: The definitive book on value investing (Rev. ed.). HarperBusiness.',
'López de Prado, M. (2018). Advances in financial machine learning. John Wiley & Sons.',
'MetaQuotes. (s. f.). MetaTrader 5 Python integration. https://www.mql5.com/en/docs/python_metatrader5',
'Salazar Sierra, C. (2022, 6 de abril). Accionistas en la bolsa aumentaron 4,9% en 2021, un máximo de los últimos 10 años. La República. https://www.larepublica.co/finanzas/accionistas-en-la-bolsa-aumentaron-4-9-en-2021-un-maximo-de-los-ultimos-10-anos-3338676',
'Sharpe, W. F. (1966). Mutual fund performance. The Journal of Business, 39(1), 119-138. https://doi.org/10.1086/294846',
'Wilder, J. W. (1978). New concepts in technical trading systems. Trend Research.'
]
for ref in refs:
    p=doc.add_paragraph(ref); p.paragraph_format.left_indent=Inches(0.3); p.paragraph_format.first_line_indent=Inches(-0.3); p.paragraph_format.line_spacing=1.0; p.paragraph_format.space_after=Pt(2)
    for run in p.runs: run.font.size = Pt(10)

core = doc.core_properties; core.author='Diego Alejandro Soler Soler'; core.title='Pipeline de trading algorítmico con aprendizaje automático y calibración probabilística no lineal para EUR USD'; core.subject='Artículo académico'; core.comments=''
doc.save(OUT)
print(OUT)
