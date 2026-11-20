# Preparación de la sustentación: preguntas tipo Saber Pro (R9)

Banco de práctica con una pregunta por asignatura y la justificación de la respuesta. Usa el contexto real del proyecto.

---

## Redes e Infraestructura

**Contexto.** La LAN de procesamiento debe alojar 50 hosts (Spark + nodos multiprocessing) dentro de
`172.16.0.0/23`, después de asignar la LAN de analistas (100 hosts) en `172.16.0.0/25`.

**Pregunta.** ¿Qué subred VLSM corresponde a la LAN de procesamiento si se asigna en orden de mayor a menor?

- A. 172.16.0.128/25
- **B. 172.16.0.128/26**
- C. 172.16.0.64/26
- D. 172.16.1.0/26

**Justificación.** 50 + 2 = 52 ≤ 64 = 2⁶, así que bastan 6 bits de host (/26). El primer bloque libre alineado a
64 después de 172.16.0.0/25 empieza en .128. A (/25) desperdicia 76 direcciones. C se solapa con la LAN de
analistas. D no es el siguiente bloque contiguo.

**Pregunta de seguimiento (OSPF).** Con `auto-cost reference-bandwidth 10000`, ¿por qué el tráfico R1→R3 va por R2
y no por el serial directo? Porque el costo GigE+GigE = 10 + 10 = 20 es menor que el costo serial (10000/1,544 ≈ 6476).
OSPF elige la ruta de menor costo acumulado, no la de menos saltos.

---

## Computación Paralela y Distribuida

**Contexto.** El walk-forward con 12 tareas tarda `T₁` en serie. Con `n` workers se mide `Tₙ` (ver
`reports/.../performance/scaling.csv`).

**Pregunta.** Si con 8 workers el speedup medido es 4, ¿qué afirmación es correcta?

- A. La eficiencia es 2 y el sistema escala superlinealmente.
- **B. La eficiencia es 0,5 y la métrica de Karp–Flatt es ≈ 0,143.**
- C. La fracción serial de Amdahl es 0,5, así que el speedup máximo es 4.
- D. La eficiencia es 0,5 y añadir workers siempre duplica el speedup.

**Justificación.** E = S/n = 4/8 = 0,5. Karp–Flatt: e = (1/S − 1/n)/(1 − 1/n) = (0,25 − 0,125)/0,875 ≈ 0,143. Con
f ≈ 0,143, Amdahl acota el speedup en 1/f ≈ 7, no en 4. En este proyecto además pesan el desbalance de carga
(pocas tareas largas) y la granularidad: por eso se aplica planificación LPT (las tareas largas primero).

**Pregunta de seguimiento (Spark).** ¿Por qué el job de Spark usa `Window.partitionBy("path_id")` y `lead()` en
lugar de una UDF de Python? Porque se ejecuta 100 % en la JVM con Catalyst y Tungsten, sin serializar filas entre
Python y la JVM. Cada escenario es una partición lógica independiente, lo que vuelve el trabajo paralelizable entre
executors.

---

## Analítica y Visualización de Datos

**Contexto.** El diagrama de confiabilidad muestra que las probabilidades brutas del ensamble están por encima de
la frecuencia observada de TP. Tras la calibración B-Spline monótona, la curva queda sobre la diagonal.

**Pregunta.** ¿Qué visualización y qué métrica comunican mejor al comité de riesgo que la calibración mejoró sin
cambiar el orden de las señales?

- A. Un gráfico de torta con la proporción de TP/SL y la exactitud (accuracy).
- **B. Un diagrama de confiabilidad (bruta vs calibrada contra la diagonal) acompañado del Brier Score y el AUC sin cambios.**
- C. Un histograma de retornos y el Sharpe ratio.
- D. Un mapa de calor de correlaciones y el R².

**Justificación.** El diagrama de confiabilidad compara la probabilidad predicha con la frecuencia observada. El
Brier (regla de puntuación propia) cuantifica la mejora de calibración. Como la transformación es monótona (PAV), el
ranking y el AUC no cambian. Esto demuestra que se corrigió la *escala* y no se "inventó" poder predictivo.
La exactitud es engañosa con clases desbalanceadas (≈ 28 % positivos).

---

## Preguntas abiertas esperables del jurado

1. *¿Por qué el Sharpe del artículo anterior (3,32) no se reproduce?* Había dos problemas de simulación: backtest sobre
   filas-evento y anualización M15 aplicada a datos H1. Además, la evidencia walk-forward con embargo es más exigente
   que un único split.
2. *¿Qué garantiza que no hay data leakage?* Ver `docs/ARQUITECTURA.md` §3 y los tests asociados.
3. *¿Qué pasa si cae el enlace R1–R2?* OSPF reconverge por el serial R1–R3 (prueba en la guía de Packet Tracer, §4.1).
4. *¿Por qué abstenerse es un resultado válido?* Si VAL no valida un edge neto de costos, operar destruye capital en
   expectativa (ODS 8.10: protección del inversionista minorista).
