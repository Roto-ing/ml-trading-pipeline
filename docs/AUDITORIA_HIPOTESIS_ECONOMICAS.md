# Hipótesis económicas pre-registradas (descubrimiento → confirmación)

> Generado por `python -m ml_trading_pipeline.hypotheses` (corrida `20261108T060711Z`, hash de la cuadrícula `0b2c0a26091f665a` escrito **antes** de calcular). Descubrimiento: 2022-11-02 02:45:00+00:00 → 2024-06-10 12:00:00+00:00; confirmación: 2024-06-10 16:45:00+00:00 → 2026-01-20 06:45:00+00:00. Holdout sellado: 0 filas leídas.

## 1. Resultado global

* 25 variantes × 2 barreras = 50 experimentos.
* Candidatas por descubrimiento (≥ 100 operaciones, expectativa > 0 a ×1 y ×1.5 y límite inferior 95 % > 0): **0**.
* De ellas, con expectativa > 0 en la confirmación: **0**.

## 2. Hipótesis y justificación

* **H1_apertura_sesion** — Liquidez e información nueva al abrir Londres/Nueva York: la dirección de la primera hora puede continuar (flujo institucional) o revertir (barrido de stops).
* **H2_expansion_rango** — Una expansión anómala del rango de una vela suele ser un exceso de liquidez de corto plazo: reversión (o continuación si es información).
* **H3_ruptura_rango_asiatico** — El rango asiático acumula órdenes: su ruptura en Londres puede continuar (breakout) o fallar (falsa ruptura).
* **H4_EURUSD_vs_DXY** — EUR/USD y DXY son casi la misma apuesta: una desviación del retorno de EUR respecto al implícito por DXY debería converger (o el líder arrastra).
* **C1_control_filtro_costes** — CONTROL: entradas aleatorias con el mejor filtro de coste (stop ≥ 10 pips, solape NY). Si fuese rentable, el filtro y no una señal crearía el 'edge'.

## 3. Todas las variantes (se reportan todas; ninguna se omite por su resultado)

| experiment_id | signals | disc_n | disc_mean_r | disc_mean_r_x1_5 | disc_ci_lo | candidate_by_discovery | conf_n | conf_mean_r | conf_mean_r_x1_5 | conf_ci_lo | conf_ci_hi | conf_pf | conf_positive_folds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1_random_stop10_overlap|h16_tp2_sl2 | 49 | 20 | -0.162 | -0.187 | -0.495 | False | 20 | 0.112 | 0.0889 | -0.344 | 0.569 | 1.27 | 1 |
| C1_random_stop10_overlap|h8_tp1.5_sl1 | 49 | 21 | -0.343 | -0.39 | -0.85 | False | 21 | -0.196 | -0.242 | -0.492 | 0.099 | 0.708 | 0 |
| H1_london_L2_cont|h16_tp2_sl2 | 828 | 185 | -0.191 | -0.245 | -0.288 | False | 205 | -0.135 | -0.209 | -0.251 | -0.0234 | 0.749 | 0 |
| H1_london_L2_cont|h8_tp1.5_sl1 | 828 | 185 | -0.266 | -0.402 | -0.415 | False | 205 | -0.297 | -0.429 | -0.421 | -0.163 | 0.606 | 0 |
| H1_london_L2_fade|h16_tp2_sl2 | 828 | 185 | -0.0544 | -0.116 | -0.149 | False | 205 | -0.111 | -0.189 | -0.219 | -0.00693 | 0.787 | 1 |
| H1_london_L2_fade|h8_tp1.5_sl1 | 828 | 185 | -0.301 | -0.435 | -0.438 | False | 205 | -0.232 | -0.348 | -0.363 | -0.103 | 0.678 | 0 |
| H1_london_L4_cont|h16_tp2_sl2 | 828 | 234 | -0.0591 | -0.136 | -0.195 | False | 240 | -0.116 | -0.181 | -0.246 | -0.00622 | 0.779 | 0 |
| H1_london_L4_cont|h8_tp1.5_sl1 | 828 | 234 | -0.25 | -0.371 | -0.381 | False | 240 | -0.154 | -0.29 | -0.298 | -0.0164 | 0.774 | 0 |
| H1_london_L4_fade|h16_tp2_sl2 | 828 | 234 | -0.217 | -0.287 | -0.351 | False | 240 | -0.155 | -0.214 | -0.278 | -0.0219 | 0.715 | 0 |
| H1_london_L4_fade|h8_tp1.5_sl1 | 828 | 234 | -0.323 | -0.454 | -0.456 | False | 240 | -0.282 | -0.421 | -0.394 | -0.164 | 0.619 | 0 |
| H1_ny_L2_cont|h16_tp2_sl2 | 829 | 363 | -0.179 | -0.248 | -0.264 | False | 357 | -0.175 | -0.252 | -0.276 | -0.0745 | 0.7 | 0 |
| H1_ny_L2_cont|h8_tp1.5_sl1 | 829 | 363 | -0.312 | -0.423 | -0.419 | False | 357 | -0.268 | -0.388 | -0.365 | -0.163 | 0.64 | 0 |
| H1_ny_L2_fade|h16_tp2_sl2 | 829 | 363 | -0.18 | -0.235 | -0.281 | False | 357 | -0.13 | -0.189 | -0.214 | -0.0421 | 0.767 | 0 |
| H1_ny_L2_fade|h8_tp1.5_sl1 | 829 | 363 | -0.333 | -0.447 | -0.459 | False | 357 | -0.246 | -0.351 | -0.352 | -0.149 | 0.666 | 0 |
| H1_ny_L4_cont|h16_tp2_sl2 | 830 | 387 | -0.111 | -0.185 | -0.189 | False | 383 | -0.15 | -0.205 | -0.241 | -0.0528 | 0.733 | 0 |
| H1_ny_L4_cont|h8_tp1.5_sl1 | 830 | 387 | -0.174 | -0.295 | -0.273 | False | 383 | -0.323 | -0.424 | -0.442 | -0.19 | 0.58 | 0 |
| H1_ny_L4_fade|h16_tp2_sl2 | 830 | 387 | -0.145 | -0.207 | -0.226 | False | 383 | -0.141 | -0.198 | -0.242 | -0.0383 | 0.749 | 0 |
| H1_ny_L4_fade|h8_tp1.5_sl1 | 830 | 387 | -0.338 | -0.447 | -0.443 | False | 383 | -0.291 | -0.411 | -0.397 | -0.184 | 0.616 | 0 |
| H2_z2.5_cont|h16_tp2_sl2 | 2206 | 951 | -0.114 | -0.182 | -0.172 | False | 964 | -0.157 | -0.214 | -0.224 | -0.09 | 0.719 | 0 |
| H2_z2.5_cont|h8_tp1.5_sl1 | 2206 | 1015 | -0.298 | -0.413 | -0.375 | False | 1061 | -0.321 | -0.434 | -0.403 | -0.242 | 0.581 | 0 |
| H2_z2.5_fade|h16_tp2_sl2 | 2206 | 955 | -0.161 | -0.217 | -0.224 | False | 968 | -0.0969 | -0.149 | -0.153 | -0.0378 | 0.815 | 0 |
| H2_z2.5_fade|h8_tp1.5_sl1 | 2206 | 1016 | -0.23 | -0.347 | -0.3 | False | 1066 | -0.168 | -0.286 | -0.257 | -0.0736 | 0.757 | 0 |
| H2_z3.5_cont|h16_tp2_sl2 | 986 | 462 | -0.18 | -0.241 | -0.256 | False | 476 | -0.0891 | -0.146 | -0.196 | 0.0109 | 0.829 | 1 |
| H2_z3.5_cont|h8_tp1.5_sl1 | 986 | 464 | -0.358 | -0.466 | -0.471 | False | 480 | -0.29 | -0.397 | -0.411 | -0.166 | 0.616 | 0 |
| H2_z3.5_fade|h16_tp2_sl2 | 986 | 462 | -0.105 | -0.158 | -0.178 | False | 474 | -0.161 | -0.205 | -0.258 | -0.0707 | 0.713 | 0 |
| H2_z3.5_fade|h8_tp1.5_sl1 | 986 | 464 | -0.189 | -0.303 | -0.278 | False | 480 | -0.217 | -0.348 | -0.36 | -0.0612 | 0.696 | 1 |
| H3_min0_cont|h16_tp2_sl2 | 731 | 181 | -0.0624 | -0.136 | -0.194 | False | 186 | -0.238 | -0.299 | -0.375 | -0.101 | 0.607 | 0 |
| H3_min0_cont|h8_tp1.5_sl1 | 731 | 181 | -0.339 | -0.482 | -0.463 | False | 186 | -0.327 | -0.467 | -0.489 | -0.176 | 0.576 | 0 |
| H3_min0_fade|h16_tp2_sl2 | 731 | 181 | -0.208 | -0.259 | -0.348 | False | 186 | -0.00646 | -0.0835 | -0.13 | 0.13 | 0.986 | 1 |
| H3_min0_fade|h8_tp1.5_sl1 | 731 | 181 | -0.274 | -0.404 | -0.451 | False | 186 | -0.221 | -0.365 | -0.368 | -0.0718 | 0.69 | 1 |
| H3_min12_cont|h16_tp2_sl2 | 687 | 175 | -0.0481 | -0.122 | -0.18 | False | 182 | -0.24 | -0.29 | -0.376 | -0.0906 | 0.604 | 0 |
| H3_min12_cont|h8_tp1.5_sl1 | 687 | 175 | -0.32 | -0.464 | -0.459 | False | 182 | -0.333 | -0.473 | -0.487 | -0.174 | 0.569 | 0 |
| H3_min12_fade|h16_tp2_sl2 | 687 | 175 | -0.221 | -0.272 | -0.363 | False | 182 | -0.00343 | -0.0806 | -0.143 | 0.128 | 0.993 | 1 |
| H3_min12_fade|h8_tp1.5_sl1 | 687 | 175 | -0.282 | -0.411 | -0.461 | False | 182 | -0.211 | -0.355 | -0.359 | -0.063 | 0.701 | 1 |
| H4_k16_q0.95_cont|h16_tp2_sl2 | 3840 | 531 | -0.17 | -0.239 | -0.233 | False | 509 | -0.144 | -0.214 | -0.213 | -0.0704 | 0.723 | 1 |
| H4_k16_q0.95_cont|h8_tp1.5_sl1 | 3840 | 838 | -0.276 | -0.397 | -0.345 | False | 787 | -0.326 | -0.473 | -0.401 | -0.252 | 0.564 | 0 |
| H4_k16_q0.95_conv|h16_tp2_sl2 | 3840 | 542 | -0.0833 | -0.15 | -0.155 | False | 506 | -0.127 | -0.197 | -0.193 | -0.0504 | 0.751 | 1 |
| H4_k16_q0.95_conv|h8_tp1.5_sl1 | 3840 | 843 | -0.222 | -0.338 | -0.287 | False | 791 | -0.231 | -0.368 | -0.312 | -0.147 | 0.665 | 0 |
| H4_k16_q0.99_cont|h16_tp2_sl2 | 792 | 116 | -0.101 | -0.167 | -0.281 | False | 118 | -0.322 | -0.397 | -0.514 | -0.127 | 0.494 | 1 |
| H4_k16_q0.99_cont|h8_tp1.5_sl1 | 792 | 168 | -0.177 | -0.299 | -0.341 | False | 181 | -0.456 | -0.593 | -0.587 | -0.339 | 0.44 | 0 |
| H4_k16_q0.99_conv|h16_tp2_sl2 | 792 | 121 | -0.157 | -0.21 | -0.337 | False | 117 | 0.00508 | -0.105 | -0.183 | 0.195 | 1.01 | 2 |
| H4_k16_q0.99_conv|h8_tp1.5_sl1 | 792 | 176 | -0.349 | -0.461 | -0.545 | False | 175 | -0.117 | -0.249 | -0.284 | 0.0702 | 0.822 | 1 |
| H4_k4_q0.95_cont|h16_tp2_sl2 | 3969 | 825 | -0.139 | -0.202 | -0.204 | False | 810 | -0.172 | -0.25 | -0.241 | -0.109 | 0.673 | 0 |
| H4_k4_q0.95_cont|h8_tp1.5_sl1 | 3969 | 1109 | -0.254 | -0.374 | -0.315 | False | 1086 | -0.316 | -0.446 | -0.388 | -0.247 | 0.57 | 0 |
| H4_k4_q0.95_conv|h16_tp2_sl2 | 3969 | 825 | -0.148 | -0.199 | -0.225 | False | 814 | -0.0997 | -0.169 | -0.159 | -0.0385 | 0.795 | 1 |
| H4_k4_q0.95_conv|h8_tp1.5_sl1 | 3969 | 1091 | -0.263 | -0.392 | -0.338 | False | 1070 | -0.236 | -0.38 | -0.3 | -0.169 | 0.654 | 0 |
| H4_k4_q0.99_cont|h16_tp2_sl2 | 781 | 197 | -0.0774 | -0.16 | -0.183 | False | 201 | -0.103 | -0.167 | -0.209 | 0.00509 | 0.795 | 0 |
| H4_k4_q0.99_cont|h8_tp1.5_sl1 | 781 | 244 | -0.293 | -0.451 | -0.428 | False | 237 | -0.266 | -0.405 | -0.405 | -0.133 | 0.635 | 0 |
| H4_k4_q0.99_conv|h16_tp2_sl2 | 781 | 202 | -0.166 | -0.216 | -0.276 | False | 202 | -0.197 | -0.288 | -0.296 | -0.0863 | 0.645 | 0 |
| H4_k4_q0.99_conv|h8_tp1.5_sl1 | 781 | 250 | -0.26 | -0.387 | -0.396 | False | 232 | -0.233 | -0.397 | -0.36 | -0.0888 | 0.665 | 0 |


## 4. Las cinco mejores en confirmación (solo informativo: elegirlas por esto sería seleccionar con el test)

| experiment_id | conf_n | conf_mean_r | conf_ci_lo | conf_ci_hi | disc_mean_r | candidate_by_discovery |
|---|---|---|---|---|---|---|
| C1_random_stop10_overlap|h16_tp2_sl2 | 20 | 0.112 | -0.344 | 0.569 | -0.162 | False |
| H4_k16_q0.99_conv|h16_tp2_sl2 | 117 | 0.00508 | -0.183 | 0.195 | -0.157 | False |
| H3_min12_fade|h16_tp2_sl2 | 182 | -0.00343 | -0.143 | 0.128 | -0.221 | False |
| H3_min0_fade|h16_tp2_sl2 | 186 | -0.00646 | -0.13 | 0.13 | -0.208 | False |
| H2_z3.5_cont|h16_tp2_sl2 | 476 | -0.0891 | -0.196 | 0.0109 | -0.18 | False |


Con 50 experimentos, el mejor resultado esperado **por azar** es positivo: lo que cuenta es el Reality Check/SPA conjunto (ver `AUDITORIA_MULTIPLICIDAD.md`).

## 5. Hipótesis no ejecutables sin datos externos

* **H6_diferencial_tipos_Fed_BCE** — Diferencial de tipos Fed–BCE (nivel y cambio de expectativas). Falta: Serie de tipos/futuros con fecha de publicación (fuente y licencia a decidir).
* **H7_eventos_macro** — Reacción a publicaciones (NFP, IPC, BCE/Fed) frente a días sin evento. Falta: Calendario con `release_time` UTC, consenso, primera publicación, `available_at` y prueba de join as-of (backward).
* **H8_spread_liquidez_filtro_real** — Spread/liquidez observados como filtro de ejecución. Falta: Histórico de quotes bid/ask de una cuenta real (la demo Zero devuelve spread ≈ 0 salvo en el rollover).

No se ha descargado ni inventado ningún dato macro: hacerlo requiere fuente, licencia, `release_time` UTC, `available_at`, prueba de join backward y verificación de que no hay revisiones futuras (ver `macro.py`, listo para consumir el archivo).
