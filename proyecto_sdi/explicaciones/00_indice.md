# Explicaciones y justificaciones (modelo (P') de la 2.ª entrega)

Cada etapa del visor (`app.py`) tiene aquí su justificación matemática, la sección de tu informe en que se
apoya y la prueba numérica que la verifica (`pruebas/`). El archivo de la 1.ª entrega quedó en
`archivo_1a_entrega/` solo como referencia: **su modelo (pendiente, energía, separación) ya no se usa**.

**Caso principal de la 3.ª entrega:** $R=300$ m y $\Omega$ poligonal ($K=4$), datos sintéticos. Con $R\gtrsim390$ m y $\Omega$ = cuadro el
análisis de multiplicadores de R3 queda vacío (`02_*` §4, `04_*` §2).

| Etapa | Archivo | Informe (2.ª entrega) | Pruebas |
|---|---|---|---|
| 1 Terreno, 2 Riesgo, 3 Objetivo, 4 Restricciones | `01_modelo.md` | §1, §3, §4, §5 | `test_modelo.py` |
| 7 Resultados (KKT, 2.º orden, LICQ, δ_min) | `02_optimalidad_y_verificacion.md` | §6 | `test_sqp.py::TestVerificacion` |
| 5 Inicialización, 6 Optimización | `03_algoritmo_sqp.md` | §7 | `test_sqp.py::TestQP, TestSQP` |
| 7 Resultados (puntos interiores, GA), 9 Pareto en n | `05_puntos_interiores_ga_pareto.md` | §7.2.2, §7.4, §7.5 paso 8 | `test_complementario.py` |
| 7, 8, 9 Resultados, sensibilidad y límites | `04_resultados_y_limites.md` | §7.5 pasos 4-8 | `test_sqp.py::TestSeparacion` |

Ejecutar pruebas: `python -m unittest discover -s pruebas -v` (≈10 s, 31 pruebas).

## Convenciones del código
* Se minimiza $f=-F$ y las restricciones son $g_k(u)\le0$ (informe 6.1: $c_k=-g_k$, mismo multiplicador).
* Variables escaladas $u=(x-x_c)/\sigma_0$ (informe 5.3, cambio 6). Las funciones de `sdi/modelo.py` trabajan en $u$;
  los multiplicadores quedan en unidades de las restricciones escaladas.
* Numeración de N&W: la de la 2.ª edición, como en tu informe (ref. [15]); **hay que contrastarla con la edición del curso**.
