# Explicaciones y justificaciones: índice

Esta carpeta es la **sección de respaldo** del proyecto: cada etapa del entorno gráfico (`app.py`)
tiene aquí su justificación matemática, la referencia a *Numerical Optimization* (Nocedal & Wright,
2.ª ed., en adelante **N&W**) y la prueba numérica que la verifica (`pruebas/`).

## Mapa etapa → explicación → referencia → prueba

| Etapa del visor | Archivo | Referencia N&W | Pruebas (`pruebas/`) |
|---|---|---|---|
| 1 Terreno, 2 Riesgo | `01_terreno_y_riesgo.md` | cap. 2 (suavidad), §8.1 | `test_jacobiana_consistente`, `test_F_en_0_1_y_sigma_positivo` |
| 3 Objetivo F(x) | `02_objetivo_y_no_convexidad.md` | §2.1-2.3, cap. 8 | `test_gradiente_analitico_vs_diferencias_finitas`, `test_contraejemplo_no_concavidad`, `test_hessiana_de_un_termino_indefinida`, `test_simetria_por_permutacion` |
| 4 Restricciones | `03_restricciones_y_factibilidad.md` | cap. 12 (§12.1-12.4), Apéndice A | `test_conjunto_factible_no_convexo`, `test_region_factible_no_vacia_y_cabe_n`, `test_numero_de_restricciones` |
| 5 Inicialización, 6 Optimización | `04_algoritmo.md` | §3.1, §3.5, §16.7, §17.1, §17.3-17.4 | `test_armijo_descenso_monotono`, `test_penalizacion_reduce_violacion_al_subir_mu`, `test_proyeccion_respeta_cotas`, `test_inicio_infactible_es_corregido` |
| 7 Resultados | `05_verificacion_resultados_y_limites.md` | cap. 12 (KKT), cap. 18 (SQP) | `test_slsqp_factible_y_kkt` |

Ejecutar todas las pruebas: `python -m unittest discover -s pruebas -v` (≈3 s).

## Convenciones

* Se **minimiza** $f(x) = -F(x)$ porque N&W formula todo para minimización; las restricciones son
  $g_k(x) \le 0$ (N&W usa $c_i \ge 0$; basta cambiar el signo: $c = -g$).
* Variables de trabajo $u = x/\sigma_0$ (informe §10.7). Regla de la cadena: $\nabla_u f = \sigma_0 \nabla_x f$.
* Todas las $g_k$ se dividen por su escala natural (adimensionales) para que el penalizador pese igual a
  todas. Está en `sdi/modelo.py`, función `_por_sensor`.

## Aviso sobre las referencias

Los números de sección de N&W están citados de memoria de la 2.ª edición (2006) y **no se verificaron
contra el libro**: confirma la numeración en tu ejemplar antes de ponerla en la presentación. Los
resultados matemáticos citados (Armijo, KKT, convergencia de la penalización, etc.) son estándar.
Las referencias de literatura aplicada son las del informe (`SDI_primera_entrega.pdf`).
