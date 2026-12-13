# Entregables: Sistema de Detección de Incendios (SDI), modelo (P') de la 2.ª entrega

Programación No Lineal, UNAL 2026-02. Ubicación óptima de $n=10$ sensores. Método principal: **SQP propio**
(búsqueda lineal, mérito $\ell_1$, BFGS amortiguado, corrección de segundo orden). Contraste: **puntos interiores primal-dual** (Hessiana exacta),
gradiente proyectado y SLSQP (SciPy). Comparación global: algoritmo genético.

**Caso principal:** $R=300$ m, $\Omega$ poligonal ($K=4$, $m=90$), datos **sintéticos**. Con $\Omega$ = cuadro y $R\gtrsim390$ m el óptimo es interior
y el análisis de multiplicadores de la restricción de alcance queda **vacío** (ver `explicaciones/04_*` §2).

## Estructura
```
proyecto_sdi/
├── app.py                     # entorno gráfico por etapas (ejecutar este)
├── sdi/
│   ├── modelo.py              # (P'): terreno, riesgo, F, gradiente, Hessiana, restricciones, proyección; caso_principal()
│   ├── sqp.py                 # SQP propio (QP por su dual, mérito l1, BFGS / Hessiana exacta, SOC, reinicio)
│   ├── puntos_interiores.py   # primal-dual con holguras, Newton condensado, corrección de inercia
│   ├── referencias.py         # gradiente proyectado, SLSQP de SciPy
│   ├── complementario.py      # algoritmo genético, comparación de 4 métodos, Pareto en n
│   ├── verificacion.py        # KKT por NNLS, LICQ, segundo orden, delta_min, sensibilidad
│   └── pipeline.py            # multi-inicio, comparación, barrido en R, caché
├── entregables/               # figuras, GIFs, caché, PLAN_tercera_entrega.md
├── explicaciones/             # justificación matemática (informe 2.ª entrega + N&W), 00..05
├── pruebas/                   # 31 pruebas (python -m unittest discover -s pruebas -v)
└── archivo_1a_entrega/        # simulador anterior (modelo de la 1.ª entrega), solo referencia
```

## Ejecutar
```
python app.py                  # visor interactivo (caso principal)
python app.py --R 550 --rect   # caso base anterior: cuadro completo y R=550 (óptimo interior)
python app.py --exportar       # regenera figuras/ y optimizacion_sqp.gif
python app.py --recalcular     # ignora la caché (≈3.5 min)
python -m unittest discover -s pruebas -v
```
Dependencias: `numpy`, `scipy`, `matplotlib`, `Pillow` (solo para el GIF).
Teclas: `1`-`9` etapa; `←/→` iteración (etapa 6), R (etapa 8) o n (etapa 9); espacio play/pausa; `n`/`p` cambia de inicio (etapas 5-6);
en la etapa 3, clic en el mapa mueve un sensor.

Etapas: 1 Terreno · 2 Riesgo · 3 Objetivo F · 4 Restricciones · 5 Inicialización · 6 Optimización SQP (animada, con puntos interiores y grad. proyectado)
· 7 Resultados (KKT, métodos, GA) · 8 Sensibilidad a R · 9 Pareto en n.

## Resultados clave (semilla 2026, caso principal)
| | |
|---|---|
| $F^*$ (SQP, puntos interiores, grad. proyectado, SLSQP) | **0.221106** (los cuatro coinciden) |
| Malla uniforme (referencia) | 0.1745 (el óptimo es +27%) |
| Multi-inicio (60) | 60/60 convergen con cada método; 3 óptimos locales (0.2211 / 0.2207 / 0.2202) |
| Restricciones activas | 6 (2 de R2, 4 de R3); LICQ 6/6 |
| Residuo KKT (NNLS independiente) | 2.1e-9 |
| Segundo orden | suficiente: $\lambda_{\min}=1.5\cdot10^{-4}>0$ (débil) |
| $\delta_{\min}$ vs $d_{\min}=100$ | 143.8 m |
| Algoritmo genético (5 semillas) | máx. 0.221061; pulido con SQP: 0.221106 |
| Iteraciones (mismo inicio): BFGS / exacta / interiores / grad. proy. | 36 / 37 / 27 / 157 |

## Advertencias
* Terreno, riesgo y parámetros ($R$, $g$, $\Omega$, panel, $\alpha$) son **supuestos sintéticos**; $R=300$ m es una elección de escenario.
* Óptimo **local**; el GA da evidencia, no certificado, de optimalidad global.
* $F^{opt}(d_{\min})$ para $d_{\min}\ge200$ m **no es fiable** (restricciones de par no convexas; el SQP converge pocas veces).
