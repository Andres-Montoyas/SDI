# Resultados, sensibilidad y límites

**Caso principal** (datos sintéticos): $n=10$, $\sigma_0=50$ m, $R=300$ m, $\Omega$ polígono $K=4$ (`01_*`), $g=(500,500)$, $\Delta=50$ m ($N=400$),
$m=90$, semilla 2026. Reproducible con `python app.py --recalcular`.

## 1. Resultado principal
| Método (mismo inicio) | $F$ | Iteraciones | Eval. $f$ | Tiempo | Residuo KKT |
|---|---|---|---|---|---|
| SQP-BFGS (con SOC) | 0.221106 | 36 | 44 | 0.05 s | 2.1e-9 |
| SQP-Hessiana exacta | 0.221106 | 37 | 42 | 0.10 s | 1.7e-8 |
| Puntos interiores | 0.221106 | **27** | 70 | 0.05 s | 8.0e-12 |
| Gradiente proyectado | 0.221106 | 157 | 307 | 0.08 s | 9.5e-7 (medida proyectada) |
| SLSQP (SciPy) | 0.221106 | 298 | 1575 | 0.19 s | 1.4e-11 |
| Malla uniforme (referencia, factible) | 0.1745 | – | – | – | – |

* **Los cuatro métodos propios coinciden en $F^*=0.221106$** (paso 4 del §7.5 del informe); mejora de $+27\%$ sobre la malla uniforme.
* **Multi-inicio (60 inicios), los cuatro métodos: 60/60 convergen.** Solo hay **3 valores finales de $F$**: 0.2211 (27 inicios), 0.2207 (21) y 0.2202 (12).
  Mediana de iteraciones: SQP-BFGS 42, SQP exacta 33, puntos interiores 30, gradiente proyectado 132.
* **Verificación** (multiplicadores recalculados por NNLS, independientes del solver): KKT con residuo 2.1e-9, viol 2e-10; **6 restricciones activas**
  (2 de R2, lado 4 de $\Omega$: $\mu=7.9\cdot10^{-4},1.7\cdot10^{-3}$; 4 de R3: $\mu\in[3.6\cdot10^{-5},1.0\cdot10^{-4}]$); LICQ: rango 6/6;
  segundo orden: $\lambda_{\min}(Z^T\nabla^2\mathcal L Z)=1.5\cdot10^{-4}>0$ ($\lambda_{\max}=6.8\cdot10^{-3}$, $\dim Z=14$) ⇒ máximo local estricto, pero **débil**.
* **Separación**: $\delta_{\min}=143.8$ m $\ge d_{\min}=100$ m ⇒ no hay que imponerla (Prop. 2).
* **Algoritmo genético** (5 semillas, 30 100 evaluaciones c/u): 0.220296, **0.221061**, 0.220200, 0.220158, 0.220724. Pulidos con SQP: 0.220727,
  **0.221106**, 0.220201, 0.220201, **0.221106**. Ningún GA superó 0.221106 y el mejor, tras pulir, cae en el mismo óptimo local que el multi-inicio:
  **evidencia (no prueba) de que 0.221106 es el óptimo global**. El GA puro tampoco alcanza la precisión KKT (0.221061 < 0.221106).

## 2. Sensibilidad al alcance R (etapa 8; 24 inicios por R; SQP exacta)
**El análisis de multiplicadores depende de $R$ y debe declararse así en el informe** (`02_*` §4).

*Caso principal ($\Omega$ polígono):*
| R [m] | $F^*$ | Activas (total) | $\sum\beta_i$ (R3) | $\Delta F$ por +10 m | LICQ / 2.º orden | $\delta_{\min}$ [m] |
|---|---|---|---|---|---|---|
| 150 | 0.1718 | 9 | 0.0070 | 0.0084 | sí / sí | 95 |
| 200 | 0.2016 | 8 | 0.0027 | 0.0043 | sí / sí | 118 |
| 250 | 0.2155 | 6 | 0.0011 | 0.0022 | sí / sí | 141 |
| **300** | **0.2211** | 6 | 0.00028 | 0.00066 | sí / sí | 144 |
| 350 | 0.2229 | 4 | 0.00004 | 0.0001 | sí / sí | 149 |
| ≥400 | 0.2230 | 4 | **0** | **0** | sí / sí | 149 |

*Variante $\Omega$ = cuadro (`--rect`):* R3 activas 8 (R=200), 5 (300), 2 (350), **0 (≥400)**; $F^*=0.2251$ para $R\ge400$ m: óptimo interior,
**todos los multiplicadores nulos, análisis vacío**.
Lectura: la restricción de alcance deja de ser activa para $R\gtrsim390$ m. En el caso poligonal quedan 4 activas de R2 (lados de $\Omega$), por lo que el
análisis de multiplicadores de **R3** es vacío para $R\ge400$ m pero el de **R2** no. Con $R=150$ m, $\delta_{\min}=95$ m $<d_{\min}=100$ m:
a alcance muy corto la red queda tan apretada que la separación sí se violaría y habría que imponerla.
Un fallo observado: con $R=150$ m 22 de 24 inicios convergen (los otros dos no alcanzan KKT; no se usan).

## 3. Frente de Pareto cobertura-costo $F^*(n)$ (etapa 9; mismo $\mathcal C$)
| n | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $F^*(n)$ | .051 | .075 | .098 | .120 | .142 | .163 | .183 | .202 | .221 | .239 | .257 | .274 | .290 | .305 | .319 | .333 | .346 | .358 | .370 |
| malla unif. | .048 | .064 | .077 | .107 | .119 | .137 | .149 | .176 | .175 | .220 | .231 | .244 | .257 | .265 | .292 | .297 | .313 | .324 | .329 |

* La ganancia por sensor adicional baja de ≈0.024 ($n=3$-4) a ≈0.012 ($n=20$): **rendimientos decrecientes, pero sin saturación** hasta 20 sensores
  (con $\sigma_0=50$ m en un cuadro de 1 km, cubrir más exige muchos más sensores).
* El óptimo supera a la malla uniforme en +6% a +28% según $n$ (la malla es mejor o peor según cuán bien le "caiga" el número de sensores;
  p. ej. $n=10$ la 5×2 es especialmente mala).
* Para $n=19,20$ convergieron 22/24 y 23/24 inicios; para $n\le18$, todos. 2-4 óptimos locales distintos por $n$.
* **Elegir cuántos sensores instalar** requiere un precio por sensor que no tenemos; la curva da el compromiso, no el valor de $n$.

## 4. Separación reintroducida (análisis 1.4; 40 inicios, SQP exacta; caso principal)
| $d_{\min}$ [m] | Convergen | $F^*$ | Activas | Comentario |
|---|---|---|---|---|
| 100 | 32/40 | 0.22111 | 6 | sin costo ($\delta_{\min}=143.8\ge100$) |
| 150 | 22/40 | 0.22108 | 7 | costo $3\cdot10^{-5}$ ($\delta_{\min}<150$, la Prop. 2 ya no aplica) |
| 200 | 5/40 | 0.21394 | 20 | costo 0.007; resultado poco fiable (5 inicios) |
| 250 | 0/40 | – | – | ningún inicio converge; con 10 sensores en un disco de 300 m la separación 250 m parece casi inviable (no probado) |

Las restricciones de par son **no convexas**, así que el SQP converge peor (hace falta restauración de factibilidad que no está implementada) y
$F^{opt}(d_{\min})$ para $d_{\min}\ge200$ **no es fiable**. Es una limitación del análisis complementario, no del caso principal.

## 5. Límites y cuidados
* **Datos sintéticos**: terreno, $r_{veg},r_{acc},r_{hist}$, $\alpha$, $R$, $g$, $\Omega$ y panel son supuestos (se intentó conseguir datos reales y no fue posible).
* **$R=300$ m y $\Omega$ son una elección de escenario** para que el análisis de multiplicadores tenga contenido (ver §2).
* **Óptimo local**: el multi-inicio (3 valores) y el GA dan confianza práctica, no un certificado global.
* El óptimo es débilmente curvo ($\lambda_{\min}=1.5\cdot10^{-4}$): algunas posiciones están poco determinadas.
* Sin SOC, 6 de 60 inicios del SQP-BFGS fallaban (`03_*` §3b); la comparación honesta debe mencionarlo.
* Discrepancias menores vistas en el PDF de la 2.ª entrega: (i) §5.5 habla de "diez cambios" y de que "el 9 y el 10 se descartan", pero la tabla 5.3 lista solo 8;
  (ii) §1.4(c) dice "45 de las 105 restricciones" mientras en otros lugares el total de la 1.ª entrega es 125; (iii) §6.1: "Este informe escribo las restricciones…".
  Los números de teorema/sección de N&W son de la 2.ª edición (ref. [15]); contrastar con la del curso.
* Cómputo: recalcular todo (`--recalcular`: multi-inicio con 4 métodos, GA, barrido en R y Pareto) tarda ≈3.5 min; con caché, el visor abre en segundos.
