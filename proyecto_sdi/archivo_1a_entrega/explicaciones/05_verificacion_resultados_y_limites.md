# Etapa 7: verificación, resultados y límites

## 1. Condiciones KKT (N&W cap. 12, Teorema 12.1)

Para $\min f(x)$ s.a. $g_k(x)\le0$ y $x^*$ óptimo local con LICQ, existen $\lambda^*\ge0$ tales que

$$\nabla f(x^*) + \sum_k \lambda_k^*\nabla g_k(x^*) = 0,\qquad \lambda_k^*\ge0,\qquad \lambda_k^* g_k(x^*)=0,\qquad g_k(x^*)\le0.$$

**Cómo se comprueba** (`sdi/optimizador.py::kkt`). Se toma el conjunto activo $\mathcal A=\{k:\ g_k\ge-10^{-2}\}$ y
se estiman los multiplicadores resolviendo mínimos cuadrados no negativos:

$$\lambda = \arg\min_{\lambda\ge0}\ \big\|\nabla f + J_{\mathcal A}^\top\lambda\big\|^2$$

(NNLS impone $\lambda\ge0$ por construcción). El residuo relativo $\|\nabla f+J_{\mathcal A}^\top\lambda\|/\|\nabla f\|$
mide cuán cerca está $x$ de cumplir estacionariedad. Se restringe a variables libres (no pegadas a una cota).
Es una verificación **independiente** del algoritmo: no usa los $\lambda$ del Lagrangiano aumentado.

## 2. Resultados del experimento (semilla 2026, $n=10$, $\sigma_0=50$ m, $\mu=5$)

| Método | $F$ | Violación máx. | Nota |
|---|---|---|---|
| Malla uniforme (2×5) | 0.1802 | **0.735** | *infactible*: solo referencia sin restricciones |
| Penalización cuadrática pura | 0.1764 | $1.7\times10^{-5}$ | $\mu\in\{1,10,10^2,10^3\}$ |
| Lagrangiano aumentado | 0.1853 | $1.1\times10^{-5}$ | método animado en el visor |
| SQP (SLSQP) desde el mismo arranque | 0.1832 | $4.8\times10^{-12}$ | cap. 18 |
| **Lagrangiano aumentado + SQP** | **0.1914** | $2.3\times10^{-11}$ | solución final |

Multi-inicio ($F$ final por arranque): $0.1558,\ 0.1563,\ 0.1454,\ 0.1785,\ 0.1852,\ 0.1853$.

**Comprobación KKT de la solución final:** residuo relativo $4.8\times10^{-5}$ con **10 restricciones activas**,
todas de pendiente (R3, $s=25.000^\circ$ en los 10 sensores) y multiplicadores $\lambda\in[0.0028,\,0.0093]>0$.
El Lagrangiano aumentado solo, antes del pulido, tiene residuo relativo 0.12: **no había terminado de converger**
(el máximo de 3601 iteraciones se agotó; el descenso de gradiente es lento cerca de la solución).

### Interpretación de los multiplicadores (N&W cap. 12, sensibilidad)

$\lambda_k$ mide cuánto mejoraría $f$ si se relajara $g_k$ en una unidad (adimensional). Con
$g=(s-s_{\max})/s_{\max}$, relajar $s_{\max}$ un 1 % (0.25°) mejora $F$ aproximadamente $\lambda\times0.01\approx
3\text{-}9\times10^{-5}$ **por sensor**. La pendiente máxima instalable es entonces un parámetro de decisión de
valor: si la logística permite instalar en laderas más inclinadas, hay ganancia directa. *(Estimación
lineal local de primer orden; no se ha vuelto a optimizar con otro $s_{\max}$.)*

## 3. Qué dicen los resultados (y qué no)

1. Los 10 sensores se pegan a la frontera de pendiente: el óptimo busca las laderas más empinadas permitidas,
   que es donde el riesgo $r_{pen}$ es mayor y donde la cobertura pesa más.
2. La **malla uniforme no es alcanzable**: 8 de sus 10 sensores violan la pendiente máxima (R3) y 3 violan
   el balance de energía (R6); el alcance LoRa y la zona excluida sí se cumplen. Su $F=0.1802$ es una cota de referencia, no un diseño comparable. La mejora honesta
   del óptimo factible respecto a ella es $0.1914/0.1802-1\approx 6\%$, pero con la diferencia clave de que
   **solo el óptimo se puede instalar**.
3. Con $\sigma_0=50$ m y 10 sensores sobre $1\ \text{km}^2$, $F\approx0.19$ es bajo en términos absolutos:
   10 sensores con ese alcance no cubren la región. Aumentar $n$ (barrido $n=\lfloor B/c_{nodo}\rfloor$) es la
   palanca principal, y la curva $F(n)$ es la que alimenta el frente cobertura-costo del informe.
4. Los arranques por k-means ponderado ($0.145\text{-}0.156$) quedaron peor que los aleatorios ponderados
   ($0.178\text{-}0.185$). Posible causa (hipótesis, no verificada): el k-means coloca centros sin tener en cuenta R3, R5 y R6
   y arranca en cuencas de peor calidad. Es un resultado de este terreno sintético; no se generaliza.

## 4. Límites y trabajo pendiente

* **Datos sintéticos.** Terreno, capas de riesgo y parámetros de energía son supuestos. Con un DEM real
  y fichas técnicas los números cambiarán; el método no.
* **Óptimo local, no global.** Multi-inicio con 6 arranques no certifica optimalidad global (el problema es
  no convexo). La estadística de los 6 arranques sugiere varios óptimos locales entre 0.145 y 0.191.
* **Convergencia del Lagrangiano aumentado.** Se corta por iteraciones. Mejoras posibles dentro de N&W:
  búsqueda lineal con condiciones de Wolfe y BFGS en el subproblema (cap. 6, §3.1), o Newton con región de
  confianza (cap. 4).
* **Modelo de detección.** Gaussiano, sin viento ni dispersión del humo (informe §6, "Supuestos y límites").
* **Dependencia del enlace.** El modelo usa alcance LoRa en estrella con $R$ fijo. La pérdida de paquetes del
  script `simulacion_incendios.py` (teoría de la información) no entra en este modelo de optimización.
* **Pulido SQP.** Los resultados finales usan SLSQP (SciPy) como método de referencia de N&W cap. 18, no una
  implementación propia de SQP.

## 5. Observaciones sobre el informe `SDI_primera_entrega.pdf`

Detectadas al implementar; conviene corregirlas antes de la entrega final:

* La numeración salta de la sección **8 a la 10** (falta la 9).
* Quedan notas de borrador en segunda persona ("tuyo", "tus parámetros", "[A COMPLETAR]", "Conviene probar…")
  en §3 de la revisión de literatura, §5 y §5.3.
* §7: las $m=125$ desigualdades incluyen las $4n=40$ cotas. En el código, 85 son restricciones no lineales
  (R2 a R6 con una zona excluida) y las 40 cotas se tratan por proyección; es consistente, solo conviene
  decirlo explícitamente.
* §3.6: las "75 no lineales" no cuentan R2; el código agrega una zona excluida circular (la reserva),
  que suma $n=10$ y da 85. Si $\Omega$ es convexo, esas 10 no existen.
* Las referencias [15] (N&W) y [16] (Boyd & Vandenberghe) están marcadas "sin verificar".
