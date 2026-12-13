# Etapas 5 y 6: inicialización y algoritmo de optimización

## 1. Elección del método: del informe a N&W

El problema es **no lineal, con restricciones de desigualdad, continuo y no convexo** (informe §3). N&W
ofrece tres familias para restricciones generales no lineales:

| Familia (N&W) | Idea | Por qué sí / no aquí |
|---|---|---|
| Penalización cuadrática (§17.1) | minimizar $f + \frac\mu2\sum\max(0,g_k)^2$, $\mu\uparrow$ | simple y robusta; **mal condicionada** si $\mu$ es grande |
| **Lagrangiano aumentado** (§17.3-17.4) | añade multiplicadores $\lambda$ a la penalización | converge con **$\mu$ finito**; elegido como método principal |
| SQP (cap. 18) | resolver una secuencia de QP | muy eficiente, pero requiere $\nabla^2$ o BFGS; se usa como **verificación** |

Se implementaron las tres. El visor anima el Lagrangiano aumentado porque su trayectoria es la más
fácil de explicar: cada iteración es un paso de gradiente proyectado.

## 2. Penalización cuadrática (N&W §17.1)

$$Q(x;\mu) = -F(x) + \frac{\mu}{2}\sum_{k}\max\big(0,\,g_k(x)\big)^2$$

El término $\max(0,g)^2$ es $C^1$ (el máximo está elevado al cuadrado), así que $Q\in C^1$ y se puede usar
gradiente:

$$\nabla Q = -\nabla F + \mu\,J(x)^\top \max(0,g(x))$$

con $J$ la Jacobiana de $g$ (`Problema.g_jac`). Se resuelve para $\mu_0<\mu_1<\cdots$, arrancando cada
subproblema del anterior. Resultado teórico (N&W Teoremas 17.1-17.2): si los minimizadores exactos
$x(\mu)$ convergen, sus puntos límite factibles son soluciones del problema (caso global) o puntos KKT
(caso local con LICQ), y $\lambda_k\approx\mu\max(0,g_k)$.

**Por qué no basta (hallazgo experimental).** El Hessiano de $Q$ contiene $\mu J^\top J$: sus autovalores
crecen con $\mu$ mientras otros quedan fijos, así que el condicionamiento empeora (N&W §17.1 lo advierte).
El descenso de gradiente sufre: con $\mu=1000$ y 150 iteraciones por etapa la violación quedó en
$\approx 2.7\times10^{-2}$ y la norma del gradiente proyectado en $0.17$ (no convergió). En el experimento
final, la penalización pura termina en $F=0.1764$ (viol $1.7\times10^{-5}$), por debajo del Lagrangiano
aumentado ($0.1853$).

## 3. Lagrangiano aumentado (N&W §17.3-17.4)

Para desigualdades $g_k\le0$:

$$L_A(x;\lambda,\mu) = -F(x) + \sum_k \frac{1}{2\mu}\Big[\max\big(0,\ \lambda_k+\mu g_k\big)^2 - \lambda_k^2\Big]$$

**Comprobación:** con $\lambda=0$ da exactamente $-F+\frac\mu2\sum\max(0,g_k)^2$, la penalización de §2.
Gradiente:

$$\nabla L_A = -\nabla F + J^\top\max(0,\ \lambda+\mu g)$$

**Actualización de multiplicadores** tras cada subproblema:

$$\lambda_k \leftarrow \max(0,\ \lambda_k + \mu g_k(x))$$

**Por qué funciona.** Si $x^*$ es un óptimo con multiplicadores $\lambda^*$ (KKT), entonces
$x^*$ es un minimizador *local* de $L_A(\cdot;\lambda^*,\mu)$ **para cualquier $\mu$ suficientemente
grande, pero finito**. Se aproxima $\lambda^*$ iterando, y no hace falta $\mu\to\infty$. El subproblema
conserva buen condicionamiento. Por eso se fija $\mu=5$ y se hacen 12 ciclos externos (cada uno con
hasta 300 pasos internos).

## 4. Subproblema: gradiente proyectado + Armijo

Las cotas $0\le x\le L$ forman una caja. La proyección es componente a componente:
$P(u)=\min(\max(u,0),L/\sigma_0)$. Paso (N&W §16.7, método de gradiente proyectado):

$$u_{k+1} = P\big(u_k - \alpha_k\,\nabla L_A(u_k)\big)$$

**Condición de Armijo (N&W §3.1, ec. 3.4)**, adaptada a la proyección:

$$L_A(u_{k+1}) \le L_A(u_k) + c_1\,\nabla L_A(u_k)^\top(u_{k+1}-u_k),\qquad c_1=10^{-4}$$

**Retroceso (N&W §3.5, Algoritmo 3.1):** se prueba $\alpha=1.5\,\alpha_{k-1}$ y se reduce
$\alpha\leftarrow0.5\alpha$ hasta cumplir Armijo. Por construcción, $L_A$ **no aumenta** en el subproblema
(`test_armijo_descenso_monotono`).

**Criterio de parada:** $\|u_k-P(u_k-\nabla L_A(u_k))\|<10^{-5}$ (norma del gradiente proyectado; es cero
si y solo si $u_k$ es estacionario para el problema con cotas).

**Resultado teórico asociado (N&W §3.2-3.3):** el descenso por máxima pendiente con Armijo converge a
puntos estacionarios, con tasa lineal en el caso cuadrático dominada por $\big(\tfrac{\kappa-1}{\kappa+1}\big)^2$,
donde $\kappa$ es el número de condición. Por eso las funciones adimensionales y la escala $u=x/\sigma_0$
(§10.7 del informe) importan: acercan $\kappa$ a 1.

## 5. Inicialización (etapa 5)

Como $F$ es no convexa (archivo `02`), se usa **multi-inicio** con 6 arranques:

* 3 por **k-means ponderado por $w(p)$** con semillas tipo k-means++ (informe §10.6): minimiza
  $\sum_p w(p)\|p-C_{\ell(p)}\|^2$, así que los centros se concentran en el riesgo alto.
* 3 por **muestreo aleatorio $\propto w(p)$** con separación $\ge 0.8\,d_{\min}$.

Los puntos iniciales **pueden ser infactibles** (la malla uniforme viola las restricciones en
$0.73$ en escala adimensional). El método de penalización/Lagrangiano aumentado no exige factibilidad
inicial (`test_inicio_infactible_es_corregido`), a diferencia de los métodos de punto interior (N&W cap. 19).

## 6. Derivadas de las restricciones (N&W §8.1)

R2, R4 y R5 se derivan analíticamente. R3 y R6 dependen de $z$ y $f$, y se derivan por **diferencias finitas
centrales** con $h=0.5$ m: error $O(h^2)$, y como $z$ es suave ese error es muy inferior a la tolerancia. La
consistencia está comprobada con un paso distinto ($h=0.05$) en `test_jacobiana_consistente`.

## 7. Qué ver en el entorno (etapa 6)

* Deslizador *iter* y botón *play* (o `←/→`, espacio): cada cuadro es una iteración del algoritmo.
* **Círculos naranjas** = posición inicial; **puntos negros** = posición actual; **línea naranja** = trayectoria.
* Gráfico superior: $F(x_k)$; compárala con la penalización pura (línea gris). Al inicio $F$ **cae**: el
  punto inicial es infactible y tiene $F$ "demasiado alto"; el algoritmo paga cobertura para volverse factible.
* Gráfico inferior: violación máxima (escala log). Bajas bruscas = actualizaciones de $\lambda$.
* Los zigzags largos en las primeras iteraciones son reales: el tanteo $1.5\alpha$ y el retroceso producen
  pasos grandes mientras la penalización domina.
