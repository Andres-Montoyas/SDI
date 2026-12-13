# Etapas 7 y 9: puntos interiores, algoritmo genético y frente de Pareto en n

## 1. Puntos interiores primal-dual (informe 7.2.2; N&W cap. 19, Alg. 19.2)
`sdi/puntos_interiores.py`, programado desde cero.

**Problema barrera.** Con holguras $s>0$: $\min f(u)-\tau\sum_k\ln s_k$ s.a. $g(u)+s=0$. Las KKT perturbadas son
$$r_d=\nabla f+J^T\mu=0,\qquad r_c=\mu\circ s-\tau e=0,\qquad r_p=g+s=0,\qquad \mu,s>0.$$
**Paso de Newton** ($W=\nabla^2f+\sum_k\mu_k\nabla^2g_k$, exacta; $M=\mathrm{diag}\,\mu$, $S=\mathrm{diag}\,s$):
$$\begin{pmatrix}W&0&J^T\\0&M&S\\J&I&0\end{pmatrix}\begin{pmatrix}\Delta u\\\Delta s\\\Delta\mu\end{pmatrix}=-\begin{pmatrix}r_d\\r_c\\r_p\end{pmatrix}.$$
Se eliminan $\Delta s=-r_p-J\Delta u$ y $\Delta\mu=(\tau e-\mu\circ s-\mu\circ\Delta s)/s$, y queda el sistema condensado de $20\times20$:
$$(W+J^T\Sigma J)\,\Delta u=-r_d-J^T\big[(\tau e-\mu\circ s+\mu\circ r_p)/s\big],\qquad\Sigma=\mathrm{diag}(\mu/s).$$
**Inercia** (N&W 19.3): como $f=-F$ no es convexa, $W$ puede ser indefinida; se suma $\delta I$ hasta que Cholesky tenga éxito, lo que hace
de $\Delta u$ una dirección de descenso del mérito.
**Globalización**: mérito $\phi=f-\tau\sum\ln s+\nu\|g+s\|_2$ con $\nu$ elegido para que la dirección sea de descenso (regla de N&W 19.3),
Armijo con retroceso y paso a la frontera $s+\alpha\Delta s\ge(1-0.995)s$; pasos distintos para $(u,s)$ y $\mu$.
**Barrera**: Fiacco-McCormick monótona, subproblema resuelto hasta $E_\tau\le10\tau$ y $\tau\leftarrow\max(\mathrm{tol}/10^3,\min(0.2\tau,\tau^{1.5}))$.
Se detiene cuando $E_0\le10^{-6}$ (KKT del problema original) **y** $\tau$ está en su piso.

**Dos hallazgos de implementación (importantes para explicar los resultados):**
1. **Escalado del objetivo.** Con $f\in[-1,0]$ pero $\|\nabla f\|_\infty\sim10^{-3}$-$10^{-2}$, el término de barrera con $\tau_0=0.1$ dominaba
   por dos órdenes y el método no convergía en 300 iteraciones (los 12 inicios probados fallaron). Con $\tilde f=100f$ (y multiplicadores
   $\tilde\mu=100\mu$ internamente) converge en una mediana de ≈30 iteraciones. Es la dificultad que el informe 7.2.2(v) anticipa
   ("escalar las restricciones, elegir $\tau$ inicial").
2. **Piso de $\tau$ y complementariedad.** Parar en cuanto $\max|\mu_ks_k|\le10^{-6}$ dejaba restricciones con $g\approx-10^{-4}$ y $\mu\approx10^{-4}$:
   cumple la tolerancia, pero el verificador independiente (activas si $g\ge-10^{-5}$) las daba por inactivas y reportaba KKT=False. Exigir
   $\tau\le\mathrm{tol}/10^3$ da $s\sim10^{-7}$ y la verificación pasa en 60/60 inicios para $R=200$, 300 y 550.

**Ventajas/limitaciones observadas** (comparar con informe 7.2.2): sin combinatoria de conjunto activo y trayectoria estrictamente interior
($g<0$ siempre); pero no hereda un conjunto activo para multi-inicio y, sin escalar, es sensible a $\tau_0$.

## 2. Algoritmo genético (informe 7.4, globalización (d); guía 2.5-2.6)
**Para qué sirve aquí**: es una búsqueda global **sin gradientes**, independiente del SQP. Su único papel es responder "¿hay algo mejor que lo que
encuentra el multi-inicio?". No reemplaza a los métodos de PNL.
`sdi/complementario.py::ga`: codificación real $u\in\mathbb R^{2n}$; población 100, 300 generaciones (30 100 evaluaciones de $F$, ≈3 s);
selección por torneo (3), elitismo (2), cruce que intercambia sensores completos ($F$ es simétrica por permutaciones) más BLX$(-0.3,1.3)$,
mutación gaussiana con $\sigma$ decreciente y **reparación por proyección** sobre $\mathcal C$ (la población siempre es factible). La proyección
vectorizada coincide con la del modelo (`test_proyeccion_vectorizada_es_proyeccion`).

## 3. Frente de Pareto cobertura-costo (informe 7.5 paso 8; ref. [3])
Se resuelve (P') para $n=2,\dots,20$ (24 inicios, SQP exacta, mismo $\mathcal C$). Con costo proporcional a $n$, los pares $(n,F^*(n))$ son el frente
cobertura-costo: para cada costo, la mayor cobertura alcanzable. No hace falta NSGA-II porque el costo es una sola variable discreta.
La "malla uniforme" de referencia es filas$=\lfloor\sqrt n\rfloor$, columnas$=\lceil n/\text{filas}\rceil$ proyectada sobre $\mathcal C$.
