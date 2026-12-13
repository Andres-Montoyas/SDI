# Etapas 5-6: algoritmo (informe §7)

## 1. Por qué SQP como método principal (informe 7.4)
20 variables y 50-90 desigualdades hacen trivial cada QP denso; el QP entrega el conjunto activo y los multiplicadores que
pide el análisis KKT; con $C^\infty$ hay convergencia superlineal; y el BFGS amortiguado se justifica porque
$\nabla^2_{xx}\mathcal L$ puede ser indefinida. **Está programado desde cero** (`sdi/sqp.py`), sin usar un solver de PNL.

## 2. Una iteración (N&W Alg. 18.3)
1. **QP**: $\min_d\ \nabla f^Td+\tfrac12d^TB_kd$ s.a. $g(u_k)+J(u_k)d\le0$ ⇒ $d_k$ y $\mu_{k+1}\ge0$.
2. **Mérito $\ell_1$**: $\phi(u;\nu)=f(u)+\nu\sum_k\max(0,g_k(u))$ con $\nu\ge\|\mu\|_\infty+10^{-3}$.
3. **Búsqueda lineal de Armijo con retroceso** ($\tau=0.5$, $\eta=10^{-4}$):
   $\phi(u+\alpha d)\le\phi(u)+\eta\alpha D$, $D=\nabla f^Td-\nu\sum\max(0,g)$.
4. **Actualización de $B$**: (a) BFGS amortiguado de Powell (Proc. 18.2): $\theta=1$ si $s^Ty\ge0.2\,s^TBs$, si no
   $\theta=0.8\,s^TBs/(s^TBs-s^Ty)$, $r=\theta y+(1-\theta)Bs$, $B^+=B-\frac{Bss^TB}{s^TBs}+\frac{rr^T}{s^Tr}$, con
   $y=\nabla_u\mathcal L(u^+,\mu)-\nabla_u\mathcal L(u,\mu)$ y escala inicial $y^Ty/s^Ty$ (N&W 6.20); o (b) **Hessiana exacta**
   $\nabla^2f+\sum\mu_k\nabla^2g_k$ (informe 6.4) corregida a definida positiva.
5. **Parada** (informe 7.5 paso 5): $\|\nabla f+J^T\mu\|_\infty\le10^{-6}$, $\max(0,g)\le10^{-9}$, $\max|\mu_kg_k|\le10^{-6}$.

## 3. Cómo se resuelve el QP
$B\succ0$ ⇒ el dual es un QP con cotas: $\min_{\mu\ge0}\tfrac12\mu^T(JB^{-1}J^T)\mu+(JB^{-1}\nabla f-g)^T\mu$,
$d=-B^{-1}(\nabla f+J^T\mu)$. Se resuelve con L-BFGS-B y se pule con el conjunto activo identificado
($Q_{aa}\mu_a=-q_a$). Coincide con SLSQP a $10^{-15}$ en un QP aleatorio (`test_qp_vs_slsqp`).
Alternativa de N&W cap. 16: conjunto activo primal. L-BFGS-B es solo un detalle de implementación; el método es SQP.
Si $B$ pierde definición positiva por redondeo se suma $\tau I$ creciente (`_cholesky_seguro`).

## 3b. Efecto Maratos y reinicio de BFGS (hallazgo del caso principal)
Con $R=300$ m y $\Omega$ poligonal, 6 de 60 inicios del SQP-BFGS terminaban con "paso mínimo sin descenso del mérito"
(violación residual $10^{-3}$-$10^{-2}$): el paso completo $\alpha=1$ era rechazado cerca del óptimo porque el mérito $\ell_1$ no
ve la curvatura de las restricciones R3 (efecto Maratos, N&W §15.5). Se añadió:
1. **Corrección de segundo orden** (N&W 15.5/18.3): si $\alpha=1$ falla se resuelve otro QP con $g(u+d)-Jd$ en lugar de $g(u)$, de modo
   que el paso corregido $d'$ cumple $g(u+d)+J(d'-d)\le0$; se acepta si el mérito decrece. Con ella los fallos del BFGS pasan de 6 a 1 de 60 (la variante exacta ya convergía 60/60).
2. **Reinicio de BFGS** ($B=B_0$) cuando la búsqueda lineal falla (hasta 5 veces); con él, 60/60 convergen.
Efecto medido (60 inicios): mediana de iteraciones BFGS 50 → 42.5 y Hessiana exacta 38 → 33 (`test_correccion_segundo_orden_evita_fallos`).

## 4. Corrección de inercia (hallazgo experimental)
Con Hessiana exacta, $B=\nabla^2\mathcal L+\tau I$ con $\tau=\max(0,\delta-\lambda_{\min})$.
Con $\delta=10^{-3}$ las iteraciones fueron **94 (mediana)**, casi como BFGS; con $\delta=10^{-4}$ bajan a **16**.
Causa: los valores propios de $Z^T\nabla^2\mathcal L Z$ en el óptimo van de $5\times10^{-5}$ a $6\times10^{-3}$,
así que un desplazamiento de $10^{-3}$ deformaba la curvatura real y degradaba Newton a convergencia lineal. Se usa $\delta=10^{-4}$.

## 5. Métodos de contraste (informe 7.3)
* **Gradiente proyectado** con arco de Armijo (N&W 16.7): $u^+=P_{\mathcal C^n}(u-\alpha\nabla f)$; parada $\|u-P(u-\nabla f)\|_\infty\le10^{-6}$.
  La proyección sobre $\mathcal C$ (caja ∩ semiplanos ∩ disco) se calcula con Dykstra. *Corrección durante el desarrollo:* el criterio
  de parada debe exigir que también se estabilicen los incrementos; con solo $\|x_k-x_{k-1}\|$ devolvía un punto factible no óptimo
  (ahora 0 violaciones de la desigualdad variacional en 24 000 comprobaciones, y coincide con SLSQP a $10^{-7}$).
* **SLSQP (SciPy)**: SQP de biblioteca, solo verificación externa.
* **Puntos interiores primal-dual (cap. 19)**: programado (`sdi/puntos_interiores.py`); derivación y resultados en `05_*`.

## 6. Parámetros de configuración
`tol=1e-6`, `tol_viol=1e-9`, `max_iter=400`, $\eta=10^{-4}$, $\tau=0.5$, $B_0=0.05I$ (luego escala), $\delta_{pd}=10^{-4}$.
Inicios (60): uniforme 2×5, 5 alrededor del gateway, 27 k-means ponderado por $w$ (semillas k-means++) y 27 muestreos
$\propto w$, **todos proyectados sobre $\mathcal C$** (todos factibles); los k-means y aleatorios llevan una perturbación para
evitar sensores coincidentes (informe 6.10).
