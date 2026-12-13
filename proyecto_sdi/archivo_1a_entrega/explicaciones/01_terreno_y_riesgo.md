# Etapas 1 y 2: terreno y riesgo

## 1. Qué se hace

Se construye un terreno sintético $z(x,y)$ de $1\ \text{km}^2$ y, sobre él, las capas que alimentan
el modelo: pendiente $s(x)$, factor solar $f(x)$ y peso de riesgo $w(p)$.

$$z(x,y) = z_0 + t_x x + t_y y + \sum_{k=1}^{3} h_k \exp\!\Big(-\tfrac{(x-c_{k,x})^2 + (y-c_{k,y})^2}{2 s_k^2}\Big)$$

Tres picos (alturas 260, 220 y 120 m) más una inclinación regional. Es un terreno **de prueba**:
cuando haya un DEM real (SRTM) basta sustituir `Terreno.z` y `Terreno.grad`.

## 2. Por qué analítico y no una malla interpolada

Los métodos de gradiente de N&W (cap. 3, 16, 17) suponen $f$ y $g_k$ de clase $C^1$ como mínimo (N&W §2.1
pide continuidad y derivabilidad para las condiciones de optimalidad). Con una malla interpolada linealmente,
$\nabla z$ es discontinuo y $s(x)$ no es derivable, que es justo el riesgo que el informe marca en §10.2.
Aquí $z\in C^\infty$ y el gradiente es exacto:

$$\partial_x z = t_x - \sum_k h_k \exp(\cdots)\,\frac{x - c_{k,x}}{s_k^2}$$

## 3. Pendiente y factor solar (restricciones R3 y R6)

$$s(x) = \arctan\|\nabla z(x)\| \cdot \tfrac{180}{\pi}\ [^\circ], \qquad g_{R3}(x) = \frac{s(x)-s_{\max}}{s_{\max}} \le 0$$

La normal unitaria a la superficie es $\hat n = (-z_x,-z_y,1)/\sqrt{1+\|\nabla z\|^2}$. Con $\hat s$ la
dirección al sol, el coseno de incidencia es $c = \hat n \cdot \hat s$ y se usa un máximo suave

$$f(x) = \tfrac12\big(c + 0.1 + \sqrt{(c-0.1)^2 + \epsilon}\big) \;\approx\; \max(c,\,0.1)$$

**Justificación:** $\max(c,0.1)$ no es derivable en $c=0.1$; la versión suavizada sí, y la diferencia
es $\le \sqrt{\epsilon}/2\approx 0.016$. Así $P_{sol}(x) = \eta A I_0 f(x)$ es $C^\infty$.

> El enfoque de la restricción de energía (R6) es $P_{cons}(x)-P_{sol}(x)\le 0$ con
> $P_{cons} = P_0 + c_{tx}\|x-g\|^{\gamma}$ (informe §7.2). Los parámetros $P_0, c_{tx}, \eta, A, I_0$ de
> `Parametros` son **supuestos de calibración** (marcados `[A COMPLETAR]` en el informe), no datos de ficha.

## 4. Riesgo $w(p)$

$$w(p) = \alpha_1 r_{veg}(p) + \alpha_2 r_{pen}(p) + \alpha_3 r_{acc}(p) + \alpha_4 r_{hist}(p), \quad
\alpha = (0.4, 0.3, 0.2, 0.1),\ \textstyle\sum\alpha_k = 1$$

con cada $r_k \in [0,1]$. Entonces $w(p)\in[0,1]$ y el objetivo se normaliza por $W = \sum_p w(p)$,
de modo que $\sum_p w(p)/W = 1$ y $F\in[0,1]$ (verificado en `test_F_en_0_1_y_sigma_positivo`).

La capa de pendiente se obtiene de $s(x)$: $r_{pen} = \min(s/40^\circ,\,1)$.
Las capas de vegetación, accesos e historial son **sintéticas** (gaussianas y una banda alrededor de un
camino), tomadas de `claude/simulacion_incendios.py` para mantener continuidad con tu primer script.

## 5. Qué ver en el entorno

* Etapa 1: capas *Cota*, *Pendiente* y *Factor solar*; histograma de pendientes con la línea $s_{\max}$
  (la zona a la derecha de la línea es terreno **no instalable**).
* Etapa 2: las cuatro capas y la composición $w(p)$; barras con $\alpha_k$.

## 6. Limitaciones

* El terreno y las capas $r_{veg}, r_{acc}, r_{hist}$ no son datos reales. Los resultados cuantitativos
  (por ejemplo, que la pendiente sea la restricción activa) dependen de este terreno.
* Conviene un análisis de sensibilidad en $\alpha$ (el informe ya lo sugiere en §5.2).
