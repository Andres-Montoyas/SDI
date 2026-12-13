# Etapa 7: condiciones de optimalidad y verificación de una solución

## 1. KKT (informe §6; N&W cap. 12)
Con $\mathcal L(x,\mu)=f+\sum\mu_kg_k$: estacionariedad $\nabla f+J^T\mu=0$, $g\le0$, $\mu\ge0$, $\mu_kg_k=0$.
Cada bloque por sensor (informe 6.5a): $\frac1W\sum w\,Q_{-i}P_i\frac{p-x_i}{\sigma^2}=-\mu_i^L+\mu_i^U+\sum_k\omega_{ik}q_k+2\beta_i(x_i-g)$.
Si el sensor está en el interior de $\mathcal C$ el lado derecho es 0 ($\nabla_{x_i}F=0$: cada sensor queda en el centroide
de los puntos que cubre en exclusiva, ponderado por riesgo).

**Necesidad.** Como $f,g_k\in C^\infty$ y $\mathbb F$ es convexo con interior (Slater), MFCQ vale en todo punto factible:
todo máximo local es KKT sin más condiciones (informe 6.8). LICQ solo falla con ≥3 restricciones activas en un mismo sensor.

**Suficiencia.** $F$ no es cóncava, así que KKT **no** basta (informe 6.9-6.10). Se usa la condición suficiente de segundo
orden (N&W Teo. 12.6): $d^T\nabla^2_{xx}\mathcal L\,d>0$ en el cono crítico, con
$\nabla^2_{xx}\mathcal L=-\nabla^2F+2\,\mathrm{diag}(\beta_iI_2)$.

## 2. Cómo se verifica en el código (`sdi/verificacion.py`)
1. **Multiplicadores independientes del algoritmo**: sobre el conjunto activo $\{g_k\ge-10^{-5}\}$ se resuelve
   $\min_{\mu\ge0}\|\nabla f+J_A^T\mu\|$ (NNLS). Así el SQP no se verifica con sus propios multiplicadores.
2. Residuos: $\|\nabla f+J^T\mu\|_\infty$, $\max(0,g)$, $\max|\mu_kg_k|$, $\min\mu$.
3. **LICQ**: rango de $J_A$ (SVD).
4. **Segundo orden**: base $Z$ del núcleo de $J_{A^+}$ ($A^+$: activas con $\mu>10^{-8}$) y $\lambda_{\min}(Z^T\nabla^2\mathcal L\,Z)$.
   Si hay activas con $\mu=0$ (degeneradas) el cono crítico es menor que $\ker J_{A^+}$, así que $\lambda_{\min}>0$ sigue siendo
   suficiente; se reporta `n_debil`.
5. **Separación a posteriori** (Prop. 2): $\delta_{\min}(x^{opt})=\min_{i<j}\|x_i-x_j\|$ frente a $d_{\min}$.
6. **Sensibilidad** (informe 6.7): $dF^{opt}/d(R^2)=\sum\beta_i$, luego $dF/dR=2R\sum\beta_i$. En `test_multiplicadores_y_sensibilidad_al_alcance`
   se compara con un re-solve a $R+5$ m (acuerdo dentro de 15 %).

## 3. Nota de calibración
La tolerancia de actividad inicial ($10^{-6}$) dejó fuera una restricción casi activa ($-10^{-5}<g<-10^{-6}$) en un
caso con separación $d_{\min}=200$ m, y la verificación independiente dio 2.3e-4 aunque el SQP había convergido (9.5e-7).
Con $10^{-5}$ la verificación da 8.8e-7. Es un umbral del verificador, no un fallo del solver; **la identificación del
conjunto activo depende de esa tolerancia** y conviene reportarla.

## 4. Cuándo el análisis de multiplicadores está vacío
Los multiplicadores solo son informativos donde hay restricciones activas. En (P') eso depende de $R$ y de $\Omega$:
* Si $\Omega$ es el cuadro y $R\gtrsim390$ m: **óptimo interior**, 0 activas, todos los $\mu_k=0$, $dF^*/dR=0$.
  El multiplicador de R3 no dice nada: el alcance LoRa no limita la red.
* Con $R\lesssim350$ m R3 se activa en un número creciente de sensores (tabla de `04_*` §2) y $\beta_i=\mu_i^{R3}>0$ mide cuánto
  ganaría $F$ con más alcance ($dF^*/d(R^2)=\sum\beta_i$).
* Con $\Omega$ poligonal, **los multiplicadores de R2 (lados de $\Omega$) siguen siendo positivos aunque R3 esté inactiva**: en el caso
  principal con $R\ge400$ m quedan 4 restricciones activas (todas de R2) y $\sum\beta_i=0$. Por eso "análisis vacío" debe escribirse
  **por familia de restricciones**: R3 está vacío para $R\gtrsim390$ m; R2 depende de la forma de $\Omega$.
* LICQ y condición de segundo orden se verifican en cada caso (`04_*` §2 reporta ambas por cada $R$).
