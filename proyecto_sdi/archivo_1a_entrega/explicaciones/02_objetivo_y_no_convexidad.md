# Etapa 3: función objetivo, gradiente y no convexidad

## 1. Definición

$$F(x) = \frac1W \sum_{p\in P} w(p)\Big[1 - \prod_{i=1}^{n}\big(1 - P_i(p)\big)\Big], \qquad
P_i(p) = \exp\!\Big(-\frac{\|p - x_i\|^2}{2\sigma(p)^2}\Big)$$

**Interpretación probabilística.** Si un incendio empieza en $p$ y el sensor $i$ lo detecta con
probabilidad $P_i(p)$ de forma independiente, $\prod_i(1-P_i)$ es la probabilidad de que *ninguno*
lo detecte. $F$ es la probabilidad media de detección ponderada por riesgo.

## 2. Gradiente analítico (paso necesario para N&W cap. 3 y 17)

Para el sensor $i$, derivando $\prod_j (1-P_j)$ respecto a $x_i$ solo sobrevive el factor $j=i$:

$$\frac{\partial}{\partial x_i}\Big[1-\prod_j(1-P_j)\Big] = \Big[\prod_{j\neq i}(1-P_j)\Big]\frac{\partial P_i}{\partial x_i},
\qquad \frac{\partial P_i}{\partial x_i} = P_i(p)\,\frac{p - x_i}{\sigma(p)^2}$$

$$\boxed{\nabla_{x_i}F = \frac1W\sum_p w(p)\Big[\prod_{j\ne i}(1-P_j(p))\Big]P_i(p)\,\frac{p-x_i}{\sigma(p)^2}}$$

**Verificación (N&W §8.1).** `test_gradiente_analitico_vs_diferencias_finitas` compara con diferencias
centrales $\frac{F(x+he_k)-F(x-he_k)}{2h}$ (error $O(h^2)$): coinciden hasta $\sim10^{-9}$.

**Cota del gradiente** (informe §10.2): como $\max_r e^{-r^2/2\sigma^2}\,r/\sigma^2 = e^{-1/2}/\sigma$ y los
pesos $w/W$ suman 1, $\|\nabla_{x_i}F\|\le e^{-1/2}/\sigma_{\min}$. Verificada en `test_cota_del_gradiente`.
Una cota del gradiente implica que $F$ es Lipschitz, lo que respalda la elección de un tanteo de paso acotado.

## 3. Suavidad

$\sigma(p) = \sigma_0(1-\kappa\rho(p))>0$ porque $\kappa<1$ y $\rho\le1$, así que $F\in C^\infty$:
composición de exponenciales y productos.

## 4. $F$ no es cóncava (por qué no basta un método convexo)

**Contraejemplo (informe §3.5a), verificado numéricamente.** Dos puntos $p_A,p_B$ con peso 1 a distancia
$4\sigma_0$, $n=2$.

* $x^a=(p_A,p_B)$ y $x^b=(p_B,p_A)$: $F=1$ en ambos (cada punto tiene un sensor encima, $P=1$).
* Punto medio $x^m$: ambos sensores en $m=(p_A+p_B)/2$, a $2\sigma_0$ de cada punto, $P=e^{-2}$:
  $F(x^m)=1-(1-e^{-2})^2\approx 0.2523$.

Una función cóncava cumpliría $F(x^m)\ge\frac12(F(x^a)+F(x^b))=1$. No ocurre
(`test_contraejemplo_no_concavidad`).

**Hessiana de un término** (informe §3.5a): con $r=p-x_1$,

$$\nabla^2_{x_1}P_1 = P_1\Big(\frac{rr^\top}{\sigma^4} - \frac{I}{\sigma^2}\Big)$$

autovalores $P_1(\|r\|^2/\sigma^4 - 1/\sigma^2)$ (dirección $r$) y $-P_1/\sigma^2$ (perpendicular).
El primero es positivo si $\|r\|>\sigma$: la Hessiana es **indefinida** lejos del centro
(`test_hessiana_de_un_termino_indefinida`, a $r=120$ m con $\sigma_0=50$ m).

**Consecuencias para el método** (N&W §2.1-2.3): sin convexidad, las condiciones de primer orden
($\nabla f=0$ en el caso sin restricciones) son solo **necesarias**; un punto estacionario puede ser
máximo local, mínimo local o silla. Un algoritmo de descenso garantiza convergencia a puntos
estacionarios, no al óptimo global. De ahí el multi-inicio (etapa 5).

## 5. Simetría y múltiples óptimos

Permutar sensores no cambia $F$ (`test_simetria_por_permutacion`), así que todo óptimo con sensores
distintos tiene al menos $n!$ copias equivalentes ($10! = 3\,628\,800$ para $n=10$). No son óptimos
"distintos": es la misma red con otro etiquetado.

## 6. Hallazgo: el objetivo por sí solo no evita sensores apilados

El informe (§6) afirma que un segundo sensor sobre un punto ya cubierto "casi no aumenta" la detección.
Es cierto **en el punto donde ya hay $P\approx1$**, pero $F$ promedia sobre toda la malla, y en las colas
gaussianas $1-(1-P)^2\approx 2P$. Medido (`test_rendimientos_decrecientes_colocalizados`, sensor en el
punto de máximo riesgo):

| Sensores co-localizados | Ganancia marginal de $F$ | Respecto al primero |
|---|---|---|
| 1.º | 0.02577 | 100 % |
| 2.º | 0.01229 | 48 % |
| 3.º | 0.00804 | 31 % |

Hay rendimientos decrecientes (estrictos), pero no despreciables. Por eso la restricción de separación mínima
R4 ($d_{\min}$) **no es redundante**: el modelo de detección independiente la necesita.

## 7. Qué ver en el entorno

Etapa 3: *clic en el mapa* mueve el sensor más cercano. Verás cómo $F$ y la capa $P_{det}$ cambian, y en
el gráfico inferior la violación de cada restricción para tu configuración manual. Mover dos sensores
al mismo punto reproduce el efecto de la sección 6.
