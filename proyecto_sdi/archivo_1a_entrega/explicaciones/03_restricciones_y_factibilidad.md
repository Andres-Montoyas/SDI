# Etapa 4: restricciones, conjunto factible y existencia de solución

## 1. Problema completo

$$\min_{x\in\mathbb R^{2n}} f(x) = -F(x) \quad \text{s.a.}\quad g_k(x)\le 0,\ k=1,\dots,m,\qquad 0\le a_i,b_i\le L$$

Las cotas se tratan por **proyección** (sección 4 del archivo `04_algoritmo.md`); las demás se escriben
adimensionales (`sdi/modelo.py`):

| Código | Forma $g(x)\le0$ | Cantidad | Origen de la no linealidad |
|---|---|---|---|
| R2 zona | $\dfrac{r^2 - \|x_i - c\|^2}{r^2}$ | $n$ por zona excluida | distancia² (cóncava) |
| R3 pendiente | $\dfrac{s(x_i)-s_{\max}}{s_{\max}}$ | $n$ | relieve $z$ |
| R4 separación | $\dfrac{d_{\min}^2-\|x_i-x_j\|^2}{d_{\min}^2}$, $i<j$ | $n(n-1)/2$ | distancia² |
| R5 alcance LoRa | $\dfrac{\|x_i-g\|^2-R^2}{R^2}$ | $n$ | distancia² (convexa) |
| R6 energía | $\dfrac{P_{cons}(x_i)-P_{sol}(x_i)}{\eta A I_0}$ | $n$ | $\|x-g\|^\gamma$ y relieve |

Con $n=10$ y una zona excluida: $m = 10+10+10+10+45 = 85$ desigualdades, más $4n=40$ cotas.
El informe cuenta 125 porque suma también las $4n=40$ cotas; aquí esas 40 se tratan por proyección y no
entran en $g$ (`test_numero_de_restricciones` fija la cuenta del código: $4n + n(n-1)/2 = 85$ para $n=10$).

## 2. Por qué dividir por una escala

El penalizador cuadrático (N&W §17.1) suma $\max(0,g_k)^2$. Si una $g_k$ estuviera en metros² y otra en
grados, una dominaría el término numéricamente y el parámetro $\mu$ no tendría significado único. Al
dividir cada $g_k$ por su escala natural, una violación de $0.01$ significa "1 % de la escala" en todas.

## 3. Geometría del conjunto factible $\mathbb F$

| Propiedad | ¿Se cumple? | Razón |
|---|---|---|
| Cerrado | Sí | intersección de $\{g_k\le0\}$ con $g_k$ continua |
| Acotado | Sí | las cotas lo contienen en $[0,L]^{2n}$ |
| **Compacto** | Sí | cerrado y acotado en $\mathbb R^{2n}$ |
| **Convexo** | **No** | R4 es el complemento de una bola |
| No vacío | Depende de los datos | ver sección 5 |

**Existencia (Weierstrass).** $F$ es continua y $\mathbb F$ es compacto y no vacío, luego $F$ alcanza
su máximo global en $\mathbb F$. (Teorema estándar; N&W lo da por supuesto al hablar de "solución" en §2.1.)

**No convexidad de $\mathbb F$** (informe §3.5b; `test_conjunto_factible_no_convexo`). Sean $q\in\Omega$ y
$e$ unitario. Las configuraciones $(q,\,q+d_{\min}e)$ y $(q+d_{\min}e,\,q)$ son factibles, pero su punto
medio pone $x_1=x_2$ (separación $0<d_{\min}$). La función $g_{ij}=d_{\min}^2-\|x_i-x_j\|^2$ es cóncava y
$\{g_{ij}\le0\}$ es el complemento de una bola.

**Consecuencia (N&W cap. 12).** Con $\mathbb F$ no convexo y $F$ no cóncava, las condiciones KKT son
**necesarias** (bajo una calificación de restricciones) pero **no suficientes**: pueden existir
puntos KKT que no son óptimos globales.

## 4. Calificación de restricciones (LICQ)

N&W §12.2-12.4: las condiciones KKT valen en un óptimo local $x^*$ si se cumple una calificación de
restricciones. **LICQ**: los gradientes de las restricciones *activas* en $x^*$ son linealmente
independientes. En este problema las restricciones activas están **desacopladas por sensor** (cada
$g_k$ de R2, R3, R5, R6 depende de un solo $x_i$, es decir, de un bloque de 2 variables), así que LICQ
se cumple de forma natural salvo en una degeneración: dos restricciones de un mismo sensor con
gradientes paralelos (p. ej. R3 y R6 activas en un punto donde $\nabla s \parallel \nabla P_{sol}$).
En el óptimo obtenido solo hay 10 restricciones activas, una por sensor (R3), así que LICQ se
cumple trivialmente (diez gradientes con soporte en bloques disjuntos, cada uno no nulo).

## 5. ¿Es $\mathbb F$ no vacío? (informe §8.2)

Con separación $d_{\min}$, el empaquetamiento hexagonal da $\;n \lesssim \dfrac{2A_s}{\sqrt3\,d_{\min}^2}$,
donde $A_s$ es el área donde *un* sensor cumple R2, R3, R5 y R6.
El mapa de la etapa 4 muestra que $A_s \approx 31\,\%$ de $1\ \text{km}^2$, es decir $3.1\times10^5\ \text{m}^2$:

$$n \lesssim \frac{2\,(3.1\times10^5)}{\sqrt3\,(100)^2} \approx 36 \ \ge\ 10 = n$$

(`test_region_factible_no_vacia_y_cabe_n`). Es una cota de orden de magnitud, no una prueba exacta,
pero el hecho de que el optimizador llegue a $\text{viol}\approx 10^{-11}$ con $n=10$ confirma que
$\mathbb F\ne\emptyset$ con holgura.

## 6. Qué ver en el entorno

Etapa 4, capas: *Factible (todas)*, *R3 pendiente*, *R5 alcance*, *R6 energía*, *R2 zona*. Los círculos
discontinuos de radio $d_{\min}/2$ alrededor de cada sensor muestran R4: dos sensores respetan la
separación si sus círculos no se solapan. El gráfico inferior cuantifica el porcentaje de región
factible por restricción y la violación de tu configuración manual (de la etapa 3).

**Hallazgo:** en el terreno de prueba, la pendiente (R3) es la restricción más fuerte: solo el 45 % de
la región es instalable por ella, y es la que termina activa en el óptimo.
