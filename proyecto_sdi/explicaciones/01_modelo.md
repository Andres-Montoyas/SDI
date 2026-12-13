# Etapas 1-4: modelo (P') y sus propiedades

## 1. El problema

$$\min_{x\in\mathbb R^{2n}} f(x)=-F(x)\quad\text{s.a.}\quad x_i\in\mathcal C=\{y:\ x_{\min}\le y\le x_{\max},\ q_k^Ty\le h_k,\ \|y-g\|\le R\}$$

$$F(x)=\frac1W\sum_{p}w(p)\Big[1-\prod_{i}(1-P_i(p))\Big],\qquad P_i(p)=e^{-\|p-x_i\|^2/2\sigma(p)^2}.$$

Restricciones: R1 cotas ($4n$), R2 zona permitida ($nK$, vacía si $\Omega$ es el cuadro), R3 alcance ($n$):
$m=n(K+5)$, es decir **50** con $n=10,K=0$ y **90** con $K=4$ (la 1.ª entrega tenía 125). Verificado en
`test_cuenta_de_restricciones` (igual que el informe 5.4).

### Caso principal de la 3.ª entrega (`caso_principal()` en `sdi/modelo.py`)
* **$R=300$ m.** Con $R\gtrsim390$ m (si $\Omega$ es el cuadro) la restricción de alcance R3 no se activa y sus multiplicadores
  valen 0: **el análisis de multiplicadores respecto de R queda vacío** (ver `02_*` §4 y `04_*` §2). Se eligió 300 m para que
  ese análisis tenga contenido. **Es una elección de escenario, no un dato**: el informe debe decirlo explícitamente.
* **$\Omega$ poligonal convexa, $K=4$**, vértices (antihorarios, en metros) $(180,230),(760,120),(900,640),(330,880)$; el gateway
  $(500,500)$ es interior. $\mathcal C=\{$caja$\}\cap\{q_k^Ty\le h_k\}\cap\{\|y-g\|\le R\}$ sigue siendo convexo, así que la teoría
  no cambia; lo que cambia es **qué restricciones se activan** (aquí también un lado de $\Omega$, el 4). Es sintético, como todo el resto.
* `python app.py --R 550 --rect` recupera el caso base anterior (cuadro completo, R=550) para comparar.

## 2. Qué se eliminó y por qué (informe §1)

| Eliminada | Argumento | Cómo lo comprueba el código |
|---|---|---|
| Pendiente instalable | $\arctan$ creciente: $s(x)\le s_{\max}\iff\|\nabla z\|\le t_{\max}$. El terreno se construye con $\|\nabla z\|\le t_{\max}$, luego la restricción es redundante. | `Terreno` escala el relieve por $\lambda=0.47$ para que $\max\|\nabla z\|=24.8^\circ\le25^\circ$ (`verificar_supuestos`). |
| Balance de energía | Con $A\ge (P_0+c_{tx}R^\gamma)/(\eta I_{\min})$, $P_{sol}\ge\eta AI_{\min}\ge P_{cons}$ en todo punto alcanzable. | $A=0.03\ge A_{\min}=0.0233\ \text{m}^2$. |
| Separación mínima | **Relajación**: $\max_{\mathbb F}F\ge\max_{\mathbb F_{sep}}F$ (Prop. 1) y, si el óptimo ya la cumple, también es óptimo con ella (Prop. 2). | $\delta_{\min}=143.8\text{ m}\ge d_{\min}=100\text{ m}$ en el óptimo del caso principal; `test_proposiciones_1_y_2`. |

Consecuencia clave: $\mathbb F=\mathcal C^n$ es **convexo y compacto** (producto de convexos), tiene interior no vacío
(Slater: el gateway cumple todo con holgura) y la proyección se hace sensor por sensor. La no convexidad del problema
viene **solo** del objetivo.

## 3. Objetivo: derivadas y no concavidad

Gradiente ($Q_{-i}=\prod_{j\ne i}(1-P_j)$, $r_i=p-x_i$): $\nabla_{x_i}F=\frac1W\sum_p w\,Q_{-i}P_i\,r_i/\sigma^2$.
Hessiana por bloques $2\times2$ (informe 6.4):

$$H_{ii}=\tfrac1W\sum_p w\,Q_{-i}\tfrac{P_i}{\sigma^2}\Big(\tfrac{r_ir_i^T}{\sigma^2}-I\Big),\qquad
H_{ij}=-\tfrac1W\sum_p w\,Q_{-ij}\tfrac{P_iP_j}{\sigma^4}\,r_ir_j^T\ (i\ne j).$$

Verificadas con diferencias centrales: error $\sim10^{-11}$ (gradiente) y $\sim10^{-12}$ (Hessiana), simétrica a $10^{-14}$
(`test_gradiente_y_hessiana_vs_diferencias_finitas`; tu informe reporta $3\times10^{-11}$ y $7\times10^{-12}$).

**No concavidad** (informe 4.3): con $n=2$ y dos focos a $4\sigma_0$, $F(x^a)=F(x^b)=1$ y $F(x^m)=1-(1-e^{-2})^2\approx0.252$.
La etapa 3 del visor lo dibuja: $F$ a lo largo del segmento cae a 0.25 mientras la cuerda vale 1.
Los dos puntos KKT que **no** son máximos del informe 6.10 se reproducen en `test_ejemplo_silla_interior`
(Hessiana $\mathrm{diag}(3e^{-2},-e^{-2})$) y `test_ejemplo_sensores_coincidentes` ($d^T\nabla^2F\,d=0.8486$,
$F(m,m)=0.252<F(m\pm0.3e)=0.290$).

## 4. Riesgo
$w(p)=\sum\alpha_kr_k(p)\in[0,1]$, $\alpha=(0.4,0.3,0.2,0.1)$ (supuesto). $r_{veg},r_{acc},r_{hist}$ son sintéticas
(las de `simulacion_incendios.py`); $r_{pen}=\|\nabla z\|/t_{\max}$ sale del terreno (el script usaba una gaussiana).
**Los datos reales (DEM, capas, $R$, $g$, $\Omega$) siguen siendo `[A COMPLETAR]` en tu informe.**
