"""
Modelo (P') de la 2.ª entrega del SDI.

    min_x  f(x) = -F(x)
    s.a.   R1  cotas            x_min <= x_i <= x_max            (4n)
           R2  zona permitida   q_k^T x_i - h_k <= 0, k=1..K     (nK, vacía si Omega es el cuadro)
           R3  alcance LoRa     ||x_i - g||^2 - R^2 <= 0         (n)

Se eliminaron respecto a la 1.ª entrega: pendiente instalable, balance de energía y separación
mínima (informe 2.ª entrega, sec. 1).  El conjunto factible es C^n (convexo y compacto).

VARIABLES DE TRABAJO (escaladas, sec. 5.3 cambio 6):   u = (x - x_c) / sigma_0 ,  x_c = centro del cuadro.
Todas las funciones de esta clase reciben y devuelven magnitudes en u.  `a_fisico` / `a_u` convierten.
Los multiplicadores quedan en las unidades de las restricciones escaladas.

La separación mínima solo se puede reintroducir con par.sep=True (análisis de sensibilidad, sec. 1.4);
por defecto está apagada, como en (P').
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Parametros:
    # ---- región y malla
    L: float = 1000.0                  # lado del cuadro de estudio [m]
    n: int = 10                        # número de sensores
    delta: float = 50.0                # paso de la malla de focos [m]
    vertices: tuple = ()               # polígono convexo (antihorario) de Omega; () = cuadro completo (K=0)
    # ---- detección
    sigma0: float = 50.0               # alcance efectivo de detección [m]
    kappa: float = 0.0                 # atenuación por vegetación (0 = desactivada)
    # ---- comunicaciones
    R: float = 550.0                   # alcance LoRa nodo-gateway [m]  (supuesto: [A COMPLETAR] en el informe)
    gateway: tuple = (500.0, 500.0)    # estación central (interior de Omega)
    # ---- terreno de trabajo: ||grad z|| <= t_max en todo punto
    s_max_deg: float = 25.0            # pendiente máxima con que se construye el terreno
    picos: tuple = ((300.0, 650.0, 250.0, 200.0),   # (cx, cy, altura, sigma) de cada colina
                    (720.0, 300.0, 210.0, 170.0),
                    (500.0, 480.0, 110.0, 140.0))
    z0: float = 1800.0
    tilt: tuple = (0.03, -0.02)
    # ---- riesgo
    alfa: tuple = (0.4, 0.3, 0.2, 0.1)  # pesos (veg, pend, acc, hist)
    # ---- panel solar (solo para comprobar la condicion 1.3; no entra en el modelo)
    P0: float = 0.22                   # consumo base [W]
    gamma: float = 2.0
    c_tx: float = 0.20 / 550.0 ** 2    # [W/m^gamma]: 0.20 W a distancia R
    eta: float = 0.18
    A: float = 0.03                    # area del panel [m^2]
    I_min: float = 100.0               # radiacion minima en la region, peor mes [W/m^2]
    # ---- separacion (solo verificacion a posteriori o sensibilidad)
    d_min: float = 100.0
    sep: bool = False

    @property
    def t_max(self):
        return float(np.tan(np.radians(self.s_max_deg)))


# --------------------------------------------------------------------------
# Terreno: suma de gaussianas escalada para cumplir ||grad z|| <= t_max
# --------------------------------------------------------------------------
POLIGONO_PRINCIPAL = ((180.0, 230.0), (760.0, 120.0), (900.0, 640.0), (330.0, 880.0))   # Omega del caso principal (K=4)


def caso_principal(R=300.0, poligono=True, **kw):
    """Caso principal de la 3.a entrega: alcance R=300 m (con R >~ 390 m el optimo es interior y el analisis de
    multiplicadores queda vacio) y Omega poligonal convexa (K=4, m=90). Los datos son sinteticos."""
    from dataclasses import replace
    par = Parametros(R=float(R), c_tx=0.20 / float(R) ** 2, vertices=POLIGONO_PRINCIPAL if poligono else ())
    return replace(par, **kw) if kw else par


class Terreno:
    def __init__(self, par: Parametros):
        self.par = par
        g = np.linspace(0, par.L, 401)
        X, Y = np.meshgrid(g, g)
        zx, zy = self._raw_grad(X, Y)
        gmax = float(np.hypot(zx, zy).max())
        self.lam = min(1.0, 0.99 * par.t_max / gmax)       # factor de relieve (<1 si hubo que aplanar)

    def _raw(self, x, y):
        p = self.par
        z = p.tilt[0] * x + p.tilt[1] * y
        for cx, cy, h, s in p.picos:
            z = z + h * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
        return z

    def _raw_grad(self, x, y):
        p = self.par
        zx = np.full_like(np.asarray(x, float), p.tilt[0])
        zy = np.full_like(np.asarray(x, float), p.tilt[1])
        for cx, cy, h, s in p.picos:
            e = h * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
            zx = zx - e * (x - cx) / s ** 2
            zy = zy - e * (y - cy) / s ** 2
        return zx, zy

    def z(self, x, y):
        return self.par.z0 + self.lam * self._raw(x, y)

    def grad(self, x, y):
        zx, zy = self._raw_grad(x, y)
        return self.lam * zx, self.lam * zy

    def norma_grad(self, x, y):
        zx, zy = self.grad(x, y)
        return np.hypot(zx, zy)


def capas_riesgo(terreno: Terreno, x, y):
    """Capas normalizadas en [0,1].  veg, acc e hist son sinteticas (las mismas del script
    simulacion_incendios.py); la pendiente sale del terreno: r_pen = ||grad z|| / t_max."""
    g = lambda cx, cy, s: np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
    veg = np.clip(0.2 + 0.8 * g(300, 650, 180) + 0.6 * g(720, 300, 150), 0, 1)
    pen = np.clip(terreno.norma_grad(x, y) / terreno.par.t_max, 0, 1)
    acc = np.exp(-np.abs(y - (150 + 0.4 * x)) / 120.0)
    his = np.clip(g(280, 600, 120) + 0.7 * g(750, 320, 100), 0, 1)
    return {"veg": veg, "pen": pen, "acc": acc, "his": his}


def verificar_supuestos(par: Parametros, terreno: Terreno):
    """Paso 1 de la estrategia (informe 7.5): max||grad z|| <= t_max y A >= (P0+c_tx R^gamma)/(eta I_min)."""
    g = np.linspace(0, par.L, 801)
    X, Y = np.meshgrid(g, g)
    gmax = float(terreno.norma_grad(X, Y).max())
    A_min = (par.P0 + par.c_tx * par.R ** par.gamma) / (par.eta * par.I_min)
    return {"grad_max": gmax, "t_max": par.t_max, "ok_pendiente": gmax <= par.t_max,
            "pend_max_deg": float(np.degrees(np.arctan(gmax))),
            "A_min": A_min, "A": par.A, "ok_panel": par.A >= A_min}


# --------------------------------------------------------------------------
# Problema (P') en variables escaladas
# --------------------------------------------------------------------------
class Problema:
    def __init__(self, par: Parametros = None, P=None, w=None, rho=None):
        self.par = par or Parametros()
        p = self.par
        self.terreno = Terreno(p)
        if P is None:
            c = np.arange(p.delta / 2, p.L, p.delta)
            X, Y = np.meshgrid(c, c)
            P = np.c_[X.ravel(), Y.ravel()]
        self.P = np.asarray(P, float)
        capas = capas_riesgo(self.terreno, self.P[:, 0], self.P[:, 1])
        if w is None:
            a = p.alfa
            w = a[0] * capas["veg"] + a[1] * capas["pen"] + a[2] * capas["acc"] + a[3] * capas["his"]
        self.w = np.asarray(w, float)
        self.W = float(self.w.sum())
        self.rho = capas["veg"] if rho is None else np.asarray(rho, float)
        self.n = p.n
        # --- escalado
        self.s0 = p.sigma0
        self.xc = np.array([p.L / 2, p.L / 2])
        self.Pu = (self.P - self.xc) / self.s0
        self.sigu = 1.0 - p.kappa * self.rho                 # sigma(p)/sigma0
        self.gu = (np.asarray(p.gateway, float) - self.xc) / self.s0
        self.Ru = p.R / self.s0
        self.lo = -p.L / 2 / self.s0
        self.hi = p.L / 2 / self.s0
        self.dmin_u = p.d_min / self.s0
        # --- polígono Omega: semiplanos q_k^T u + h_k <= 0 con q_k unitario
        self.Q = np.zeros((0, 2)); self.hk = np.zeros(0)
        if len(p.vertices):
            V = np.asarray(p.vertices, float)
            qs, hs = [], []
            for a, b in zip(V, np.roll(V, -1, axis=0)):
                e = b - a
                q = np.array([e[1], -e[0]]) / np.linalg.norm(e)    # normal exterior (antihorario)
                qs.append(q); hs.append((q @ self.xc - q @ a) / self.s0)
            self.Q, self.hk = np.array(qs), np.array(hs)
        self.K = len(self.hk)
        if self.K:
            assert np.all(self.g_pts(self.gu[None]) < 0), "el gateway debe estar en el interior de Omega"
        self.pares = [(i, j) for i in range(self.n) for j in range(i + 1, self.n)] if p.sep else []
        self._nombres()

    # ------------------------------------------------------------------ conversiones
    def a_fisico(self, u):
        return np.asarray(u).reshape(-1, 2) * self.s0 + self.xc

    def a_u(self, S):
        return ((np.asarray(S, float) - self.xc) / self.s0).ravel()

    # ------------------------------------------------------------------ objetivo
    def _prob(self, u):
        U = np.asarray(u).reshape(-1, 2)
        d2 = ((self.Pu[:, None, :] - U[None]) ** 2).sum(2)
        P = np.exp(-d2 / (2 * self.sigu[:, None] ** 2))
        return U, P, np.log1p(-np.minimum(P, 1 - 1e-12))

    def F(self, u):
        _, _, Lg = self._prob(u)
        return float((self.w * (1 - np.exp(Lg.sum(1)))).sum() / self.W)

    def f(self, u):
        return -self.F(u)

    def Pdet(self, u):
        """Probabilidad de deteccion en cada punto de la malla."""
        _, _, Lg = self._prob(u)
        return 1 - np.exp(Lg.sum(1))

    def grad_f(self, u):
        U, P, Lg = self._prob(u)
        Q = np.exp(Lg.sum(1)[:, None] - Lg)                      # Q_{-i}(p)
        r = self.Pu[:, None, :] - U[None]                        # r_i = p - x_i
        coef = self.w[:, None] * Q * P / self.sigu[:, None] ** 2
        return -(coef[:, :, None] * r).sum(0).ravel() / self.W

    def hess_f(self, u):
        """Hessiana exacta de f=-F (informe 6.4): bloques 2x2 H_ii y H_ij."""
        n = self.n
        U, P, Lg = self._prob(u)
        tot = Lg.sum(1)
        Q = np.exp(tot[:, None] - Lg)
        r = self.Pu[:, None, :] - U[None]
        s2 = self.sigu ** 2
        cd = self.w[:, None] * Q * P / s2[:, None]
        rr = r[:, :, :, None] * r[:, :, None, :]
        Hd = (cd[:, :, None, None] * (rr / s2[:, None, None, None] - np.eye(2))).sum(0)      # (n,2,2)
        Qij = np.exp(tot[:, None, None] - Lg[:, :, None] - Lg[:, None, :])
        C = self.w[:, None, None] * Qij * P[:, :, None] * P[:, None, :] / (s2[:, None, None] ** 2)
        H = -np.einsum("pij,pia,pjb->iajb", C, r, r)
        for i in range(n):
            H[i, :, i, :] = Hd[i]
        return -H.reshape(2 * n, 2 * n) / self.W

    # ------------------------------------------------------------------ restricciones
    def _nombres(self):
        n = self.n
        nom = []
        for t in ("R1 cota inf. a", "R1 cota inf. b", "R1 cota sup. a", "R1 cota sup. b"):
            nom += [(t, i) for i in range(n)]
        for k in range(self.K):
            nom += [(f"R2 lado {k+1}", i) for i in range(n)]
        nom += [("R3 alcance", i) for i in range(n)]
        nom += [("R4 separación", (i, j)) for i, j in self.pares]
        self.nombres = nom
        self.m = len(nom)

    def g_pts(self, U):
        """g por sensor (sin pares): forma (m1, n)."""
        U = np.asarray(U).reshape(-1, 2)
        box = np.stack([self.lo - U[:, 0], self.lo - U[:, 1], U[:, 0] - self.hi, U[:, 1] - self.hi])
        pol = (self.Q @ U.T + self.hk[:, None]) if self.K else np.zeros((0, len(U)))
        reach = (((U - self.gu) ** 2).sum(1) - self.Ru ** 2)[None]
        return np.vstack([box, pol, reach])

    def g(self, u):
        U = np.asarray(u).reshape(-1, 2)
        v = self.g_pts(U).ravel()
        if self.pares:
            sep = [self.dmin_u ** 2 - ((U[i] - U[j]) ** 2).sum() for i, j in self.pares]
            v = np.r_[v, sep]
        return v

    def jac(self, u):
        n = self.n
        U = np.asarray(u).reshape(-1, 2)
        J = np.zeros((self.m, 2 * n))
        i = np.arange(n)
        J[0 * n + i, 2 * i] = -1.0
        J[1 * n + i, 2 * i + 1] = -1.0
        J[2 * n + i, 2 * i] = 1.0
        J[3 * n + i, 2 * i + 1] = 1.0
        for k in range(self.K):
            r0 = (4 + k) * n
            J[r0 + i, 2 * i] = self.Q[k, 0]
            J[r0 + i, 2 * i + 1] = self.Q[k, 1]
        r0 = (4 + self.K) * n
        d = 2 * (U - self.gu)
        J[r0 + i, 2 * i] = d[:, 0]
        J[r0 + i, 2 * i + 1] = d[:, 1]
        r0 += n
        for q, (a, b) in enumerate(self.pares):
            dv = -2 * (U[a] - U[b])
            J[r0 + q, 2 * a:2 * a + 2] = dv
            J[r0 + q, 2 * b:2 * b + 2] = -dv
        return J

    def hess_g_mu(self, mu):
        """sum_k mu_k Hess g_k (constante salvo por mu): 2 beta_i I en R3; bloques de R4 si hay pares."""
        n = self.n
        H = np.zeros((2 * n, 2 * n))
        r0 = (4 + self.K) * n
        for i in range(n):
            H[2 * i:2 * i + 2, 2 * i:2 * i + 2] += 2 * mu[r0 + i] * np.eye(2)
        r0 += n
        for q, (a, b) in enumerate(self.pares):
            m_ = mu[r0 + q]
            for (s1, s2), sg in (((a, a), 1), ((b, b), 1), ((a, b), -1), ((b, a), -1)):
                H[2 * s1:2 * s1 + 2, 2 * s2:2 * s2 + 2] += -2 * m_ * sg * np.eye(2)
        return H

    def viol(self, u):
        return max(0.0, float(np.max(self.g(u))))

    # ------------------------------------------------------------------ proyeccion sobre C^n
    def proyectar(self, V, iters=2000, tol=1e-13):
        """Proyeccion euclidea sensor por sensor sobre C = caja ∩ semiplanos ∩ disco (Dykstra)."""
        V = np.asarray(V, float).reshape(-1, 2)
        lo, hi, gu, Ru = self.lo, self.hi, self.gu, self.Ru

        def pbox(y):
            return np.clip(y, lo, hi)

        def pdisc(y):
            d = y - gu
            r = np.linalg.norm(d, axis=1, keepdims=True)
            return gu + d * np.minimum(1.0, Ru / np.maximum(r, 1e-300))

        sets = [pbox] + [(lambda y, q=q, h=h: y - np.maximum(y @ q + h, 0)[:, None] * q)
                         for q, h in zip(self.Q, self.hk)] + [pdisc]
        x = V.copy()
        inc = [np.zeros_like(V) for _ in sets]
        for _ in range(iters):
            x0 = x.copy()
            cambio_inc = 0.0
            for j, pj in enumerate(sets):
                y = x + inc[j]
                x = pj(y)
                nuevo = y - x
                cambio_inc = max(cambio_inc, float(np.abs(nuevo - inc[j]).max()))
                inc[j] = nuevo
            # Dykstra puede dejar x quieto varias barridas mientras los incrementos aun evolucionan:
            # solo se para cuando x Y los incrementos se estabilizan.
            if np.abs(x - x0).max() < tol and cambio_inc < tol:
                break
        return x.ravel()

    # ------------------------------------------------------------------ verificacion posterior
    def delta_min(self, u):
        U = self.a_fisico(u)
        d = np.linalg.norm(U[:, None] - U[None], axis=2) + np.eye(len(U)) * 1e18
        return float(d.min())

    def region_C(self, X, Y):
        """Mascaras (en coordenadas fisicas) de donde UN sensor es factible."""
        p = self.par
        U1 = (X - self.xc[0]) / self.s0
        U2 = (Y - self.xc[1]) / self.s0
        caja = (U1 >= self.lo) & (U1 <= self.hi) & (U2 >= self.lo) & (U2 <= self.hi)
        alc = (U1 - self.gu[0]) ** 2 + (U2 - self.gu[1]) ** 2 <= self.Ru ** 2
        pol = np.ones_like(caja)
        for q, h in zip(self.Q, self.hk):
            pol &= (q[0] * U1 + q[1] * U2 + h) <= 0
        return {"caja": caja, "pol": pol, "alc": alc, "C": caja & pol & alc}

    def Pdet_en(self, u, pts, rho_pts):
        """Pdet en puntos arbitrarios (para pintar mapas finos)."""
        U = np.asarray(u).reshape(-1, 2)
        Pp = (pts - self.xc) / self.s0
        sg = 1.0 - self.par.kappa * rho_pts
        d2 = ((Pp[:, None, :] - U[None]) ** 2).sum(2)
        return 1 - np.prod(1 - np.exp(-d2 / (2 * sg[:, None] ** 2)), axis=1)
