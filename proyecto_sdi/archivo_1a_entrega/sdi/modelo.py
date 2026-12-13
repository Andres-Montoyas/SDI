"""
Modelo matemático del Sistema de Detección de Incendios (SDI).

Problema (informe, secciones 4-7):

    max_x  F(x) = (1/W) sum_p w(p) [ 1 - prod_i (1 - P_i(p)) ]
    s.a.   g_k(x) <= 0,   k = 1..m          x in R^(2n)

Todas las g_k se escriben ADIMENSIONALES (divididas por una escala natural)
para que el penalizador cuadrático trate igual a todas las restricciones.
Las cotas a_min<=a_i<=a_max se tratan por proyección (ver optimizador.py).
"""
from dataclasses import dataclass
import numpy as np


# --------------------------------------------------------------------------
# Parámetros (supuestos iniciales del informe, sección 5)
# --------------------------------------------------------------------------
@dataclass
class Parametros:
    L: float = 1000.0              # lado del cuadro de estudio [m]
    n: int = 10                    # número de sensores
    delta: float = 50.0            # paso de la malla de focos [m]
    sigma0: float = 50.0           # alcance efectivo de detección [m]
    kappa: float = 0.0             # atenuación por vegetación (0 = off)
    d_min: float = 100.0           # separación mínima [m]  (= 2 sigma0)
    s_max: float = 25.0            # pendiente máxima instalable [grados]
    R: float = 550.0               # alcance LoRa al gateway [m]
    gateway: tuple = (500.0, 480.0)
    zonas_excl: tuple = ((720.0, 730.0, 110.0),)   # (cx, cy, radio): reserva
    alfa: tuple = (0.4, 0.3, 0.2, 0.1)             # pesos veg, pend, acc, hist
    # energía por nodo
    P0: float = 0.22               # consumo base [W]
    gamma: float = 2.0             # exponente de pérdida
    c_tx: float = 0.20 / 550.0**2  # W / m^gamma  (0.20 W a distancia R)
    eta: float = 0.18              # eficiencia del panel
    A: float = 0.02                # área del panel [m^2]
    I0: float = 150.0              # radiación media peor mes, plano [W/m^2]
    sol: tuple = (0.30, 0.20, 1.00)  # dirección (no normalizada) hacia el sol
    # terreno sintético: (cx, cy, altura, sigma)
    picos: tuple = ((300.0, 650.0, 260.0, 170.0),
                    (720.0, 300.0, 220.0, 150.0),
                    (500.0, 480.0, 120.0, 130.0))
    z0: float = 1800.0             # cota base [m s.n.m.]
    tilt: tuple = (0.03, -0.02)    # inclinación regional (dz/dx, dz/dy)


# --------------------------------------------------------------------------
# Terreno analítico z(x, y): suma de gaussianas -> C^infinito, gradiente exacto
# --------------------------------------------------------------------------
class Terreno:
    def __init__(self, par: Parametros):
        self.par = par

    def z(self, x, y):
        p = self.par
        z = p.z0 + p.tilt[0] * x + p.tilt[1] * y
        for cx, cy, h, s in p.picos:
            z = z + h * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
        return z

    def grad(self, x, y):
        p = self.par
        zx = np.full_like(np.asarray(x, float), p.tilt[0])
        zy = np.full_like(np.asarray(x, float), p.tilt[1])
        for cx, cy, h, s in p.picos:
            e = h * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
            zx = zx - e * (x - cx) / s**2
            zy = zy - e * (y - cy) / s**2
        return zx, zy

    def pendiente_deg(self, x, y):
        zx, zy = self.grad(x, y)
        return np.degrees(np.arctan(np.hypot(zx, zy)))

    def factor_solar(self, x, y):
        """f(x) in (0,1]: cos del ángulo entre la normal y el sol, suavizado.
        P_sol = eta*A*I0*f.  Máximo suave con 0.1 (derivable, a diferencia de max)."""
        zx, zy = self.grad(x, y)
        nrm = np.sqrt(1 + zx**2 + zy**2)
        s = np.asarray(self.par.sol, float)
        s = s / np.linalg.norm(s)
        c = (-zx * s[0] - zy * s[1] + s[2]) / nrm
        return 0.5 * (c + 0.1 + np.sqrt((c - 0.1) ** 2 + 1e-3))


# --------------------------------------------------------------------------
# Capas de riesgo (sección 5.2), definidas como funciones de (x, y)
# --------------------------------------------------------------------------
def _g(x, y, cx, cy, s):
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))


def capas_riesgo(terreno: Terreno, x, y):
    veg = np.clip(0.2 + 0.8 * _g(x, y, 300, 650, 180) + 0.6 * _g(x, y, 720, 300, 150), 0, 1)
    pen = np.clip(terreno.pendiente_deg(x, y) / 40.0, 0, 1)
    acc = np.exp(-np.abs(y - (150 + 0.4 * x)) / 120.0)
    his = np.clip(_g(x, y, 280, 600, 120) + 0.7 * _g(x, y, 750, 320, 100), 0, 1)
    return {"veg": veg, "pen": pen, "acc": acc, "his": his}


# --------------------------------------------------------------------------
# Problema completo
# --------------------------------------------------------------------------
class Problema:
    def __init__(self, par: Parametros = None, P=None, w=None, rho=None):
        self.par = par or Parametros()
        self.terreno = Terreno(self.par)
        p = self.par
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
        self.sig = p.sigma0 * (1 - p.kappa * self.rho)         # sigma(p) > 0
        self.gw = np.asarray(p.gateway, float)
        self.n = p.n
        self.lo, self.hi = 0.0, p.L

    # ---------------- objetivo -------------------------------------------
    def Pm(self, S):
        """Matriz N x n con P_i(p) = exp(-||p-x_i||^2 / (2 sigma(p)^2))."""
        d2 = ((self.P[:, None, :] - S[None]) ** 2).sum(2)
        return np.exp(-d2 / (2 * self.sig[:, None] ** 2))

    def Pdet(self, S):
        return 1 - np.prod(1 - self.Pm(S), axis=1)

    def F(self, S):
        return float((self.w * self.Pdet(S)).sum() / self.W)

    def gradF(self, S):
        """dF/dx_i = (1/W) sum_p w(p) prod_{j!=i}(1-P_j) P_i (p-x_i)/sigma^2."""
        A = self.Pm(S)
        G = np.zeros_like(S)
        for i in range(len(S)):
            o = np.prod(np.delete(1 - A, i, axis=1), axis=1)
            G[i] = ((self.w * o * A[:, i] / self.sig**2)[:, None] * (self.P - S[i])).sum(0) / self.W
        return G

    # ---------------- restricciones g(x) <= 0 (adimensionales) ------------
    def _por_sensor(self, S):
        """Restricciones por sensor, forma (m1, n):  pendiente, alcance, energía, zonas."""
        p, T = self.par, self.terreno
        x, y = S[:, 0], S[:, 1]
        filas = []
        filas.append((T.pendiente_deg(x, y) - p.s_max) / p.s_max)                 # R3
        d2 = ((S - self.gw) ** 2).sum(1)
        filas.append((d2 - p.R**2) / p.R**2)                                      # R5
        Pcons = p.P0 + p.c_tx * d2 ** (p.gamma / 2)
        Psol = p.eta * p.A * p.I0 * T.factor_solar(x, y)
        filas.append((Pcons - Psol) / (p.eta * p.A * p.I0))                       # R6
        for cx, cy, r in p.zonas_excl:                                            # R2
            filas.append((r**2 - ((S - np.array([cx, cy])) ** 2).sum(1)) / r**2)
        return np.array(filas)

    def nombres_restricciones(self):
        n = self.n
        nom = ["R3 pendiente"] * n + ["R5 alcance LoRa"] * n + ["R6 energía"] * n
        for k in range(len(self.par.zonas_excl)):
            nom += [f"R2 zona excluida {k+1}"] * n
        nom += ["R4 separación"] * (n * (n - 1) // 2)
        return nom

    def g(self, S):
        """Vector completo g(x) (todas las desigualdades salvo las cotas)."""
        n = len(S)
        sep = []
        for i in range(n):
            for j in range(i + 1, n):
                sep.append((self.par.d_min**2 - ((S[i] - S[j]) ** 2).sum()) / self.par.d_min**2)
        return np.r_[self._por_sensor(S).ravel(), np.array(sep)]

    def g_jac(self, S, h=0.5):
        """g(x) y su Jacobiana J (m x 2n) respecto a x [en metros].
        Analítica: alcance, zonas, separación.  Diferencias finitas centrales
        (Nocedal-Wright §8.1): pendiente y energía (dependen del relieve)."""
        p = self.par
        n = len(S)
        pers = self._por_sensor(S)            # (m1, n)
        m1 = pers.shape[0]
        # gradiente por sensor de cada fila, forma (m1, n, 2)
        Gp = np.zeros((m1, n, 2))
        for k in range(2):                    # FD: se mueven todos los sensores a la vez
            e = np.zeros(2); e[k] = h
            Gp[:, :, k] = (self._por_sensor(S + e) - self._por_sensor(S - e)) / (2 * h)
        # filas analíticas (sobrescriben a la FD)
        Gp[1] = 2 * (S - self.gw) / p.R**2
        for z, (cx, cy, r) in enumerate(p.zonas_excl):
            Gp[3 + z] = -2 * (S - np.array([cx, cy])) / r**2
        npairs = n * (n - 1) // 2
        J = np.zeros((m1 * n + npairs, 2 * n))
        for f in range(m1):
            for i in range(n):
                J[f * n + i, 2 * i:2 * i + 2] = Gp[f, i]
        r = m1 * n
        sep = []
        for i in range(n):
            for j in range(i + 1, n):
                dvec = S[i] - S[j]
                sep.append((p.d_min**2 - (dvec**2).sum()) / p.d_min**2)
                J[r, 2 * i:2 * i + 2] = -2 * dvec / p.d_min**2
                J[r, 2 * j:2 * j + 2] = 2 * dvec / p.d_min**2
                r += 1
        return np.r_[pers.ravel(), np.array(sep)], J

    def viol_max(self, S):
        """Violación máxima de las desigualdades g y de las cotas (adimensional)."""
        v = max(0.0, float(np.max(self.g(S))))
        b = max(0.0, float(max(self.lo - S.min(), S.max() - self.hi))) / self.par.sigma0
        return max(v, b)

    # ---------------- mapas de factibilidad por un solo sensor ------------
    def factibilidad_mapa(self, X, Y):
        """Para cada punto (X,Y): dict de máscaras booleanas 'cumple' por restricción."""
        p, T = self.par, self.terreno
        out = {}
        out["pend"] = T.pendiente_deg(X, Y) <= p.s_max
        d2 = (X - self.gw[0]) ** 2 + (Y - self.gw[1]) ** 2
        out["alc"] = d2 <= p.R**2
        Pcons = p.P0 + p.c_tx * d2 ** (p.gamma / 2)
        Psol = p.eta * p.A * p.I0 * T.factor_solar(X, Y)
        out["ene"] = Pcons <= Psol
        ok = np.ones_like(X, bool)
        for cx, cy, r in p.zonas_excl:
            ok &= (X - cx) ** 2 + (Y - cy) ** 2 >= r**2
        out["zona"] = ok
        out["todas"] = out["pend"] & out["alc"] & out["ene"] & out["zona"]
        return out
