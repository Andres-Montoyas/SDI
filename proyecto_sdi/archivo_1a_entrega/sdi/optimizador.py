"""
Optimizadores del SDI (siguiendo Nocedal & Wright, Numerical Optimization):

  * Penalización cuadrática, cap. 17 (§17.1):
        Q(x; mu) = -F(x) + (mu/2) * sum_k max(0, g_k(x))^2
    se minimiza para mu creciente (mu_0 < mu_1 < ...), cada subproblema
    arrancando del óptimo anterior.
  * Cada subproblema: gradiente proyectado sobre la caja de cotas (§16.7) con
    búsqueda lineal por retroceso y condición de Armijo (§3.1, ec. 3.4 y §3.5).
  * Verificación independiente: SQP (cap. 18) vía SLSQP de SciPy, y residuo KKT
    (cap. 12, Teorema 12.1) con multiplicadores por mínimos cuadrados no negativos.

Variables de trabajo u = x / sigma0 (escalado, informe §10.7).
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize, nnls


@dataclass
class Registro:
    S: np.ndarray      # posiciones (n,2) en metros
    F: float           # objetivo (cobertura ponderada)
    viol: float        # violación máxima de restricciones
    mu: float          # parámetro de penalización vigente
    gnorm: float       # norma del gradiente proyectado (en u)
    paso: float        # longitud de paso aceptada


class Resultado:
    def __init__(self, historia, S):
        self.historia = historia
        self.S = S


def _proyectar(u, prob):
    return np.clip(u, prob.lo / prob.par.sigma0, prob.hi / prob.par.sigma0)


def _Q(prob, u, mu, lam=None):
    """Lagrangiano aumentado para desigualdades (N&W §17.4):
        L_A = -F + sum_k (1/2mu) [ max(0, lam_k + mu g_k)^2 - lam_k^2 ]
    Con lam = 0 es exactamente la penalización cuadrática de §17.1."""
    S = u.reshape(-1, 2) * prob.par.sigma0
    g = prob.g(S)
    lam = 0.0 if lam is None else lam
    return -prob.F(S) + float(np.sum(np.maximum(lam + mu * g, 0.0) ** 2 - lam ** 2) / (2 * mu))


def _gradQ(prob, u, mu, lam=None):
    s0 = prob.par.sigma0
    S = u.reshape(-1, 2) * s0
    g, J = prob.g_jac(S)
    lam = 0.0 if lam is None else lam
    gr = -prob.gradF(S).ravel() + J.T @ np.maximum(lam + mu * g, 0.0)
    return gr * s0                       # regla de la cadena: d/du = sigma0 d/dx


def penalizacion_cuadratica(prob, S0, mus=(1.0, 10.0, 100.0, 1000.0), iters=150,
                            tol=1e-5, c1=1e-4, beta=0.5, alpha_max=50.0):
    """Devuelve Resultado con la trayectoria completa x_0, x_1, ... (todas las iteraciones)."""
    s0 = prob.par.sigma0
    u = _proyectar(np.asarray(S0, float).ravel() / s0, prob)
    hist = []

    def log(u, mu, gn, a):
        S = u.reshape(-1, 2) * s0
        hist.append(Registro(S.copy(), prob.F(S), prob.viol_max(S), mu, gn, a))

    log(u, mus[0], np.nan, 0.0)
    alpha = 1.0
    for mu in mus:
        for _ in range(iters):
            q = _Q(prob, u, mu)
            gr = _gradQ(prob, u, mu)
            gn = float(np.linalg.norm(u - _proyectar(u - gr, prob)))
            if gn < tol:
                break
            alpha = min(alpha * 1.5, alpha_max)           # tanteo creciente
            while alpha > 1e-14:                           # retroceso (Armijo)
                un = _proyectar(u - alpha * gr, prob)
                if _Q(prob, un, mu) <= q + c1 * float(gr @ (un - u)):
                    break
                alpha *= beta
            u = un
            log(u, mu, gn, alpha)
    return Resultado(hist, u.reshape(-1, 2) * s0)


def lagrangiano_aumentado(prob, S0, mu=20.0, externas=10, iters=120, tol=1e-5,
                          c1=1e-4, beta=0.5, alpha_max=50.0, tol_viol=1e-4):
    """Lagrangiano aumentado (N&W Alg. 17.4): minimiza L_A(x; lam, mu) con gradiente
    proyectado + Armijo y actualiza lam_k <- max(0, lam_k + mu g_k).
    Converge con mu FINITO (no hace falta mu -> inf), así que el subproblema
    se mantiene bien condicionado."""
    s0 = prob.par.sigma0
    u = _proyectar(np.asarray(S0, float).ravel() / s0, prob)
    lam = np.zeros(len(prob.g(u.reshape(-1, 2) * s0)))
    hist = []

    def log(u, gn, a):
        S = u.reshape(-1, 2) * s0
        hist.append(Registro(S.copy(), prob.F(S), prob.viol_max(S), mu, gn, a))

    log(u, np.nan, 0.0)
    alpha = 1.0
    for _ in range(externas):
        for _ in range(iters):
            q = _Q(prob, u, mu, lam)
            gr = _gradQ(prob, u, mu, lam)
            gn = float(np.linalg.norm(u - _proyectar(u - gr, prob)))
            if gn < tol:
                break
            alpha = min(alpha * 1.5, alpha_max)
            while alpha > 1e-14:
                un = _proyectar(u - alpha * gr, prob)
                if _Q(prob, un, mu, lam) <= q + c1 * float(gr @ (un - u)):
                    break
                alpha *= beta
            u = un
            log(u, gn, alpha)
        g = prob.g(u.reshape(-1, 2) * s0)
        lam = np.maximum(lam + mu * g, 0.0)             # actualización de multiplicadores
        if prob.viol_max(u.reshape(-1, 2) * s0) < tol_viol and gn < 10 * tol:
            break
    r = Resultado(hist, u.reshape(-1, 2) * s0)
    r.lam = lam
    return r


def refinar_slsqp(prob, S0, maxiter=300):
    """SQP (cap. 18) con SLSQP: referencia independiente para comparar."""
    s0 = prob.par.sigma0

    def f(u):
        return -prob.F(u.reshape(-1, 2) * s0)

    def df(u):
        return -prob.gradF(u.reshape(-1, 2) * s0).ravel() * s0

    def c(u):
        return -prob.g(u.reshape(-1, 2) * s0)

    def dc(u):
        _, J = prob.g_jac(u.reshape(-1, 2) * s0)
        return -J * s0

    b = [(prob.lo / s0, prob.hi / s0)] * (2 * len(S0))
    r = minimize(f, np.asarray(S0, float).ravel() / s0, jac=df, bounds=b, method="SLSQP",
                 constraints=[{"type": "ineq", "fun": c, "jac": dc}],
                 options={"maxiter": maxiter, "ftol": 1e-10})
    return r.x.reshape(-1, 2) * s0, r


def kkt(prob, S, tol_act=1e-2):
    """Residuo KKT (min f=-F, g<=0), en variables u.
        grad f + sum_k lam_k grad g_k = 0,  lam >= 0,  lam_k g_k = 0
    Se toma el conjunto activo {g_k >= -tol_act} y lam se obtiene por NNLS."""
    s0 = prob.par.sigma0
    g, J = prob.g_jac(S)
    gf = -prob.gradF(S).ravel() * s0
    Ju = J * s0
    act = np.where(g >= -tol_act)[0]
    # variables libres: las que no están pegadas a una cota
    libre = np.ones(S.size, bool)
    flat = S.ravel()
    libre[(flat <= prob.lo + 1e-6) | (flat >= prob.hi - 1e-6)] = False
    if len(act) == 0:
        res = np.linalg.norm(gf[libre])
        lam = np.zeros(0)
    else:
        lam, _ = nnls(Ju[act][:, libre].T, -gf[libre])
        res = np.linalg.norm(gf[libre] + Ju[act][:, libre].T @ lam)
    return {"residuo": float(res), "rel": float(res / max(np.linalg.norm(gf[libre]), 1e-12)),
            "activas": act, "lam": lam, "g": g,
            "compl": float(np.max(np.abs(lam * g[act]))) if len(act) else 0.0}


# --------------------------------------------------------------------------
# Inicializaciones
# --------------------------------------------------------------------------
def uniforme(prob):
    n, L = prob.n, prob.par.L
    cols = int(np.ceil(np.sqrt(n * 1.0)))
    filas = int(np.ceil(n / cols))
    pts = [((c + 0.5) * L / cols, (r + 0.5) * L / filas) for r in range(filas) for c in range(cols)]
    return np.array(pts[:n], float)


def kmeans_ponderado(prob, rng, iters=40):
    """Lloyd ponderado por w(p) con semillas tipo k-means++ (informe §10.6)."""
    P, w, n = prob.P, prob.w, prob.n
    c = [P[rng.choice(len(P), p=w / w.sum())]]
    for _ in range(n - 1):
        d2 = np.min(((P[:, None] - np.array(c)[None]) ** 2).sum(2), axis=1)
        pr = w * d2
        c.append(P[rng.choice(len(P), p=pr / pr.sum())])
    C = np.array(c)
    for _ in range(iters):
        lab = np.argmin(((P[:, None] - C[None]) ** 2).sum(2), axis=1)
        for k in range(n):
            m = lab == k
            if m.any():
                C[k] = (w[m, None] * P[m]).sum(0) / w[m].sum()
    return C
