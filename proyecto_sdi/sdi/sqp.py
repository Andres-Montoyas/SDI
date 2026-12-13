"""
SQP con busqueda lineal sobre la funcion de merito l1 (N&W cap. 18, Alg. 18.3 + Proc. 18.2).
Implementacion propia: no se usa SLSQP ni ningun solver de PNL.

Problema (en variables escaladas u):   min f(u)   s.a.  g(u) <= 0.

Cada iteracion:
  1. QP:  min_d  grad f^T d + 1/2 d^T B d    s.a.  g(u) + J(u) d <= 0     -> d_k y multiplicadores mu_k >= 0.
  2. Merito l1:  phi(u; nu) = f(u) + nu * sum_k max(0, g_k(u));  nu >= ||mu||_inf (N&W 18.3.2).
  3. Busqueda lineal con retroceso (Armijo): phi(u + a d) <= phi(u) + eta a D,  D = grad f^T d - nu sum max(0,g).
  4. B_{k+1}: BFGS amortiguado de Powell (Proc. 18.2) sobre la Lagrangiana  L = f + mu^T g,
        o bien Hessiana exacta  hess f + sum mu_k hess g_k  corregida a definida positiva (hessiana='exacta').

El QP (B definida positiva) se resuelve por su DUAL, que es un QP con cotas mu >= 0:
        min_{mu>=0}  1/2 mu^T (J B^-1 J^T) mu + (J B^-1 grad f - g)^T mu ,    d = -B^-1 (grad f + J^T mu)
con L-BFGS-B y un pulido por conjunto activo.  (Alternativa de N&W cap. 16: metodo de conjunto activo primal.)

Parada (KKT, informe 6.5):  ||grad f + J^T mu||_inf <= tol,  max(0,g) <= tol_viol,  max|mu_k g_k| <= tol.
"""
from dataclasses import dataclass, field
import time
import numpy as np
from scipy.linalg import cho_solve, cholesky
from scipy.optimize import minimize


@dataclass
class Iter:
    u: np.ndarray
    f: float
    estac: float        # ||grad f + J^T mu||_inf
    viol: float         # max(0, max g)
    compl: float        # max |mu_k g_k|
    alpha: float        # paso de la busqueda lineal
    nu: float           # parametro de penalizacion del merito
    paso: float         # ||u_{k+1} - u_k||_inf
    n_act: int          # restricciones activas (g >= -1e-6 y mu > 0)
    amort: float        # theta del BFGS amortiguado (1 = sin amortiguar)


@dataclass
class ResultadoSQP:
    u: np.ndarray
    mu: np.ndarray
    historia: list
    estado: str
    n_iter: int
    n_eval_f: int
    n_eval_g: int
    tiempo: float
    metodo: str = "SQP-BFGS"


def _cholesky_seguro(B):
    """Cholesky con desplazamiento de seguridad: si B pierde la definicion positiva por redondeo
    (p. ej. con multiplicadores muy grandes), se suma tau*I con tau creciente."""
    tau = 0.0
    I = np.eye(len(B))
    for _ in range(14):
        try:
            return (cholesky(B + tau * I, lower=True), True)
        except np.linalg.LinAlgError:
            tau = max(10 * tau, 1e-12 * max(1.0, float(np.abs(B).max())))
    raise np.linalg.LinAlgError("B no se pudo hacer definida positiva")


def resolver_qp(B, c, A, g, mu0=None):
    """min c^T d + 1/2 d^T B d  s.a.  g + A d <= 0.  Devuelve d, mu."""
    Lc = _cholesky_seguro(B)
    Binv_c = cho_solve(Lc, c)
    W = cho_solve(Lc, A.T)                                  # B^-1 A^T   (n x m)
    Q = A @ W
    q = A @ Binv_c - g
    m = len(g)

    def fun(mu):
        Qm = Q @ mu
        return 0.5 * mu @ Qm + q @ mu, Qm + q

    x0 = np.zeros(m) if mu0 is None else mu0
    r = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * m,
                 options=dict(maxiter=4000, ftol=1e-16, gtol=1e-13, maxcor=30, maxfun=20000))
    mu = r.x
    # pulido: con el conjunto activo identificado se resuelve exactamente Q_aa mu_a = -q_a
    act = np.where((mu > 1e-11))[0]
    d = -(Binv_c + W @ mu)
    if 0 < len(act) <= A.shape[1]:
        try:
            Qa = Q[np.ix_(act, act)]
            mua = np.linalg.lstsq(Qa, -q[act], rcond=1e-12)[0]
            if np.all(mua >= -1e-14):
                mu2 = np.zeros(m); mu2[act] = np.maximum(mua, 0)
                d2 = -(Binv_c + W @ mu2)
                if np.max(g + A @ d2) <= max(1e-10, np.max(g + A @ d) + 1e-12):
                    mu, d = mu2, d2
        except np.linalg.LinAlgError:
            pass
    elif len(act) == 0:
        d = -Binv_c
    return d, mu


def _definida_positiva(H, delta=1e-4):
    """Desplaza la Hessiana por tau*I para que lambda_min >= delta (N&W 3.4 / 6.3: correccion de inercia)."""
    H = 0.5 * (H + H.T)
    lmin = np.linalg.eigvalsh(H)[0]
    tau = max(0.0, delta - lmin)
    return H + tau * np.eye(len(H)), tau


def sqp(prob, u0, hessiana="bfgs", tol=1e-6, tol_viol=1e-9, max_iter=400, eta=1e-4, tau_ls=0.5,
        b0=0.05, delta_pd=1e-4, guardar=True, soc=True):
    """hessiana: 'bfgs' (amortiguado, Proc. 18.2) o 'exacta' (Hessiana de la Lagrangiana, corregida)."""
    t0 = time.perf_counter()
    u = np.asarray(u0, float).copy()
    n2 = len(u)
    n_f = n_g = n_soc = n_reinicios = 0
    B = b0 * np.eye(n2)
    mu = np.zeros(prob.m)
    nu = 0.0
    hist = []
    estado = "max_iter"
    primera = True
    f = prob.f(u); gf = prob.grad_f(u); g = prob.g(u); J = prob.jac(u); n_f += 1; n_g += 1
    for k in range(max_iter):
        if hessiana == "exacta":
            B, _ = _definida_positiva(prob.hess_f(u) + prob.hess_g_mu(mu), delta_pd)
        d, mu_new = resolver_qp(B, gf, J, g, mu0=mu)
        mu = mu_new
        # ---- test de parada (KKT en u con los multiplicadores del QP)
        estac = float(np.abs(gf + J.T @ mu).max())
        viol = max(0.0, float(g.max()))
        compl = float(np.abs(mu * g).max())
        n_act = int(((g >= -1e-6) & (mu > 1e-10)).sum())
        if estac <= tol and viol <= tol_viol and compl <= tol:
            hist.append(Iter(u.copy(), f, estac, viol, compl, 0.0, nu, 0.0, n_act, 1.0))
            estado = "convergio (KKT)"
            break
        # ---- merito l1
        nu = max(nu, float(np.abs(mu).max()) + 1e-3)
        sg = float(np.maximum(g, 0).sum())
        D = float(gf @ d) - nu * sg
        phi0 = f + nu * sg
        alpha = 1.0
        primer_intento = True
        while True:
            un = u + alpha * d
            fn = prob.f(un); gn_ = prob.g(un); n_f += 1; n_g += 1
            phin = fn + nu * float(np.maximum(gn_, 0).sum())
            if phin <= phi0 + eta * alpha * D or alpha < 1e-12:
                break
            if primer_intento and soc:
                # Correccion de segundo orden (N&W 15.5 / 18.3): contra el efecto Maratos se vuelve a resolver el QP
                # con g(u+d) - J d en lugar de g(u); el paso corregido d' cumple g(u+d) + J (d' - d) <= 0.
                primer_intento = False
                try:
                    d2, mu2 = resolver_qp(B, gf, J, gn_ - J @ d, mu0=mu)
                    u2 = u + d2
                    f2 = prob.f(u2); g2 = prob.g(u2); n_f += 1; n_g += 1
                    if f2 + nu * float(np.maximum(g2, 0).sum()) <= phi0 + eta * D:
                        d, mu, un, fn, gn_ = d2, mu2, u2, f2, g2
                        n_soc += 1
                        break
                except np.linalg.LinAlgError:
                    pass
            primer_intento = False
            alpha *= tau_ls
        if alpha < 1e-12 and hessiana == "bfgs" and n_reinicios < 5:
            # la aproximacion B se degradó: se reinicia (N&W 6.1: BFGS puede reiniciarse con B = beta I)
            B = b0 * np.eye(n2); primera = True; n_reinicios += 1
            continue
        if alpha < 1e-12:
            hist.append(Iter(u.copy(), f, estac, viol, compl, alpha, nu, 0.0, n_act, 1.0))
            estado = "paso minimo (sin descenso del merito)"
            break
        s = un - u
        gfn = prob.grad_f(un); Jn = prob.jac(un)
        theta = 1.0
        if hessiana == "bfgs":
            y = gfn - gf + (Jn - J).T @ mu                   # grad_u L(u+,mu) - grad_u L(u,mu)
            if primera:                                      # escala inicial (N&W 6.20)
                sy, yy = float(s @ y), float(y @ y)
                if sy > 1e-14 and yy > 0:
                    B = (yy / sy) * np.eye(n2)
                primera = False
            sBs = float(s @ B @ s)
            sy = float(s @ y)
            theta = 1.0 if sy >= 0.2 * sBs else 0.8 * sBs / (sBs - sy)
            r = theta * y + (1 - theta) * (B @ s)
            if float(s @ r) > 1e-16:
                Bs = B @ s
                B = B - np.outer(Bs, Bs) / sBs + np.outer(r, r) / float(s @ r)
        hist.append(Iter(u.copy(), f, estac, viol, compl, alpha, nu, float(np.abs(s).max()), n_act, theta))
        u, f, gf, g, J = un, fn, gfn, gn_, Jn
    else:
        # se agoto el limite: registra el ultimo punto
        estac = float(np.abs(gf + J.T @ mu).max())
        hist.append(Iter(u.copy(), f, estac, max(0.0, float(g.max())), float(np.abs(mu * g).max()),
                         0.0, nu, 0.0, 0, 1.0))
    res = ResultadoSQP(u, mu, hist, estado, len(hist) - 1, n_f, n_g, time.perf_counter() - t0,
                       "SQP-BFGS" if hessiana == "bfgs" else "SQP-Hess.exacta")
    res.n_reinicios = n_reinicios
    res.n_soc = n_soc                                          # veces que la correccion de segundo orden aceptó el paso
    return res
