"""
Puntos interiores primal-dual con Hessiana exacta (N&W cap. 19; informe 7.2.2).

Problema:  min f(u)  s.a.  g(u) <= 0   (m desigualdades).
Con holguras s > 0:  g(u) + s = 0 y barrera  f(u) - tau * sum_k ln s_k.

Condiciones KKT perturbadas (N&W 19.5 con el signo de nuestra convencion g <= 0, mu >= 0):
    r_d = grad f + J^T mu          = 0
    r_c = M S e - tau e            = 0     (M = diag(mu), S = diag(s), mu, s > 0)
    r_p = g(u) + s                 = 0
Paso de Newton (Alg. 19.2):
    [ W    0    J^T ] [du ]       [ r_d ]
    [ 0    M    S   ] [ds ] = -   [ r_c ] ,     W = hess f + sum mu_k hess g_k (exacta)
    [ J    I    0   ] [dmu]       [ r_p ]
Eliminando ds y dmu queda el sistema condensado de n x n (aqui 20 x 20):
    (W + J^T Sigma J) du = -r_d - J^T [ (tau - mu*s + mu*r_p) / s ],     Sigma = diag(mu / s).
    ds  = -r_p - J du ;     dmu = (tau - mu*s - mu*ds) / s.
Como f no es convexa, W puede ser indefinida: se corrige la inercia sumando delta*I hasta que la
matriz condensada sea definida positiva (N&W 19.3), lo que garantiza que du es de descenso del merito.

Globalizacion: funcion de merito  phi(u,s) = f - tau sum ln s + nu ||g + s||_2  (N&W 19.?), busqueda lineal de
Armijo con el paso a la frontera  s + a ds >= (1 - tf) s  (tf = 0.995). Pasos distintos para (u,s) y mu.
Parametro de barrera: estrategia monotona de Fiacco-McCormick: se resuelve el subproblema hasta
E_tau <= 10 tau y se actualiza  tau <- max(tol/1000, min(0.2 tau, tau^1.5)).
"""
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from .sqp import Iter, ResultadoSQP


def _paso_frontera(v, dv, tf):
    """Mayor a en (0,1] con v + a dv >= (1 - tf) v."""
    neg = dv < 0
    if not neg.any():
        return 1.0
    return float(min(1.0, np.min(-tf * v[neg] / dv[neg])))


def punto_interior(prob, u0, tol=1e-6, max_iter=300, tau0=0.1, s0=0.1, tf=0.995,
                   eta=1e-4, rho=0.1, esc=100.0):
    t0 = time.perf_counter()
    u = np.asarray(u0, float).copy()
    n2, m = len(u), prob.m
    # Escalado del objetivo (N&W 19.? "scaling"): f~ = esc * f, de modo que ||grad f~|| sea O(1) y tau0 = 0.1 tenga
    # sentido frente a la barrera. Los multiplicadores internos son mu~ = esc * mu; se reportan mu = mu~/esc.
    f = esc * prob.f(u); gf = esc * prob.grad_f(u); g = prob.g(u); J = prob.jac(u)
    n_f, n_g = 1, 1
    s = np.maximum(-g, s0)                               # holguras estrictamente positivas
    tau = tau0
    mu = tau / s
    nu = 1.0
    delta_prev = 0.0
    hist, estado, fallos = [], "max_iter", 0
    kap = 1e10
    for k in range(max_iter):
        rd = gf + J.T @ mu
        rp = g + s
        rc = mu * s
        E0 = max(np.abs(rd).max(), np.abs(rp).max() * esc, np.abs(rc).max()) / esc       # error del problema original (tau = 0), sin escala
        viol = max(0.0, float(g.max()))
        hist.append(Iter(u.copy(), f / esc, float(np.abs(rd).max()) / esc, viol, float(np.abs(mu * g).max()) / esc,
                         0.0, nu, 0.0, int((mu > s).sum()), tau))
        if E0 <= tol and tau <= tol / 1000 * (1 + 1e-9):          # KKT del problema original y barrera en su piso
            estado = "convergio (KKT)"
            break
        # --- actualizacion monotona de tau (Fiacco-McCormick)
        while max(np.abs(rd).max(), np.abs(rp).max(), np.abs(rc - tau).max()) <= 10 * tau and tau > tol / 1000:
            tau = max(tol / 1000, min(0.2 * tau, tau ** 1.5))
        # --- sistema condensado con correccion de inercia
        W = esc * prob.hess_f(u) + prob.hess_g_mu(mu)
        Sig = mu / s
        Hc = W + J.T @ (Sig[:, None] * J)
        Hc = 0.5 * (Hc + Hc.T)
        rhs = -rd - J.T @ ((tau - rc + mu * rp) / s)
        delta = 0.0 if delta_prev == 0.0 else max(1e-4, delta_prev / 3)
        while True:
            try:
                cf = cho_factor(Hc + delta * np.eye(n2), lower=True)
                break
            except np.linalg.LinAlgError:
                delta = 1e-4 if delta == 0.0 else 10 * delta
                if delta > 1e12:
                    raise
        delta_prev = delta
        du = cho_solve(cf, rhs)
        ds = -rp - J @ du
        dmu = (tau - rc - mu * ds) / s
        a_s = _paso_frontera(s, ds, tf)
        a_mu = _paso_frontera(mu, dmu, tf)
        # --- merito y busqueda lineal
        nrp = float(np.linalg.norm(rp))
        gphi = float(gf @ du - tau * (ds / s).sum())
        curv = float(du @ (W @ du) + ds @ (Sig * ds))
        if nrp > 1e-14:
            nu = max(nu, (gphi + 0.5 * max(curv, 0.0)) / ((1 - rho) * nrp))
        D = gphi - nu * nrp
        phi0 = f - tau * np.log(s).sum() + nu * nrp
        alpha = a_s
        ok = False
        for _ in range(60):
            un, sn = u + alpha * du, s + alpha * ds
            fn = esc * prob.f(un); gn_ = prob.g(un); n_f += 1; n_g += 1
            phin = fn - tau * np.log(sn).sum() + nu * float(np.linalg.norm(gn_ + sn))
            if phin <= phi0 + eta * alpha * D:
                ok = True
                break
            alpha *= 0.5
        if not ok:
            fallos += 1
            if fallos > 6:
                estado = "paso minimo (sin descenso del merito)"
                break
            delta_prev = max(1e-3, 10 * delta_prev)       # mas correccion de inercia en la siguiente iteracion
            continue
        s_old = s
        u, s, f = un, sn, fn
        mu = mu + a_mu * dmu
        mu = np.clip(mu, tau / (kap * s), kap * tau / s)  # salvaguarda: mu s en [tau/kap, kap tau]
        gf = esc * prob.grad_f(u); J = prob.jac(u); g = gn_
        hist[-1].alpha = alpha
        hist[-1].paso = float(np.abs(alpha * du).max())
        hist[-1].amort = tau
    else:
        pass
    # registro final (si no convergio)
    if estado != "convergio (KKT)":
        rd = gf + J.T @ mu
        hist.append(Iter(u.copy(), f / esc, float(np.abs(rd).max()) / esc, max(0.0, float(g.max())),
                         float(np.abs(mu * g).max()) / esc, 0.0, nu, 0.0, int((mu > s).sum()), tau))
    return ResultadoSQP(u, mu / esc, hist, estado, len(hist) - 1, n_f, n_g, time.perf_counter() - t0, "Puntos interiores")
