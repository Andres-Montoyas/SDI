"""
Metodos de contraste (informe 7.3):
  * Gradiente proyectado con busqueda de arco de Armijo (N&W 16.7; Bertsekas): linea base de primer orden.
  * SLSQP de SciPy: SQP de una biblioteca, solo como verificacion externa del SQP propio.
"""
import time
import numpy as np
from scipy.optimize import minimize
from .sqp import Iter, ResultadoSQP


def gradiente_proyectado(prob, u0, tol=1e-6, max_iter=20000, c1=1e-4, tau=0.5, guardar_cada=1):
    """u+ = P_C(u - a grad f(u)),  a por retroceso sobre el arco:  f(u+) <= f(u) + c1 grad f^T (u+ - u).
    Medida de estacionariedad: ||u - P_C(u - grad f(u))||_inf  (0 si y solo si u es estacionario)."""
    t0 = time.perf_counter()
    u = prob.proyectar(u0)
    f = prob.f(u); gf = prob.grad_f(u)
    n_f = 1
    alpha = 1.0
    hist = []
    estado = "max_iter"
    for k in range(max_iter):
        est = float(np.abs(u - prob.proyectar(u - gf)).max())
        if k % guardar_cada == 0 or est <= tol:
            hist.append(Iter(u.copy(), f, est, prob.viol(u), 0.0, alpha, 0.0, 0.0, 0, 1.0))
        if est <= tol:
            estado = "convergio (grad. proyectado)"
            break
        alpha = min(alpha * 2.0, 1e6)
        while True:
            un = prob.proyectar(u - alpha * gf)
            fn = prob.f(un); n_f += 1
            if fn <= f + c1 * float(gf @ (un - u)) or alpha < 1e-14:
                break
            alpha *= tau
        if alpha < 1e-14:
            estado = "paso minimo"
            break
        u, f, gf = un, fn, prob.grad_f(un)
    return ResultadoSQP(u, np.zeros(prob.m), hist, estado, k, n_f, n_f, time.perf_counter() - t0,
                        "Grad. proyectado")


def slsqp_referencia(prob, u0, maxiter=500):
    """SLSQP (SciPy) con Jacobianos analiticos: referencia externa."""
    t0 = time.perf_counter()
    cuenta = {"f": 0}

    def f(u):
        cuenta["f"] += 1
        return prob.f(u)

    r = minimize(f, np.asarray(u0, float), jac=prob.grad_f, method="SLSQP",
                 constraints=[{"type": "ineq", "fun": lambda u: -prob.g(u), "jac": lambda u: -prob.jac(u)}],
                 options={"maxiter": maxiter, "ftol": 1e-14})
    mu = np.asarray(getattr(r, "multipliers", np.zeros(prob.m)))
    return ResultadoSQP(r.x, mu, [], f"SLSQP: {r.message}", int(r.nit), cuenta["f"], cuenta["f"],
                        time.perf_counter() - t0, "SLSQP (SciPy)")
