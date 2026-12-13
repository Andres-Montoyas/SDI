"""
Analisis complementario (guia 2.6; informe 7.4 y 7.5 paso 8):
  * multi_metodos : los cuatro metodos desde los mismos inicios (conteo de convergencias, iteraciones, valores finales).
  * ga            : algoritmo genetico de codificacion real con reparacion por proyeccion sobre C^n. Es una busqueda
                    global SIN gradientes, usada solo como punto de comparacion independiente (local vs global).
  * pareto_n      : F*(n) para varios n; con costo proporcional a n es el frente de Pareto cobertura-costo.
"""
import time
from dataclasses import replace
import numpy as np
from .modelo import Problema
from .sqp import sqp
from .puntos_interiores import punto_interior
from .referencias import gradiente_proyectado, slsqp_referencia


# ------------------------------------------------------------------ proyeccion vectorizada sobre C (por sensor)
def proyectar_puntos(prob, P, iters=400, tol=1e-12):
    """Proyeccion euclidea de cada fila de P (N,2) sobre C = caja ^ semiplanos ^ disco (Dykstra vectorizado).
    C^n es un producto cartesiano: proyectar sensor a sensor equivale a proyectar el vector completo."""
    conj = [lambda y: np.clip(y, prob.lo, prob.hi)]
    for q, h in zip(prob.Q, prob.hk):
        conj.append(lambda y, q=q, h=h: y - np.maximum(0.0, y @ q + h)[:, None] * q[None])
    def disco(y):
        d = y - prob.gu
        r = np.linalg.norm(d, axis=1)
        k = np.minimum(1.0, prob.Ru / np.maximum(r, 1e-300))
        return prob.gu + d * k[:, None]
    conj.append(disco)
    x = P.copy(); inc = [np.zeros_like(P) for _ in conj]
    for _ in range(iters):
        x0 = x.copy(); cambio = 0.0
        for j, pj in enumerate(conj):
            y = x + inc[j]; x = pj(y); nuevo = y - x
            cambio = max(cambio, float(np.abs(nuevo - inc[j]).max())); inc[j] = nuevo
        if np.abs(x - x0).max() < tol and cambio < tol:
            break
    return x


def F_poblacion(prob, U):
    return np.array([prob.F(u) for u in U])


def ga(prob, seed=0, pob=100, gens=300, p_cruce=0.9, p_mut=0.08, sigma_mut=0.35, torneo=3, elite=2, verbose=False):
    """Maximiza F sobre C^n. Seleccion por torneo, cruce BLX-0.3 (con intercambio de sensores: F es simetrica por
    permutaciones), mutacion gaussiana con sigma decreciente y reparacion por proyeccion (la poblacion es siempre factible)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = prob.n
    # poblacion inicial: mitad uniforme en la caja, mitad muestreada con pesos w(p); todo proyectado a C
    U = np.empty((pob, 2 * n))
    for i in range(pob):
        if i % 2 == 0:
            pts = rng.uniform(prob.lo, prob.hi, (n, 2))
        else:
            idx = rng.choice(len(prob.P), size=n, p=prob.w / prob.W)
            pts = prob.a_u(prob.P[idx]).reshape(n, 2) + rng.normal(0, 0.5, (n, 2))
        U[i] = proyectar_puntos(prob, pts).ravel()
    Fit = F_poblacion(prob, U)
    hist = [(0, float(Fit.max()), float(Fit.mean()))]
    n_eval = pob
    for g in range(1, gens + 1):
        orden = np.argsort(-Fit)
        nueva = [U[i].copy() for i in orden[:elite]]
        sig = sigma_mut * (1 - 0.9 * g / gens)
        while len(nueva) < pob:
            a = max(rng.choice(pob, torneo), key=lambda i: Fit[i]); b = max(rng.choice(pob, torneo), key=lambda i: Fit[i])
            pa, pb = U[a].reshape(n, 2).copy(), U[b].reshape(n, 2).copy()
            if rng.random() < p_cruce:
                sw = rng.random(n) < 0.5                     # intercambio de sensores completos
                pa[sw], pb[sw] = pb[sw].copy(), pa[sw].copy()
                lam = rng.uniform(-0.3, 1.3, (n, 1))        # BLX
                hijo = pa + lam * (pb - pa)
            else:
                hijo = pa
            m = rng.random((n, 2)) < p_mut
            hijo = hijo + m * rng.normal(0, sig, (n, 2))
            nueva.append(hijo.ravel())
        Ub = np.array(nueva)
        Ub = np.array([proyectar_puntos(prob, u.reshape(n, 2)).ravel() for u in Ub]) if pob < 40 else \
            proyectar_puntos(prob, Ub.reshape(-1, 2)).reshape(pob, 2 * n)
        U = Ub
        Fit = F_poblacion(prob, U); n_eval += pob
        hist.append((g, float(Fit.max()), float(Fit.mean())))
        if verbose and g % 50 == 0:
            print(f"    GA gen {g}: max {Fit.max():.6f}")
    i = int(np.argmax(Fit))
    return {"u": U[i].copy(), "F": float(Fit[i]), "hist": hist, "n_eval": n_eval, "tiempo": time.perf_counter() - t0, "seed": seed}


# ------------------------------------------------------------------ comparacion de metodos sobre muchos inicios
def multi_metodos(prob, inicios):
    """Resuelve cada inicio con SQP-BFGS, SQP-Hessiana exacta, puntos interiores y gradiente proyectado."""
    metodos = {
        "SQP-BFGS": lambda u0: sqp(prob, u0, hessiana="bfgs"),
        "SQP-Hess.exacta": lambda u0: sqp(prob, u0, hessiana="exacta"),
        "Puntos interiores": lambda u0: punto_interior(prob, u0),
        "Grad. proyectado": lambda u0: gradiente_proyectado(prob, u0, max_iter=20000, guardar_cada=50),
    }
    out = {}
    for nom, fn in metodos.items():
        F, it, ok, ts = [], [], 0, []
        for _, u0 in inicios:
            r = fn(u0)
            F.append(prob.F(r.u)); it.append(r.n_iter); ts.append(r.tiempo)
            ok += int(r.estado.startswith("convergio"))
        out[nom] = {"F": np.array(F), "iter": np.array(it), "t": np.array(ts), "n_ok": ok, "n": len(inicios)}
    return out


# ------------------------------------------------------------------ Pareto cobertura-costo
def pareto_n(par, ns=tuple(range(2, 21)), n_inicios=24, seed=3):
    from .pipeline import generar_inicios, inicio_uniforme
    res = []
    for n in ns:
        pr = Problema(replace(par, n=int(n)))
        rng = np.random.default_rng(seed)
        best, Fs, nok = None, [], 0
        for _, u0 in generar_inicios(pr, rng, n_inicios):
            r = sqp(pr, u0, hessiana="exacta")
            if r.estado.startswith("convergio"):
                nok += 1; Fs.append(-r.historia[-1].f)
                if best is None or Fs[-1] >= max(Fs):
                    best = r
        res.append({"n": int(n), "F": float(max(Fs)), "u": best.u, "F_unif": float(pr.F(inicio_uniforme(pr))),
                    "n_ok": nok, "n_inicios": n_inicios, "n_dist": len(set(np.round(Fs, 4)))})
    return res
