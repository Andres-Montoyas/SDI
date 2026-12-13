"""Ejecuta todo el experimento y guarda los resultados en caché (para el visor)."""
import os, pickle, time
import numpy as np
from .modelo import Problema, Parametros
from . import optimizador as op

RUTA_CACHE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "entregables", "cache_resultados.pkl")


def decimar(hist, max_frames=450, densos=40):
    """Conserva las primeras `densos` iteraciones (donde ocurre el cambio fuerte) y
    reparte el resto con paso uniforme, para animar sin miles de cuadros."""
    n = len(hist)
    if n <= max_frames:
        return list(hist)
    idx = list(range(densos)) + list(np.linspace(densos, n - 1, max_frames - densos).astype(int))
    return [hist[i] for i in sorted(set(idx))]


def _inicios(prob, seed):
    rng = np.random.default_rng(seed)
    ini = [("k-means ponderado #1", op.kmeans_ponderado(prob, rng)),
           ("k-means ponderado #2", op.kmeans_ponderado(prob, rng)),
           ("k-means ponderado #3", op.kmeans_ponderado(prob, rng))]
    for k in range(3):                      # muestreo aleatorio proporcional a w(p)
        S = []
        while len(S) < prob.n:
            c = prob.P[rng.choice(len(prob.P), p=prob.w / prob.W)]
            if all(np.linalg.norm(c - s) >= 0.8 * prob.par.d_min for s in S):
                S.append(c.copy())
        ini.append((f"aleatorio ponderado #{k+1}", np.array(S)))
    return ini


def ejecutar(par=None, seed=2026, mu=5.0, externas=12, iters=300, verbose=True, usar_cache=True):
    if usar_cache and os.path.exists(RUTA_CACHE):
        with open(RUTA_CACHE, "rb") as f:
            return pickle.load(f)
    prob = Problema(par or Parametros())
    out = {"prob": prob, "seed": seed, "mu": mu}
    out["S_unif"] = op.uniforme(prob)
    out["corridas"] = []
    for nombre, S0 in _inicios(prob, seed):
        t = time.time()
        r = op.lagrangiano_aumentado(prob, S0, mu=mu, externas=externas, iters=iters)
        h = r.historia[-1]
        out["corridas"].append({"nombre": nombre, "S0": S0, "S": r.S, "F": h.F, "viol": h.viol,
                                "lam": r.lam, "historia": decimar(r.historia), "n_iter": len(r.historia)})
        if verbose:
            print(f"  {nombre:26s} F={h.F:.5f} viol={h.viol:.1e} iters={len(r.historia)} ({time.time()-t:.1f}s)")
    ok = [i for i, c in enumerate(out["corridas"]) if c["viol"] < 1e-3]
    out["mejor"] = max(ok, key=lambda i: out["corridas"][i]["F"])
    b = out["corridas"][out["mejor"]]
    # comparación: penalización cuadrática pura (cap. 17.1) desde el mismo inicio
    rq = op.penalizacion_cuadratica(prob, b["S0"])
    out["qp"] = {"S": rq.S, "F": rq.historia[-1].F, "viol": rq.historia[-1].viol,
                 "historia": decimar(rq.historia)}
    # SQP (SLSQP) desde el mismo inicio y desde el óptimo AL (pulido)
    S_sq, _ = op.refinar_slsqp(prob, b["S0"])
    out["slsqp"] = {"S": S_sq, "F": prob.F(S_sq), "viol": prob.viol_max(S_sq)}
    S_pol, _ = op.refinar_slsqp(prob, b["S"])
    out["pulido"] = {"S": S_pol, "F": prob.F(S_pol), "viol": prob.viol_max(S_pol)}
    out["kkt_al"] = op.kkt(prob, b["S"])
    out["kkt"] = op.kkt(prob, S_pol)
    out["F_unif"] = prob.F(out["S_unif"])
    out["viol_unif"] = prob.viol_max(out["S_unif"])
    os.makedirs(os.path.dirname(RUTA_CACHE), exist_ok=True)
    with open(RUTA_CACHE, "wb") as f:
        pickle.dump(out, f)
    return out
