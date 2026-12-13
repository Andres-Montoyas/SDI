"""Experimento completo (informe 7.5, pasos 1-7): multi-inicio, comparacion de metodos, verificaciones.
Los resultados se guardan en cache para que el visor no recalcule."""
import os, pickle, time
import numpy as np
from .modelo import Problema, Parametros, verificar_supuestos, caso_principal
from .sqp import sqp
from .referencias import gradiente_proyectado, slsqp_referencia
from .verificacion import verificar
from .puntos_interiores import punto_interior
from .complementario import multi_metodos, ga, pareto_n

CARPETA_CACHE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "entregables")


def ruta_cache(par):
    return os.path.join(CARPETA_CACHE, f"cache_R{int(par.R)}_K{len(par.vertices)}.pkl")


# --------------------------------------------------------------------------
def inicio_uniforme(prob):
    """Malla uniforme (referencia, [2]): 5x2 para n=10; en general filas=floor(sqrt n), columnas=ceil(n/filas)."""
    if prob.n == 10:
        xs = np.array([100, 300, 500, 700, 900.0]); ys = np.array([250, 750.0])
    else:
        filas = max(1, int(np.floor(np.sqrt(prob.n)))); cols = int(np.ceil(prob.n / filas))
        xs = prob.par.L * (np.arange(cols) + 0.5) / cols; ys = prob.par.L * (np.arange(filas) + 0.5) / filas
    S = np.array([(x, y) for y in ys for x in xs])[:prob.n]
    return prob.proyectar(prob.a_u(S))


def inicio_kmeans(prob, rng, iters=40):
    """Lloyd ponderado por w(p), semillas tipo k-means++, proyectado sobre C (informe 7.4)."""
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
    u = prob.a_u(C) + rng.normal(0, 0.05, 2 * n)               # perturbacion minima: evita sensores coincidentes
    return prob.proyectar(u)


def inicio_aleatorio(prob, rng):
    """Muestreo proporcional a w(p), con ruido; sensores coincidentes se evitan perturbando."""
    idx = rng.choice(len(prob.P), size=prob.n, p=prob.w / prob.W)
    u = prob.a_u(prob.P[idx]) + rng.normal(0, 0.5, 2 * prob.n)
    return prob.proyectar(u)


def inicio_gateway(prob, rng):
    """Punto factible trivial: sensores alrededor del gateway (informe 7.1)."""
    return prob.proyectar(np.tile(prob.gu, prob.n) + rng.normal(0, 1.0, 2 * prob.n))


def generar_inicios(prob, rng, n_inicios=60):
    ini = [("uniforme 2x5", inicio_uniforme(prob))]
    for k in range(5):
        ini.append((f"gateway perturbado #{k+1}", inicio_gateway(prob, rng)))
    resto = n_inicios - len(ini)
    for k in range(resto):
        if k % 2 == 0:
            ini.append((f"k-means ponderado #{k//2+1}", inicio_kmeans(prob, rng)))
        else:
            ini.append((f"aleatorio ponderado #{k//2+1}", inicio_aleatorio(prob, rng)))
    return ini


# --------------------------------------------------------------------------
def sensibilidad_R(par, Rs=(150, 200, 250, 300, 350, 400, 450, 500, 550), n_inicios=24, seed=1):
    """F*(R): se resuelve (P') con SQP-Hessiana exacta y multi-inicio para varios alcances LoRa.
    El alcance de potencia c_tx se reescala para que P_tx(R) = 0.20 W (supuesto)."""
    from dataclasses import replace
    res = []
    for R in Rs:
        p = replace(par, R=float(R), c_tx=0.20 / float(R) ** 2)
        pr = Problema(p)
        rng = np.random.default_rng(seed)
        best = None; nconv = 0
        for _, u0 in generar_inicios(pr, rng, n_inicios):
            r = sqp(pr, u0, hessiana="exacta")
            if r.estado.startswith("convergio"):
                nconv += 1
                if best is None or r.historia[-1].f < best.historia[-1].f:
                    best = r
        v = verificar(pr, best.u)
        res.append({"R": float(R), "F": -best.historia[-1].f, "u": best.u, "n_act": len(v["act"]),
                    "sum_beta": float(v["beta"].sum()), "dF_dR_10m": v["dF_dR_por_10m"], "nconv": nconv,
                    "n_inicios": n_inicios, "KKT": v["es_KKT"], "suf2": v["suficiente_2o"], "licq": v["licq"],
                    "d_gw_max": float(np.linalg.norm(pr.a_fisico(best.u) - np.array(p.gateway), axis=1).max()),
                    "delta_min": v["delta_min"]})
    return res


def ejecutar(par=None, seed=2026, n_inicios=60, verbose=True, usar_cache=True, ruta=None):
    par = par or caso_principal()
    ruta = ruta or ruta_cache(par)
    if usar_cache and os.path.exists(ruta):
        with open(ruta, "rb") as f:
            d = pickle.load(f)
        d["prob"] = Problema(d["par"])
        return d
    prob = Problema(par)
    rng = np.random.default_rng(seed)
    out = {"par": par, "seed": seed, "prob": prob}
    out["supuestos"] = verificar_supuestos(par, prob.terreno)
    ini = generar_inicios(prob, rng, n_inicios)
    corridas = []
    t0 = time.time()
    for nombre, u0 in ini:
        r = sqp(prob, u0, hessiana="bfgs")
        corridas.append({"nombre": nombre, "u0": u0, "u": r.u, "F": -r.historia[-1].f, "estado": r.estado,
                         "n_iter": r.n_iter, "tiempo": r.tiempo, "historia": r.historia, "mu": r.mu})
    out["corridas"] = corridas
    out["t_multiinicio"] = time.time() - t0
    ok = [i for i, c in enumerate(corridas) if c["estado"].startswith("convergio")]
    out["mejor"] = max(ok, key=lambda i: corridas[i]["F"])
    if verbose:
        Fs = np.array([c["F"] for c in corridas])
        print(f"  {len(corridas)} inicios, {len(ok)} convergieron a KKT, F: max={Fs.max():.6f} min={Fs.min():.6f} "
              f"({out['t_multiinicio']:.1f}s)")
    # ---- comparacion de metodos desde el mismo inicio (el del mejor)
    b = corridas[out["mejor"]]
    u0 = b["u0"]
    comp = {}
    comp["SQP-BFGS"] = sqp(prob, u0, hessiana="bfgs")
    comp["SQP-Hess.exacta"] = sqp(prob, u0, hessiana="exacta")
    comp["Puntos interiores"] = punto_interior(prob, u0)
    comp["Grad. proyectado"] = gradiente_proyectado(prob, u0, max_iter=20000, guardar_cada=5)
    comp["SLSQP (SciPy)"] = slsqp_referencia(prob, u0)
    out["comparacion"] = {}
    for k, r in comp.items():
        v = verificar(prob, r.u)
        out["comparacion"][k] = {"u": r.u, "F": prob.F(r.u), "estado": r.estado, "n_iter": r.n_iter,
                                 "n_eval_f": r.n_eval_f, "tiempo": r.tiempo, "historia": r.historia,
                                 "estac": v["estac"], "viol": v["viol"]}
        if verbose:
            print(f"  {k:18s} F={prob.F(r.u):.6f} iters={r.n_iter:5d} evalF={r.n_eval_f:5d} t={r.tiempo:.2f}s "
                  f"estac={v['estac']:.1e} viol={v['viol']:.0e} [{r.estado}]")
    # ---- uniforme (referencia)
    uu = inicio_uniforme(prob)
    out["F_unif"] = prob.F(uu)
    out["u_unif"] = uu
    # ---- verificacion de la mejor solucion
    out["ver"] = verificar(prob, b["u"])
    # ---- los cuatro metodos sobre todos los inicios (analisis complementario 2.6)
    out["multi_metodos"] = multi_metodos(prob, ini)
    # ---- algoritmo genetico (informe 7.4 d): 5 semillas, y el mejor pulido con SQP para ver a que optimo local cae
    gas = [ga(prob, seed=sd) for sd in range(5)]
    for g_ in gas:
        r = sqp(prob, g_["u"], hessiana="exacta")
        g_["F_pulido"] = prob.F(r.u); g_["u_pulido"] = r.u
    out["ga"] = gas
    if verbose:
        print("  GA (5 semillas): F =", [round(g_["F"], 6) for g_ in gas], " pulido:", [round(g_["F_pulido"], 6) for g_ in gas])
    # ---- sensibilidad al alcance R (analisis complementario 2.6)
    out["sens_R"] = sensibilidad_R(par)
    # ---- frente de Pareto cobertura-costo: F*(n)
    out["pareto"] = pareto_n(par)
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    d = {k: v for k, v in out.items() if k != "prob"}
    with open(ruta, "wb") as f:
        pickle.dump(d, f)
    return out
