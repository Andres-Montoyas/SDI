"""
Verificacion de una solucion (informe 6.5, 6.9 y 7.5 pasos 5-7).

  * KKT con multiplicadores recalculados de forma INDEPENDIENTE del algoritmo (NNLS sobre el conjunto activo).
  * LICQ: rango del Jacobiano de las restricciones activas.
  * Segundo orden (N&W Teo. 12.5/12.6): valores propios de Z^T (hess f + sum mu hess g) Z sobre el cono critico.
  * Separacion a posteriori: delta_min(x) frente a d_min (Proposicion 2).
"""
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import nnls


def multiplicadores_nnls(prob, u, tol_act=1e-5):
    g, J, gf = prob.g(u), prob.jac(u), prob.grad_f(u)
    act = np.where(g >= -tol_act)[0]
    mu = np.zeros(prob.m)
    if len(act):
        mu[act], _ = nnls(J[act].T, -gf)
    return mu, act


def verificar(prob, u, tol_act=1e-5, tol_mu=1e-8):
    g, J, gf = prob.g(u), prob.jac(u), prob.grad_f(u)
    mu, act = multiplicadores_nnls(prob, u, tol_act)
    out = {"act": act, "mu": mu, "g": g}
    out["estac"] = float(np.abs(gf + J.T @ mu).max())
    out["viol"] = max(0.0, float(g.max()))
    out["compl"] = float(np.abs(mu * g).max())
    out["mu_min"] = float(mu.min())
    # ---- LICQ
    if len(act):
        sv = np.linalg.svd(J[act], compute_uv=False)
        out["rango_act"] = int((sv > 1e-9).sum()); out["sv_min"] = float(sv.min())
        out["licq"] = out["rango_act"] == len(act)
    else:
        out["rango_act"] = 0; out["sv_min"] = np.inf; out["licq"] = True
    # ---- segundo orden
    Ap = act[mu[act] > tol_mu]                     # estrictamente activas
    A0 = act[mu[act] <= tol_mu]                    # activas con multiplicador nulo (degeneradas)
    HL = prob.hess_f(u) + prob.hess_g_mu(mu)
    Z = null_space(J[Ap]) if len(Ap) else np.eye(len(u))
    out["dim_Z"] = Z.shape[1]
    out["n_debil"] = len(A0)
    if Z.shape[1]:
        ev = np.linalg.eigvalsh(Z.T @ HL @ Z)
        out["lam_min_Z"] = float(ev[0]); out["lam_max_Z"] = float(ev[-1])
        out["eig_Z"] = ev
    else:
        out["lam_min_Z"] = out["lam_max_Z"] = np.nan; out["eig_Z"] = np.array([])
    ev_full = np.linalg.eigvalsh(HL)
    out["lam_min_HL"] = float(ev_full[0])
    out["es_KKT"] = out["estac"] < 1e-6 and out["viol"] < 1e-8 and out["compl"] < 1e-6 and out["mu_min"] >= -1e-12
    # condicion suficiente de segundo orden (Teo. 12.6): valida aunque haya activas degeneradas, porque
    # null(J_A+) contiene al cono critico; si no hay degeneradas es tambien necesaria (a menos de frontera).
    out["suficiente_2o"] = bool(out["es_KKT"] and (Z.shape[1] == 0 or out["lam_min_Z"] > 1e-8))
    # ---- separacion
    out["delta_min"] = prob.delta_min(u)
    out["cumple_dmin"] = out["delta_min"] >= prob.par.d_min
    # ---- multiplicadores por familia
    fam = {}
    for k in act:
        nom = prob.nombres[k][0]
        fam.setdefault(nom, []).append(float(mu[k]))
    out["por_familia"] = fam
    # sensibilidad respecto al alcance: dF/d(R^2) = sum beta_i  (R en unidades escaladas)
    r0 = (4 + prob.K) * prob.n
    beta = mu[r0:r0 + prob.n]
    out["beta"] = beta
    out["dF_dR_por_10m"] = float(2 * prob.Ru * beta.sum() * 10.0 / prob.s0)
    return out
