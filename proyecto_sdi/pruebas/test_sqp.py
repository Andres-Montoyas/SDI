"""Pruebas del algoritmo (N&W caps. 12, 16, 18) y de la verificacion de soluciones."""
import os, sys, unittest
from dataclasses import replace
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scipy.optimize import minimize
from sdi.modelo import Problema, Parametros
from sdi.sqp import sqp, resolver_qp
from sdi.referencias import gradiente_proyectado, slsqp_referencia
from sdi.verificacion import verificar
from sdi.pipeline import generar_inicios, inicio_uniforme


class TestQP(unittest.TestCase):
    def test_qp_vs_slsqp(self):
        """El QP (via dual con cotas) coincide con SLSQP y cumple KKT del QP."""
        rng = np.random.default_rng(0)
        B = np.diag(rng.uniform(0.5, 2, 6)); c = rng.normal(size=6)
        A = rng.normal(size=(15, 6)); g = -rng.random(15)
        d, mu = resolver_qp(B, c, A, g)
        r = minimize(lambda x: c @ x + .5 * x @ B @ x, np.zeros(6), jac=lambda x: c + B @ x, method="SLSQP",
                     constraints=[{"type": "ineq", "fun": lambda x: -(g + A @ x), "jac": lambda x: -A}],
                     options={"ftol": 1e-14})
        self.assertLess(np.abs(d - r.x).max(), 1e-7)
        self.assertLess((g + A @ d).max(), 1e-9)
        self.assertLess(np.abs(c + B @ d + A.T @ mu).max(), 1e-9)
        self.assertGreaterEqual(mu.min(), 0)
        self.assertLess(np.abs(mu * (g + A @ d)).max(), 1e-9)


class TestSQP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pr = Problema(Parametros())
        cls.ini = generar_inicios(cls.pr, np.random.default_rng(7), 12)
        cls.bfgs = [sqp(cls.pr, u0, "bfgs") for _, u0 in cls.ini]
        cls.exa = [sqp(cls.pr, u0, "exacta") for _, u0 in cls.ini]

    def test_converge_a_KKT_desde_todos_los_inicios(self):
        for r in self.bfgs + self.exa:
            self.assertTrue(r.estado.startswith("convergio"), r.estado)
            h = r.historia[-1]
            self.assertLessEqual(h.estac, 1e-6); self.assertLessEqual(h.viol, 1e-9)

    def test_descenso_monotono_con_iterados_factibles(self):
        """Con iterados factibles el merito l1 se reduce a f: f(x_k) no crece (busqueda lineal Armijo)."""
        for r in self.bfgs:
            f = np.array([h.f for h in r.historia])
            self.assertLessEqual(np.max(np.diff(f)), 1e-12)

    def test_hessiana_exacta_necesita_menos_iteraciones(self):
        """Convergencia superlineal/cuadratica (7.3): mediana de iteraciones exacta < BFGS."""
        self.assertLess(np.median([r.n_iter for r in self.exa]), np.median([r.n_iter for r in self.bfgs]))

    def test_metodos_coinciden_en_el_valor(self):
        u0 = self.ini[3][1]
        Fs = [self.pr.F(sqp(self.pr, u0, "bfgs").u), self.pr.F(sqp(self.pr, u0, "exacta").u),
              self.pr.F(gradiente_proyectado(self.pr, u0, max_iter=5000).u), self.pr.F(slsqp_referencia(self.pr, u0).u)]
        self.assertLess(max(Fs) - min(Fs), 1e-5)

    def test_pocos_valores_finales_en_multiinicio(self):
        Fs = np.round([-r.historia[-1].f for r in self.bfgs], 5)
        self.assertLessEqual(len(set(Fs)), 3)


class TestVerificacion(unittest.TestCase):
    def test_optimo_base_es_interior_con_segundo_orden(self):
        """R=550: ninguna restriccion activa; KKT => grad f = 0; segundo orden suficiente; LICQ vacia."""
        pr = Problema(Parametros())
        r = sqp(pr, inicio_uniforme(pr), "exacta")
        v = verificar(pr, r.u)
        self.assertTrue(v["es_KKT"] and v["suficiente_2o"] and v["licq"])
        self.assertEqual(len(v["act"]), 0)
        self.assertGreater(v["lam_min_Z"], 0)
        self.assertTrue(v["cumple_dmin"])          # Proposicion 2: no hace falta imponer la separacion

    def test_multiplicadores_y_sensibilidad_al_alcance(self):
        """Informe 6.7: con R activa, dF*/dR = 2 R sum(beta)/sigma0^... se comprueba contra un re-solve con R+5 m."""
        def resolver(R):
            p = Problema(Parametros(R=R, c_tx=0.20 / R ** 2))
            best = None
            for _, u0 in generar_inicios(p, np.random.default_rng(1), 10):
                r = sqp(p, u0, "exacta")
                if r.estado.startswith("convergio") and (best is None or r.historia[-1].f < best.historia[-1].f):
                    best = r
            return p, best
        p, r = resolver(300.0)
        v = verificar(p, r.u)
        self.assertGreater(len(v["act"]), 0)
        self.assertTrue(v["es_KKT"] and v["licq"] and v["mu_min"] >= -1e-12)
        p2 = Problema(Parametros(R=305.0, c_tx=0.20 / 305.0 ** 2))
        r2 = sqp(p2, r.u, "exacta")                           # misma rama del optimo (arranque en el anterior)
        dF = -r2.historia[-1].f + r.historia[-1].f
        pred = v["dF_dR_por_10m"] * 0.5
        self.assertLess(abs(dF - pred), 0.15 * pred)


class TestSeparacion(unittest.TestCase):
    def test_proposiciones_1_y_2(self):
        """Informe 1.4: max F con separacion <= max F sin ella (Prop. 1); si el optimo sin separacion ya la cumple,
        tambien es optimo con ella (Prop. 2)."""
        base = Problema(Parametros())
        ub = sqp(base, inicio_uniforme(base), "exacta").u
        d_opt = base.delta_min(ub)
        ps = Problema(Parametros(sep=True, d_min=d_opt - 1.0))          # separacion exigida un poco menor que delta_min
        r = sqp(ps, ub, "exacta")
        self.assertEqual(r.n_iter, 0)                                     # ya es KKT: Prop. 2
        pe = Problema(Parametros(sep=True, d_min=200.0))                  # separacion exigente: debe costar
        mejor = max(-sqp(pe, u0, "exacta").historia[-1].f for _, u0 in generar_inicios(pe, np.random.default_rng(5), 8))
        self.assertLessEqual(mejor, base.F(ub) + 1e-9)                    # Prop. 1


if __name__ == "__main__":
    unittest.main(verbosity=2)
