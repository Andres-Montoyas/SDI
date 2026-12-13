"""Pruebas del optimizador (N&W caps. 3, 12, 17, 18). Problema reducido n=4 para rapidez."""
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sdi.modelo import Problema, Parametros
from sdi import optimizador as op


class TestOptimizador(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pr = Problema(Parametros(n=4))
        rng = np.random.default_rng(7)
        cls.S0 = op.kmeans_ponderado(cls.pr, rng)
        cls.qp = op.penalizacion_cuadratica(cls.pr, cls.S0, mus=(1.0, 10.0, 100.0), iters=120)
        cls.al = op.lagrangiano_aumentado(cls.pr, cls.S0, mu=5.0, externas=8, iters=200)
        cls.sq, _ = op.refinar_slsqp(cls.pr, cls.S0)

    def test_armijo_descenso_monotono(self):
        """N&W §3.1: con Armijo, Q(x_{k+1}) <= Q(x_k) dentro de cada subproblema (mu fijo)."""
        H = self.qp.historia
        s0 = self.pr.par.sigma0
        for a, b in zip(H[:-1], H[1:]):
            if a.mu == b.mu and not np.isnan(b.gnorm):
                qa = op._Q(self.pr, (a.S / s0).ravel(), a.mu)
                qb = op._Q(self.pr, (b.S / s0).ravel(), a.mu)
                self.assertLessEqual(qb, qa + 1e-12)

    def test_penalizacion_reduce_violacion_al_subir_mu(self):
        """N&W Teo. 17.2 (idea): al crecer mu, la violacion del minimizador baja."""
        H = self.qp.historia
        fin = {}
        for h in H:
            fin[h.mu] = h.viol          # ultimo registro de cada mu
        v = [fin[m] for m in sorted(fin)]
        self.assertLess(v[-1], v[0])

    def test_proyeccion_respeta_cotas(self):
        for h in self.al.historia:
            self.assertTrue(h.S.min() >= -1e-9 and h.S.max() <= self.pr.par.L + 1e-9)

    def test_al_termina_casi_factible(self):
        self.assertLess(self.al.historia[-1].viol, 1e-3)

    def test_al_mejora_la_penalizacion_pura(self):
        """El Lagrangiano aumentado no queda peor que la penalizacion pura con la misma carga de trabajo."""
        self.assertGreaterEqual(self.al.historia[-1].F, self.qp.historia[-1].F - 5e-3)

    def test_slsqp_factible_y_kkt(self):
        """N&W cap. 12 Teo. 12.1: en un optimo local regular se cumplen las condiciones KKT."""
        self.assertLess(self.pr.viol_max(self.sq), 1e-6)
        k = op.kkt(self.pr, self.sq)
        self.assertLess(k["rel"], 1e-2)
        self.assertTrue(np.all(k["lam"] >= 0))                      # lambda >= 0
        if len(k["activas"]):
            self.assertLess(k["compl"], 1e-4)                       # lambda_k g_k = 0

    def test_inicio_infactible_es_corregido(self):
        """La malla uniforme es infactible (informe 10.7); el metodo llega a factible."""
        Su = op.uniforme(self.pr)
        self.assertGreater(self.pr.viol_max(Su), 0.1)
        r = op.lagrangiano_aumentado(self.pr, Su, mu=5.0, externas=6, iters=150)
        self.assertLess(r.historia[-1].viol, 1e-2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
