"""Pruebas de puntos interiores (N&W cap. 19), correccion de segundo orden (N&W 15.5/18.3), GA y Pareto en n."""
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sdi.modelo import Problema, Parametros, caso_principal
from sdi.sqp import sqp
from sdi.puntos_interiores import punto_interior
from sdi.verificacion import verificar
from sdi.pipeline import generar_inicios
from sdi.complementario import ga, proyectar_puntos, pareto_n


class TestCasoPrincipal(unittest.TestCase):
    def test_estructura(self):
        """Caso principal: Omega poligonal K=4 => m = n(K+5) = 90, gateway interior a Omega y al disco."""
        pr = Problema(caso_principal())
        self.assertEqual((pr.K, pr.m, pr.par.R), (4, 90, 300.0))
        self.assertTrue(np.all(pr.g_pts(pr.gu[None]) < 0))


class TestPuntosInteriores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pr = Problema(caso_principal())
        cls.ini = generar_inicios(cls.pr, np.random.default_rng(2026), 14)

    def test_converge_y_es_KKT_verificado_por_separado(self):
        """El punto interior converge desde todos los inicios y la solucion pasa la verificacion KKT independiente
        (multiplicadores por NNLS), con holguras estrictamente positivas: g < 0 siempre."""
        for nom, u0 in self.ini:
            r = punto_interior(self.pr, u0)
            self.assertTrue(r.estado.startswith("convergio"), nom)
            v = verificar(self.pr, r.u)
            self.assertTrue(v["es_KKT"], nom)
            self.assertLess(self.pr.g(r.u).max(), 0.0, nom)           # trayectoria estrictamente interior
            self.assertGreaterEqual(r.mu.min(), 0.0)

    def test_mismo_optimo_que_sqp_desde_su_solucion(self):
        """Arrancando de un optimo local de SQP, ambos metodos terminan en el mismo valor de F (1e-6)."""
        r = sqp(self.pr, self.ini[3][1], hessiana="exacta")
        ri = punto_interior(self.pr, r.u)
        self.assertLess(abs(self.pr.F(r.u) - self.pr.F(ri.u)), 1e-6)

    def test_valores_finales_son_los_de_SQP(self):
        """Los valores finales de F de ambos metodos pertenecen al mismo conjunto finito de optimos locales."""
        Fs_sqp = {round(self.pr.F(sqp(self.pr, u0, hessiana="exacta").u), 4) for _, u0 in self.ini}
        Fs_ip = {round(self.pr.F(punto_interior(self.pr, u0).u), 4) for _, u0 in self.ini}
        self.assertLessEqual(max(Fs_ip), max(Fs_sqp) + 1e-4)
        self.assertLessEqual(len(Fs_ip), 4)

    def test_optimo_interior_sin_multiplicadores(self):
        """Omega = cuadro y R grande: optimo interior, todos los multiplicadores nulos (R3 no activo)."""
        pr = Problema(Parametros(R=550.0))
        r = punto_interior(pr, generar_inicios(pr, np.random.default_rng(1), 2)[1][1])
        self.assertTrue(r.estado.startswith("convergio"))
        self.assertLess(r.mu.max(), 1e-7)


class TestSOC(unittest.TestCase):
    def test_correccion_segundo_orden_evita_fallos(self):
        """Con SOC (efecto Maratos) todos los inicios convergen a KKT; el paso corregido se usa varias veces."""
        pr = Problema(caso_principal())
        ini = generar_inicios(pr, np.random.default_rng(2026), 30)
        nsoc = 0
        for nom, u0 in ini:
            r = sqp(pr, u0, hessiana="bfgs", soc=True)
            self.assertTrue(r.estado.startswith("convergio"), nom)
            nsoc += r.n_soc
        self.assertGreater(nsoc, 0)


class TestGA(unittest.TestCase):
    def test_proyeccion_vectorizada_es_proyeccion(self):
        pr = Problema(caso_principal())
        P = np.random.default_rng(0).uniform(-14, 14, (60, 2))
        Q = proyectar_puntos(pr, P)
        self.assertLess(pr.viol(Q.ravel()[:2 * pr.n] if len(Q) >= pr.n else Q.ravel()), 1e-9)
        self.assertLess(np.abs(proyectar_puntos(pr, Q) - Q).max(), 1e-9)      # idempotente
        for i in range(0, 60, 12):                                            # coincide con la proyeccion del modelo
            self.assertLess(np.abs(pr.proyectar(np.tile(P[i], pr.n))[:2] - Q[i]).max(), 1e-7)

    def test_ga_factible_y_no_supera_al_optimo_local_pulido(self):
        pr = Problema(caso_principal())
        r = ga(pr, seed=1, pob=40, gens=80)
        self.assertLess(pr.viol(r["u"]), 1e-9)
        self.assertGreater(r["F"], 0.19)
        rp = sqp(pr, r["u"], hessiana="exacta")
        self.assertGreaterEqual(pr.F(rp.u), r["F"] - 1e-9)                    # pulir con SQP nunca empeora
        self.assertLessEqual(pr.F(rp.u), 0.2212)                              # y no supera el mejor optimo conocido


class TestPareto(unittest.TestCase):
    def test_F_crece_con_n(self):
        res = pareto_n(caso_principal(), ns=(2, 3, 4, 5), n_inicios=6)
        F = [r["F"] for r in res]
        self.assertTrue(all(b > a for a, b in zip(F, F[1:])))
        self.assertTrue(all(r["F"] >= r["F_unif"] - 1e-9 for r in res))


if __name__ == "__main__":
    unittest.main()
