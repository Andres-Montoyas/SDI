"""Pruebas del modelo: cada una verifica una afirmación matemática del informe."""
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sdi.modelo import Problema, Parametros


class TestObjetivo(unittest.TestCase):
    def setUp(self):
        self.pr = Problema()
        self.rng = np.random.default_rng(1)
        self.S = self.rng.uniform(100, 900, (self.pr.n, 2))

    def test_F_en_0_1_y_sigma_positivo(self):
        """F in [0,1] y sigma(p)=sigma0(1-kappa rho)>0 (informe 3.4)."""
        self.assertTrue(0.0 <= self.pr.F(self.S) <= 1.0)
        p = Parametros(kappa=0.9)
        self.assertTrue(np.all(Problema(p).sig > 0))

    def test_gradiente_analitico_vs_diferencias_finitas(self):
        """N&W §8.1: se valida el gradiente analitico con diferencias centrales."""
        G, e = self.pr.gradF(self.S), 1e-3
        num = np.zeros_like(G)
        for i in range(self.pr.n):
            for j in range(2):
                d = np.zeros_like(G); d[i, j] = e
                num[i, j] = (self.pr.F(self.S + d) - self.pr.F(self.S - d)) / (2 * e)
        self.assertLess(np.abs(G - num).max(), 1e-9 + 1e-6 * np.abs(G).max())

    def test_cota_del_gradiente(self):
        """Informe 10.2: ||grad_i F|| <= exp(-1/2)/sigma_min."""
        sig_min = self.pr.par.sigma0 * (1 - self.pr.par.kappa)
        cota = np.exp(-0.5) / sig_min
        self.assertTrue(np.all(np.linalg.norm(self.pr.gradF(self.S), axis=1) <= cota))

    def test_simetria_por_permutacion(self):
        """Informe 3.5/8.1: F(x) no cambia al permutar sensores (n! optimos equivalentes)."""
        perm = self.rng.permutation(self.pr.n)
        self.assertAlmostEqual(self.pr.F(self.S), self.pr.F(self.S[perm]), places=12)

    def test_rendimientos_decrecientes_colocalizados(self):
        """Ganancia marginal decreciente al apilar sensores en el mismo sitio: g1 > g2 > g3 > 0.
        Pero g2 ~ 48% de g1 (no ~0): con detección independiente, 1-(1-P)^k sigue creciendo en las
        colas gaussianas. Por eso hace falta R4 (separación mínima), no basta el objetivo."""
        S = self.pr.P[np.argmax(self.pr.w)][None]
        f1 = self.pr.F(S)
        f2 = self.pr.F(np.vstack([S, S + 1.0]))
        f3 = self.pr.F(np.vstack([S, S + 1.0, S + 2.0]))
        g1, g2, g3 = f1, f2 - f1, f3 - f2
        self.assertGreater(g1, g2); self.assertGreater(g2, g3); self.assertGreater(g3, 0)
        self.assertGreater(g2 / g1, 0.3)       # no es despreciable: justifica R4


class TestNoConvexidad(unittest.TestCase):
    def _problema_2_puntos(self):
        s0 = 50.0
        pA, pB = np.array([500.0, 500.0]), np.array([500.0 + 4 * s0, 500.0])
        return Problema(Parametros(n=2, kappa=0.0), P=np.array([pA, pB]), w=np.array([1.0, 1.0]),
                        rho=np.zeros(2)), pA, pB

    def test_contraejemplo_no_concavidad(self):
        """Informe 3.5a: F(xa)=F(xb)=1 pero F(punto medio)=1-(1-e^-2)^2 ~ 0.25 < 1."""
        pr, pA, pB = self._problema_2_puntos()
        xa, xb = np.array([pA, pB]), np.array([pB, pA])
        xm = (xa + xb) / 2
        self.assertAlmostEqual(pr.F(xa), 1.0, places=12)
        self.assertAlmostEqual(pr.F(xb), 1.0, places=12)
        self.assertAlmostEqual(pr.F(xm), 1 - (1 - np.exp(-2)) ** 2, places=12)
        self.assertLess(pr.F(xm), 0.5 * (pr.F(xa) + pr.F(xb)))     # viola concavidad

    def test_hessiana_de_un_termino_indefinida(self):
        """Informe 3.5a: autovalores P(|r|^2/s^4 - 1/s^2) y -P/s^2; el primero >0 si |r|>sigma."""
        s0, r = 50.0, 120.0
        P = np.array([[0.0, 0.0]])
        pr = Problema(Parametros(n=1), P=P, w=np.array([1.0]), rho=np.zeros(1))
        f = lambda x: pr.F(np.array([x]))
        x0, h = np.array([r, 0.0]), 1e-2
        H = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                ei, ej = np.eye(2)[i] * h, np.eye(2)[j] * h
                H[i, j] = (f(x0 + ei + ej) - f(x0 + ei - ej) - f(x0 - ei + ej) + f(x0 - ei - ej)) / (4 * h * h)
        ev = np.linalg.eigvalsh(H)
        Pval = np.exp(-r**2 / (2 * s0**2))
        self.assertAlmostEqual(ev.max(), Pval * (r**2 / s0**4 - 1 / s0**2), places=6)
        self.assertAlmostEqual(ev.min(), -Pval / s0**2, places=6)
        self.assertGreater(ev.max(), 0); self.assertLess(ev.min(), 0)

    def test_conjunto_factible_no_convexo(self):
        """Informe 3.5b: dos configuraciones factibles cuyo punto medio viola R4."""
        pr = Problema(Parametros(n=2))
        q = np.array([300.0, 150.0]); e = np.array([1.0, 0.0]); d = pr.par.d_min
        x1, x2 = np.array([q, q + d * e]), np.array([q + d * e, q])
        g_ok = lambda S: pr.g(S)[-1] <= 1e-12          # ultima fila: separacion
        self.assertTrue(g_ok(x1) and g_ok(x2))
        self.assertFalse(g_ok((x1 + x2) / 2))


class TestRestricciones(unittest.TestCase):
    def setUp(self):
        self.pr = Problema(Parametros(n=5))
        self.S = np.random.default_rng(3).uniform(100, 900, (5, 2))

    def test_numero_de_restricciones(self):
        """Informe 7: n pendiente + n alcance + n energia + n zona + n(n-1)/2 separacion."""
        n = 5
        self.assertEqual(len(self.pr.g(self.S)), 4 * n + n * (n - 1) // 2)

    def test_jacobiana_consistente(self):
        """J analitica/FD coincide con diferencias finitas independientes (paso distinto)."""
        g, J = self.pr.g_jac(self.S)
        self.assertTrue(np.allclose(g, self.pr.g(self.S)))
        h = 0.05
        Jn = np.zeros_like(J)
        for i in range(5):
            for k in range(2):
                d = np.zeros_like(self.S); d[i, k] = h
                Jn[:, 2 * i + k] = (self.pr.g(self.S + d) - self.pr.g(self.S - d)) / (2 * h)
        self.assertLess(np.abs(J - Jn).max(), 1e-5)

    def test_region_factible_no_vacia_y_cabe_n(self):
        """Informe 8.2: n <~ 2 A_s /(sqrt(3) d_min^2) con A_s el area factible individual."""
        x = np.linspace(0, 1000, 201); X, Y = np.meshgrid(x, x)
        m = self.pr.factibilidad_mapa(X, Y)["todas"]
        As = m.mean() * 1e6
        self.assertGreater(m.sum(), 0)
        self.assertGreater(2 * As / (np.sqrt(3) * self.pr.par.d_min**2), 10)   # n=10 del informe

    def test_gateway_cumple_alcance(self):
        self.assertLessEqual(self.pr.g(np.tile(self.pr.gw, (5, 1)))[5:10].max(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
