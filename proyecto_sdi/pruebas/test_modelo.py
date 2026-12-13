"""Pruebas del modelo (P'): cada una verifica una afirmacion de la 2.a entrega (se cita la seccion)."""
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sdi.modelo import Problema, Parametros, verificar_supuestos


def fd_grad(fun, u, h=1e-6):
    g = np.zeros_like(u)
    for k in range(len(u)):
        e = np.zeros_like(u); e[k] = h
        g[k] = (fun(u + e) - fun(u - e)) / (2 * h)
    return g


def fd_jac(fun, u, h=1e-6):
    return np.array([(fun(u + np.eye(len(u))[k] * h) - fun(u - np.eye(len(u))[k] * h)) / (2 * h)
                     for k in range(len(u))]).T


POLI4 = ((80, 60), (940, 40), (970, 900), (60, 850))      # K = 4 lados


class TestObjetivo(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_gradiente_y_hessiana_vs_diferencias_finitas(self):
        """Informe 6.4: gradiente y Hessiana exactos (error ~1e-11 con n=3)."""
        for kappa in (0.0, 0.4):
            pr = Problema(Parametros(n=3, kappa=kappa))
            u = pr.proyectar(self.rng.normal(0, 4, 6))
            self.assertLess(np.abs(pr.grad_f(u) - fd_grad(pr.f, u)).max(), 1e-8)
            H = pr.hess_f(u)
            self.assertLess(np.abs(H - fd_jac(pr.grad_f, u)).max(), 1e-8)
            self.assertLess(np.abs(H - H.T).max(), 1e-14)

    def test_F_en_0_1(self):
        pr = Problema(Parametros(n=10, kappa=0.9))
        self.assertTrue(np.all(pr.sigu > 0))
        for _ in range(5):
            self.assertTrue(0 <= pr.F(pr.proyectar(self.rng.normal(0, 5, 20))) <= 1)

    def test_cota_del_gradiente(self):
        """Informe 4.2: ||grad_i F|| <= exp(-1/2)/sigma_min."""
        pr = Problema(Parametros(n=10))
        for _ in range(5):
            u = pr.proyectar(self.rng.normal(0, 5, 20))
            G = -pr.grad_f(u).reshape(-1, 2)           # en unidades escaladas: sigma_min = 1
            self.assertTrue(np.all(np.linalg.norm(G, axis=1) <= np.exp(-0.5) + 1e-12))

    def test_simetria_por_permutacion(self):
        """Informe 4.6: F no cambia al permutar sensores (n! copias)."""
        pr = Problema(Parametros(n=6))
        u = pr.proyectar(self.rng.normal(0, 5, 12)).reshape(-1, 2)
        self.assertAlmostEqual(pr.F(u.ravel()), pr.F(u[self.rng.permutation(6)].ravel()), places=13)

    def _dos_puntos(self, n, sigma0=1.0):
        pA = np.array([500.0, 500.0]); pB = pA + np.array([4 * sigma0, 0.0])
        par = Parametros(n=n, sigma0=sigma0)
        return Problema(par, P=np.array([pA, pB]), w=np.array([0.5, 0.5]), rho=np.zeros(2)), pA, pB

    def test_contraejemplo_no_concavidad(self):
        """Informe 4.3: F(xa)=F(xb)=1 y F(xm)=1-(1-e^-2)^2 ~ 0.25."""
        pr, pA, pB = self._dos_puntos(2, sigma0=50.0)
        pB = pA + np.array([200.0, 0]); pr = Problema(Parametros(n=2), P=np.array([pA, pB]), w=np.array([1., 1.]), rho=np.zeros(2))
        xa, xb = np.array([pA, pB]), np.array([pB, pA])
        Fa, Fb, Fm = pr.F(pr.a_u(xa)), pr.F(pr.a_u(xb)), pr.F(pr.a_u((xa + xb) / 2))
        self.assertAlmostEqual(Fa, 1.0, places=10); self.assertAlmostEqual(Fb, 1.0, places=10)
        self.assertAlmostEqual(Fm, 1 - (1 - np.exp(-2)) ** 2, places=12)
        self.assertLess(Fm, 0.5 * (Fa + Fb))

    def test_ejemplo_silla_interior(self):
        """Informe 6.10, ejemplo 1: n=1, m punto medio => grad F=0 y Hessiana diag(3e^-2, -e^-2)/sigma0^2 (=0.4060, -0.1353 con sigma0=1)."""
        pr, pA, pB = self._dos_puntos(1, sigma0=1.0)
        u = pr.a_u(((pA + pB) / 2)[None])
        self.assertLess(np.abs(pr.grad_f(u)).max(), 1e-14)
        ev = np.sort(np.linalg.eigvalsh(-pr.hess_f(u)))        # Hessiana de F = -hess f
        self.assertAlmostEqual(ev[0], -np.exp(-2), places=10)
        self.assertAlmostEqual(ev[1], 3 * np.exp(-2), places=10)

    def test_ejemplo_sensores_coincidentes(self):
        """Informe 6.10, ejemplo 2: x1=x2=m es KKT, d^T hess F d = 0.8486 y F(m,m)=0.252 < F(m+-0.3 e)=0.290."""
        pr, pA, pB = self._dos_puntos(2, sigma0=1.0)
        m = (pA + pB) / 2; e = np.array([1.0, 0.0])
        u = pr.a_u(np.array([m, m]))
        self.assertLess(np.abs(pr.grad_f(u)).max(), 1e-14)
        d = np.r_[e, -e]
        self.assertAlmostEqual(d @ (-pr.hess_f(u)) @ d, 0.8486, places=3)
        self.assertAlmostEqual(pr.F(u), 0.252, places=3)
        self.assertAlmostEqual(pr.F(pr.a_u(np.array([m + 0.3 * e, m - 0.3 * e]))), 0.290, places=3)


class TestRestriccionesYGeometria(unittest.TestCase):
    def test_cuenta_de_restricciones(self):
        """Informe 5.4: m = n(K+5): 50 si Omega es el cuadro (K=0), 90 con K=4."""
        self.assertEqual(Problema(Parametros(n=10)).m, 50)
        self.assertEqual(Problema(Parametros(n=10, vertices=POLI4)).m, 90)

    def test_jacobiana_y_hessiana_de_restricciones(self):
        rng = np.random.default_rng(1)
        for kw in ({}, {"vertices": POLI4}, {"sep": True}):
            pr = Problema(Parametros(n=5, **kw))
            u = pr.proyectar(rng.normal(0, 4, 10))
            self.assertLess(np.abs(pr.jac(u) - fd_jac(pr.g, u)).max(), 1e-6)
            mu = rng.random(pr.m)
            self.assertLess(np.abs(pr.hess_g_mu(mu) - fd_jac(lambda v: pr.jac(v).T @ mu, u)).max(), 1e-6)

    def test_conjunto_factible_convexo(self):
        """Informe 4.4: F = C^n es convexo: el punto medio de dos factibles es factible."""
        rng = np.random.default_rng(2)
        pr = Problema(Parametros(n=4, vertices=POLI4))
        for _ in range(50):
            a, b = pr.proyectar(rng.normal(0, 6, 8)), pr.proyectar(rng.normal(0, 6, 8))
            self.assertLess(pr.viol((a + b) / 2), 1e-12)

    def test_proyeccion(self):
        """Proyeccion euclidea: factible, idempotente y cumple la desigualdad variacional (v-y)^T(z-y) <= 0."""
        rng = np.random.default_rng(3)
        pr = Problema(Parametros(n=1, vertices=POLI4))
        for _ in range(60):
            v = rng.normal(0, 9, 2); y = pr.proyectar(v)
            self.assertLess(pr.viol(y), 1e-12)
            self.assertLess(np.abs(pr.proyectar(y) - y).max(), 1e-10)
            for _ in range(10):
                z = pr.proyectar(rng.normal(0, 9, 2))
                self.assertLess((v - y) @ (z - y), 1e-9)

    def test_gateway_interior_y_F_no_vacio(self):
        pr = Problema(Parametros(n=3))
        self.assertLess(np.max(pr.g(np.tile(pr.gu, 3))), 0)          # Slater: g estricto en el interior


class TestSupuestos(unittest.TestCase):
    def test_pendiente_y_panel(self):
        """Informe 1.2 y 1.3 (paso 1 de 7.5): ||grad z|| <= t_max y A >= (P0+c_tx R^gamma)/(eta I_min)."""
        par = Parametros(); pr = Problema(par)
        v = verificar_supuestos(par, pr.terreno)
        self.assertTrue(v["ok_pendiente"] and v["ok_panel"])
        self.assertLessEqual(v["pend_max_deg"], par.s_max_deg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
