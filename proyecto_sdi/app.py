"""
Entorno grafico del SDI: modela el problema (P').
    python app.py                    # visor interactivo; caso principal: R=300 m, Omega poligonal (K=4)
    python app.py --R 550            # otro alcance LoRa (con R>~390 m el optimo es interior: sin multiplicadores)
    python app.py --rect             # Omega = cuadro completo (K=0)
    python app.py --exportar         # PNG por etapa + GIF de la optimizacion
    python app.py --recalcular       # ignora la cache y vuelve a resolver

Etapas: 1 Terreno | 2 Riesgo | 3 Objetivo F | 4 Restricciones | 5 Inicializacion
        6 Optimizacion (SQP animado) | 7 Resultados y verificacion | 8 Sensibilidad al alcance R

Teclas: 1..8 cambia de etapa; <- -> avanza iteracion (etapa 6) o R (etapa 8); espacio = play/pausa;
        n / p = siguiente / anterior inicio en las etapas 5 y 6.  Etapa 3: clic en el mapa mueve un sensor.
"""
import os, sys, argparse
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)


def _args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exportar", action="store_true")
    ap.add_argument("--recalcular", action="store_true")
    ap.add_argument("--R", type=float, default=300.0, help="alcance LoRa nodo-gateway [m] (caso principal: 300)")
    ap.add_argument("--rect", action="store_true", help="Omega = cuadro completo (K=0) en vez del poligono")
    return ap.parse_args()


ARGS = _args() if __name__ == "__main__" else argparse.Namespace(exportar=False, recalcular=False, R=300.0, rect=False)
import matplotlib
if ARGS.exportar:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.widgets import RadioButtons, Slider, Button
from matplotlib.patches import Circle, Rectangle

from sdi.modelo import Parametros, Problema, capas_riesgo, caso_principal
from sdi.pipeline import ejecutar

# ---------------- paleta (validada con el validador de la skill de dataviz) ----------------
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
AZUL, NARANJA, AQUA, VIOLETA, ROJO = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"
RAMPA_AZUL = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
RAMPA_NAR = ["#fff1e8", "#f9b48c", "#f47230", "#b8480f", "#6e2a08"]
RAMPA_GRIS = ["#f4f4f4", "#b5b5b5", "#6b6b6b", "#2e2e2e"]

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#c2c2c2",
                     "axes.titlesize": 10, "axes.labelsize": 8.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "mathtext.default": "regular"})
CM_AZUL = LinearSegmentedColormap.from_list("az", RAMPA_AZUL)
CM_NAR = LinearSegmentedColormap.from_list("na", RAMPA_NAR)
CM_GRIS = LinearSegmentedColormap.from_list("gr", RAMPA_GRIS)
CM_BIN = ListedColormap(["#e7e7e7", "#84b9f3"])

NOMBRES = ["1  Terreno", "2  Riesgo w(p)", "3  Objetivo F(x)", "4  Restricciones", "5  Inicialización",
           "6  Optimización (SQP)", "7  Resultados", "8  Sensibilidad a R", "9  Pareto en n"]

TXT = {
    0: ("Terreno analítico, $C^\\infty$, escalado para que $||\\nabla z||\\leq t_{max}$ en todo punto.\n"
        "Por eso la pendiente instalable deja de ser restricción (informe 1.2):\n"
        "es redundante. $z$ solo alimenta el riesgo $r_{pen}=||\\nabla z||/t_{max}$."),
    1: ("$w(p)=\\sum_k \\alpha_k r_k(p)\\in[0,1]$,  $W=\\sum_p w(p)$,  $\\alpha=(0.4,0.3,0.2,0.1)$ (supuesto).\n"
        "$w/W$ suma 1: normaliza el objetivo a $[0,1]$."),
    2: ("$P_i(p)=e^{-||p-x_i||^2/2\\sigma^2}$,  $F=\\frac{1}{W}\\sum_p w(p)[1-\\prod_i(1-P_i(p))]$.\n"
        "Clic en el mapa: mueve el sensor más cercano. Gráfico inferior: $F$ sobre el segmento\n"
        "entre dos configuraciones equivalentes ($n=2$): cae a 0.25, luego $F$ NO es cóncava (4.3)."),
    3: ("(P'): solo R1 cotas, R2 zona (vacía si $\\Omega$ es el cuadro) y R3 alcance $||x_i-g||^2\\leq R^2$.\n"
        "$\\mathbb{F}=\\mathcal{C}^n$: convexo y compacto => KKT necesarias (Slater/MFCQ) y proyección barata.\n"
        "Se eliminaron pendiente, energía y separación (esta última se verifica después)."),
    4: ("$F$ no cóncava => varios óptimos locales ($n!$ copias por permutación). Multi-inicio de 60:\n"
        "uniforme, gateway perturbado, k-means ponderado por $w$ y aleatorio $\\propto w$,\n"
        "todos proyectados sobre $\\mathcal{C}$ (todos los inicios son FACTIBLES)."),
    5: ("SQP, búsqueda lineal con mérito $\\ell_1$ y BFGS amortiguado (N&W 18.3 y Proc. 18.2).\n"
        "QP: $\\min \\nabla f^Td+\\frac{1}{2} d^TBd$ s.a. $g+Jd\\leq0$.  Mérito $\\phi=f+\\nu\\sum\\max(0,g_k)$.\n"
        "Cada cuadro es una iteración real. Teclas n/p cambian de inicio."),
    7: ("Cada punto es el óptimo de (P') con otro alcance $R$ (24 inicios, SQP Hessiana exacta).\n"
        "Desliza R: con $R\\gtrsim390$ m el alcance no es activo ($\\mu=0$); por debajo, $\\mu_k>0$ y\n"
        "$dF^*/d(R^2)=\\sum\\beta_i$ mide cuánto ganaría la red con más alcance (informe 6.7)."),
    8: ("Frente de Pareto cobertura-costo (informe 7.5 paso 8, ref. [3]): $F^*(n)$ para $n=2,\\dots,20$ sensores,\n"
        "con costo proporcional a $n$ (24 inicios, SQP Hessiana exacta). Desliza $n$: se ve la red óptima\n"
        "y el rendimiento decreciente de cada sensor adicional frente a la malla uniforme."),
}


class Visor:
    def __init__(self, datos, res=101):
        self.d = datos
        self.prob = datos["prob"]
        self.par = self.prob.par
        self.L = self.par.L
        g = np.linspace(0, self.L, res)
        self.X, self.Y = np.meshgrid(g, g)
        T = self.prob.terreno
        c = capas_riesgo(T, self.X, self.Y)
        a = self.par.alfa
        self.rho_g = c["veg"]
        self.capas = {"z": T.z(self.X, self.Y), "pend": np.degrees(np.arctan(T.norma_grad(self.X, self.Y))),
                      "veg": c["veg"], "pen": c["pen"], "acc": c["acc"], "his": c["his"],
                      "w": a[0] * c["veg"] + a[1] * c["pen"] + a[2] * c["acc"] + a[3] * c["his"]}
        self.Z = self.capas["z"]
        self.reg = self.prob.region_C(self.X, self.Y)
        self.pts = np.c_[self.X.ravel(), self.Y.ravel()]
        self.rho_pts = self.rho_g.ravel()
        cor = datos["corridas"]
        sel = [0, 1] + [i for i, cc in enumerate(cor) if cc["nombre"].startswith("k-means")][:2] + \
              [i for i, cc in enumerate(cor) if cc["nombre"].startswith("aleatorio")][:2]
        if datos["mejor"] not in sel:
            sel.append(datos["mejor"])
        self.sel = sel
        self.run = datos["mejor"]
        self.etapa = 0
        self.capa = None
        self.k = 0
        self.iR = 0
        self.S_man = self.prob.a_fisico(datos["u_unif"]).copy()
        self.playing = False
        self.timer = None
        self.radio_layer = None
        self._build()
        self.set_etapa(0)

    # ------------------------------------------------------------ layout
    def _build(self):
        f = self.fig = plt.figure(figsize=(16, 9), facecolor="white")
        try:
            f.canvas.manager.set_window_title("SDI - Sistema de Detección de Incendios")
        except Exception:
            pass
        self.ax_title = f.add_axes([0.01, 0.925, 0.98, 0.07]); self.ax_title.axis("off")
        self.ax_stage = f.add_axes([0.01, 0.50, 0.19, 0.38], facecolor="white")
        self.ax_layer = f.add_axes([0.01, 0.27, 0.19, 0.21], facecolor="white")
        self.ax_info = f.add_axes([0.01, 0.02, 0.19, 0.23]); self.ax_info.axis("off")
        self.ax_map = f.add_axes([0.235, 0.30, 0.345, 0.60])
        self.ax_cb = f.add_axes([0.588, 0.30, 0.008, 0.60])
        self.ax_slider = f.add_axes([0.35, 0.235, 0.21, 0.025])
        self.ax_play = f.add_axes([0.235, 0.225, 0.05, 0.045])
        self.ax_txt = f.add_axes([0.235, 0.015, 0.36, 0.19]); self.ax_txt.axis("off")
        self.ax3d = f.add_axes([0.61, 0.50, 0.385, 0.42], projection="3d")
        self.ax_p1 = f.add_axes([0.665, 0.285, 0.31, 0.15])
        self.ax_p2 = f.add_axes([0.665, 0.065, 0.31, 0.15])
        self.radio_stage = RadioButtons(self.ax_stage, NOMBRES, active=0, activecolor=AZUL)
        for t in self.radio_stage.labels:
            t.set_fontsize(9.5)
        self.radio_stage.on_clicked(lambda lab: self.set_etapa(NOMBRES.index(lab)))
        self.ax_stage.set_title("Etapas del proyecto", fontsize=10, loc="left", color=INK, pad=4)
        self.slider = Slider(self.ax_slider, "iter ", 0, 1, valinit=0, valstep=1, color=AZUL)
        self.slider.on_changed(self._on_slider)
        self.btn = Button(self.ax_play, "▶ play", color="#f0f0f0", hovercolor="#dcdcdc")
        self.btn.on_clicked(lambda e: self.toggle_play())
        f.canvas.mpl_connect("key_press_event", self._on_key)
        f.canvas.mpl_connect("button_press_event", self._on_click)
        # ---- mapa
        self.im = self.ax_map.imshow(self.Z, origin="lower", extent=[0, self.L, 0, self.L], cmap=CM_GRIS,
                                     interpolation="bilinear", zorder=0)
        self.cb = f.colorbar(self.im, cax=self.ax_cb); self.ax_cb.tick_params(labelsize=7)
        self.ax_map.contour(self.X, self.Y, self.Z, 12, colors="#ffffff", linewidths=0.4, alpha=0.5, zorder=1)
        self.ax_map.set_xlabel("Este [m]"); self.ax_map.set_ylabel("Norte [m]")
        self.ax_map.set_aspect("equal"); self.ax_map.set_xlim(0, self.L); self.ax_map.set_ylim(0, self.L)
        gw = np.array(self.par.gateway)
        self.ax_map.plot(*gw, "D", color=VIOLETA, mec="white", ms=9, zorder=7)
        self.ax_map.text(gw[0] + 18, gw[1] - 40, "gateway", color=VIOLETA, fontsize=8, zorder=7)
        self.c_R = Circle(tuple(gw), self.par.R, fill=False, ec=VIOLETA, lw=1.2, ls="--", zorder=2)
        self.ax_map.add_patch(self.c_R)
        if self.prob.K:
            from matplotlib.patches import Polygon
            self.ax_map.add_patch(Polygon(np.array(self.par.vertices), closed=True, fill=False, ec=ROJO, lw=1.4, zorder=2))
        self.sc_ini = self.ax_map.scatter([], [], s=70, facecolors="none", edgecolors=NARANJA, lw=1.8, zorder=5)
        self.sc = self.ax_map.scatter([], [], s=75, c=INK, edgecolors="white", lw=1.2, zorder=8)
        self.trails = [self.ax_map.plot([], [], "-", color=NARANJA, lw=1.1, alpha=0.85, zorder=4)[0]
                       for _ in range(self.prob.n)]
        self.dcircs = []
        # ---- 3D
        Zs, Xs, Ys = self.Z[::2, ::2], self.X[::2, ::2], self.Y[::2, ::2]
        nz = (Zs - Zs.min()) / (Zs.max() - Zs.min())
        self.ax3d.plot_surface(Xs, Ys, Zs, facecolors=CM_GRIS(0.15 + 0.6 * (1 - nz)), rstride=1, cstride=1,
                               linewidth=0, antialiased=False, shade=True)
        self.ax3d.set_xlabel("Este", labelpad=-6, fontsize=8); self.ax3d.set_ylabel("Norte", labelpad=-6, fontsize=8)
        self.ax3d.set_zlabel("z [m]", labelpad=-4, fontsize=8); self.ax3d.tick_params(labelsize=7, pad=-3)
        self.ax3d.view_init(elev=38, azim=-62); self.ax3d.set_box_aspect((1, 1, 0.45))
        dz = 0.04 * (self.Z.max() - self.Z.min())
        self.dz3 = dz
        self.pts3d, = self.ax3d.plot([], [], [], "o", color=INK, mec="white", ms=6, zorder=10)
        self.stems = [self.ax3d.plot([], [], [], "-", color=INK, lw=0.8, alpha=0.7)[0] for _ in range(max(self.prob.n, 20))]
        self.ax3d.plot([gw[0]], [gw[1]], [self.prob.terreno.z(*gw) + dz], "D", color=VIOLETA, mec="white", ms=7)

    # ------------------------------------------------------------ estado
    def hist(self):
        return self.d["corridas"][self.run]["historia"]

    def S_actual(self):
        e = self.etapa
        if e in (2, 3):
            return self.S_man
        if e == 4:
            return self.prob.a_fisico(self.d["corridas"][self.run]["u0"])
        if e == 5:
            return self.prob.a_fisico(self.hist()[self.k].u)
        if e == 6:
            return self.prob.a_fisico(self.d["corridas"][self.d["mejor"]]["u"])
        if e == 7:
            return self.prob.a_fisico(self.d["sens_R"][self.iR]["u"])
        if e == 8:
            return self.prob.a_fisico(self.d["pareto"][self.iN]["u"])
        return None

    def prob_R(self, R):
        from dataclasses import replace
        return Problema(replace(self.par, R=float(R), c_tx=0.20 / float(R) ** 2))

    def pdet_mapa(self, S):
        return self.prob.Pdet_en(self.prob.a_u(S), self.pts, self.rho_pts).reshape(self.X.shape)

    # ------------------------------------------------------------ etapas
    def set_etapa(self, e):
        self.etapa = e
        self.stop_play()
        if self.radio_stage.value_selected != NOMBRES[e]:
            self.radio_stage.set_active(e)
            return
        capas_por_etapa = {
            0: [("z", "Cota z(x,y)"), ("pend", "Pendiente arctan||∇z||")],
            1: [("w", "Riesgo total w(p)"), ("veg", "Combustible"), ("pen", "Pendiente"), ("acc", "Accesos"),
                ("his", "Historial")],
            2: [("pdet", "P detección (config. manual)"), ("w", "Riesgo w(p)")],
            3: [("C", "C: sensor factible (R1∩R2∩R3)"), ("caja", "R1 cotas"), ("alc", "R3 alcance")]
               + ([("pol", "R2 zona permitida")] if self.prob.K else []),
            4: [(f"i{i}", self.d["corridas"][i]["nombre"]) for i in self.sel],
            5: [("pdet", "Cobertura P detección"), ("w", "Riesgo w(p)"), ("z", "Terreno")],
            6: [("pdet", "Cobertura (óptimo)"), ("w", "Riesgo w(p)")],
            7: [("pdet", "Cobertura (óptimo de ese R)"), ("w", "Riesgo w(p)")],
            8: [("pdet", "Cobertura (óptimo con n sensores)"), ("w", "Riesgo w(p)")],
        }
        capas = capas_por_etapa[e]
        if self.radio_layer is not None:
            try:
                self.radio_layer.disconnect_events()
            except Exception:
                pass
            self.radio_layer = None
        self.ax_layer.clear(); self.ax_layer.set_title("Capa del mapa", fontsize=10, loc="left", color=INK)
        self.layer_keys = [c[0] for c in capas]
        self.capa = self.layer_keys[0]
        self.radio_layer = RadioButtons(self.ax_layer, [c[1] for c in capas], active=0, activecolor=AZUL)
        for t in self.radio_layer.labels:
            t.set_fontsize(8.5)
        self.radio_layer.on_clicked(lambda lab, cs=capas: self._on_layer([c[1] for c in cs].index(lab)))
        activo = e in (5, 7, 8)
        self.ax_slider.set_visible(activo); self.ax_play.set_visible(e == 5)
        if e == 5:
            n_frames = len(self.hist()) - 1
            self.slider.valmax = max(n_frames, 1); self.slider.ax.set_xlim(0, max(n_frames, 1))
            self.slider.label.set_text("iter ")
            self.k = 0
            self.slider.set_val(0)
        elif e == 7:
            nR = len(self.d["sens_R"]) - 1
            self.slider.valmax = nR; self.slider.ax.set_xlim(0, nR)
            self.slider.label.set_text("R ")
            self.iR = nR
            self.slider.set_val(nR)
        elif e == 8:
            nN = len(self.d["pareto"]) - 1
            self.slider.valmax = nN; self.slider.ax.set_xlim(0, nN)
            self.slider.label.set_text("n ")
            self.iN = [r["n"] for r in self.d["pareto"]].index(self.par.n)
            self.slider.set_val(self.iN)
        self.c_R.set_visible(e in (3, 5, 6))
        self.ax_title.clear(); self.ax_title.axis("off")
        self.ax_title.text(0.0, 0.6, "Sistema de Detección de Incendios: ubicación óptima de sensores", fontsize=15,
                           fontweight="bold", color=INK, va="center")
        alc = "R variable" if e == 7 else f"R = {self.par.R:g} m"
        self.ax_title.text(0.0, 0.05, f"Etapa {NOMBRES[e].strip()}   |   modelo (P') de la 2.ª entrega, {alc}"
                                      "   |   Programación No Lineal, UNAL 2026-02", fontsize=10.5, color=INK2, va="center")
        self.redraw()

    def _on_layer(self, i):
        self.capa = self.layer_keys[i]
        if self.etapa == 4:
            self.run = self.sel[i]
        self.redraw()

    def _on_slider(self, val):
        if self.etapa == 5:
            self.k = int(val); self.redraw()
        elif self.etapa == 7:
            self.iR = int(val); self.redraw()
        elif self.etapa == 8:
            self.iN = int(val); self.redraw()

    # ------------------------------------------------------------ dibujo
    def _capa_img(self):
        e, c = self.etapa, self.capa
        if e == 3:
            nom = {"C": "C = R1∩R2∩R3: donde un sensor es factible", "caja": "R1: dentro del cuadro",
                   "alc": "R3: dentro del alcance LoRa", "pol": "R2: dentro de Ω"}[c]
            return self.reg[c].astype(float), CM_BIN, 0, 1, nom
        if c == "pdet" or (e == 4 and c.startswith("i")):
            S = self.S_actual()
            if S is None:
                return self.capas["w"], CM_NAR, 0, self.capas["w"].max(), "w(p)"
            return self.pdet_mapa(S), CM_AZUL, 0, 1, "P detección"
        if c == "z":
            return self.Z, CM_GRIS, self.Z.min(), self.Z.max(), "cota [m]"
        if c == "pend":
            return self.capas["pend"], CM_NAR, 0, self.par.s_max_deg, "pendiente [°] (tope s_max)"
        nom = {"w": "riesgo w(p)", "veg": "combustible", "pen": "pendiente r_pen", "acc": "accesos", "his": "historial"}
        v = self.capas[c]
        return v, CM_NAR, 0, max(float(v.max()), 1e-9), nom[c]

    def redraw(self):
        e = self.etapa
        img, cm, lo, hi, lab = self._capa_img()
        self.im.set_data(img); self.im.set_cmap(cm); self.im.set_clim(lo, hi)
        self.cb.update_normal(self.im)
        self.ax_map.set_title(lab, loc="left", fontsize=10, color=INK)
        S = self.S_actual()
        for c in self.dcircs:
            c.remove()
        self.dcircs = []
        if e == 8:
            self.slider.valtext.set_text(f"{self.d['pareto'][self.iN]['n']} sensores")
        if e == 7:                                  # el alcance mostrado es el de esa corrida
            self.c_R.set_visible(True); self.c_R.set_radius(self.d["sens_R"][self.iR]["R"])
        else:
            self.c_R.set_radius(self.par.R)
        if S is None:
            self.sc.set_offsets(np.empty((0, 2))); self.sc_ini.set_offsets(np.empty((0, 2)))
            for t in self.trails:
                t.set_data([], [])
            self.pts3d.set_data_3d([], [], [])
            for s in self.stems:
                s.set_data_3d([], [], [])
        else:
            self.sc.set_offsets(S)
            if e == 5:
                self.sc_ini.set_offsets(self.prob.a_fisico(self.d["corridas"][self.run]["u0"]))
                H = [self.prob.a_fisico(h.u) for h in self.hist()[: self.k + 1]]
                for i, t in enumerate(self.trails):
                    t.set_data([h[i, 0] for h in H], [h[i, 1] for h in H])
            else:
                self.sc_ini.set_offsets(np.empty((0, 2)))
                for t in self.trails:
                    t.set_data([], [])
            if e == 3:                                # sensores de la config. manual + radio de deteccion
                for s in S:
                    cc = Circle(tuple(s), self.par.sigma0, fill=False, ec="#1757ac", lw=0.9, ls="--", zorder=3)
                    self.ax_map.add_patch(cc); self.dcircs.append(cc)
            z = self.prob.terreno.z(S[:, 0], S[:, 1])
            self.pts3d.set_data_3d(S[:, 0], S[:, 1], z + self.dz3)
            for i, s in enumerate(self.stems):
                if i < len(S):
                    s.set_data_3d([S[i, 0]] * 2, [S[i, 1]] * 2, [z[i], z[i] + self.dz3])
                else:
                    s.set_data_3d([], [], [])
        if e == 7:
            self.slider.valtext.set_text(f"{self.d['sens_R'][self.iR]['R']:.0f} m")
        self._info(S)
        self._texto()
        self._plots()
        self.fig.canvas.draw_idle()

    def _info(self, S):
        e, pr, d = self.etapa, self.prob, self.d
        ax = self.ax_info; ax.clear(); ax.axis("off")
        lines = []
        if S is not None and e not in (7, 8):
            u = pr.a_u(S)
            lines += [("F(x)", f"{pr.F(u):.4f}"), ("viol. máx g", f"{pr.viol(u):.1e}")]
        if e == 0:
            s = d["supuestos"]
            lines += [("pend. máx", f"{s['pend_max_deg']:.1f}° ≤ {pr.par.s_max_deg:g}°"),
                      ("relieve ×", f"{pr.terreno.lam:.2f}"),
                      ("panel A ≥ A_min", f"{s['A']:.3f} ≥ {s['A_min']:.3f} m²")]
        if e == 1:
            lines += [("W = Σw", f"{pr.W:.1f}"), ("puntos N", f"{len(pr.P)}")]
        if e == 3:
            lines += [("m (n=10)", f"{pr.m}  (1.ª entrega: 125)"), ("área de C", f"{100*self.reg['C'].mean():.0f}% del cuadro")]
        if e == 4:
            c = d["corridas"][self.run]
            lines += [("inicio", c["nombre"][:22]), ("iter. hasta KKT", f"{c['n_iter']}")]
        if e == 5:
            h = self.hist()[self.k]
            lines += [("iteración", f"{self.k}/{len(self.hist())-1}"), ("residuo KKT", f"{h.estac:.1e}"),
                      ("paso α", f"{h.alpha:.2f}"), ("ν mérito", f"{h.nu:.3f}")]
        if e == 6:
            v = d["ver"]
            lines += [("KKT", "se cumple" if v["es_KKT"] else "NO"), ("2.º orden suf.", "sí" if v["suficiente_2o"] else "no"),
                      ("activas", f"{len(v['act'])}"), ("δ_min", f"{v['delta_min']:.0f} m ≥ {pr.par.d_min:g}")]
        if e == 7:
            r = d["sens_R"][self.iR]
            lines += [("alcance R", f"{r['R']:.0f} m"), ("F*(R)", f"{r['F']:.4f}"), ("activas R3", f"{r['n_act']}"),
                      ("ΔF por +10 m", f"{r['dF_dR_10m']:.5f}")]
        if e == 8:
            r = d["pareto"][self.iN]
            lines += [("n sensores", f"{r['n']}"), ("F*(n)", f"{r['F']:.4f}"), ("malla uniforme", f"{r['F_unif']:.4f}"),
                      ("ganancia vs malla", f"{100*(r['F']/r['F_unif']-1):+.0f}%"),
                      ("óptimos locales", f"{r['n_dist']} distintos")]
        y = 1.0
        for k, v in lines:
            ax.text(0.0, y, k, fontsize=9.5, color=INK2, va="top")
            ax.text(1.0, y, v, fontsize=10, color=INK, va="top", ha="right", fontweight="bold")
            y -= 0.15

    def _texto(self):
        e, d = self.etapa, self.d
        self.ax_txt.clear(); self.ax_txt.axis("off")
        if e == 6:
            v = d["ver"]; b = d["corridas"][d["mejor"]]
            fam = ", ".join(f"{k}: {len(x)}" for k, x in v["por_familia"].items()) or "ninguna (óptimo interior)"
            txt = (f"KKT (N&W cap. 12), multiplicadores recalculados por NNLS: ||∇f+Jᵀμ||∞={v['estac']:.1e}, "
                   f"viol={v['viol']:.0e},\nmax|μg|={v['compl']:.0e}, μ≥0.  Restricciones activas: {fam}.\n"
                   f"LICQ: rango={v['rango_act']}/{len(v['act'])}.  2.º orden: λ_min(ZᵀHZ)={v['lam_min_Z']:.1e} > 0 "
                   f"(dim Z={v['dim_Z']}) => máx. local estricto.\n"
                   f"Separación NO impuesta: δ_min={v['delta_min']:.0f} m ≥ d_min={self.par.d_min:g} m (Prop. 2).")
            self.ax_txt.text(0.0, 1.0, txt, va="top", fontsize=9.4, color=INK, linespacing=1.55)
        else:
            self.ax_txt.text(0.0, 1.0, TXT.get(e, ""), va="top", fontsize=9.8, color=INK, linespacing=1.55)

    # ---- graficos auxiliares (derecha-abajo)
    def _plots(self):
        e = self.etapa
        a1, a2 = self.ax_p1, self.ax_p2
        for a in (a1, a2):
            a.clear(); a.grid(True, color=GRID, lw=0.7); a.set_axisbelow(True)
        pr, d, par = self.prob, self.d, self.par
        if e == 0:
            a1.hist(self.capas["pend"].ravel(), bins=30, color=AZUL, edgecolor="white", lw=0.5)
            a1.axvline(par.s_max_deg, color=ROJO, lw=1.4)
            a1.text(par.s_max_deg - 0.4, a1.get_ylim()[1] * 0.85, "$s_{max}$", color=ROJO, fontsize=9, ha="right")
            a1.set_title("Pendientes del terreno de trabajo [°]", loc="left", fontsize=9.5, color=INK)
            x = np.linspace(0, self.L, 200)
            a2.plot(x, pr.terreno.z(x, np.full_like(x, par.gateway[1])), color=INK, lw=1.8)
            a2.set_title("Corte Oeste-Este a la altura del gateway", loc="left", fontsize=9.5, color=INK)
            a2.set_xlabel("Este [m]"); a2.set_ylabel("z [m]")
        elif e == 1:
            a1.hist(pr.w, bins=30, color=NARANJA, edgecolor="white", lw=0.5)
            a1.set_title("Distribución de w(p) en la malla", loc="left", fontsize=9.5, color=INK)
            a2.bar(["veg", "pend", "acc", "hist"], par.alfa, color=[AZUL, NARANJA, AQUA, VIOLETA], width=0.6)
            a2.set_title(r"Pesos $\alpha_k$ (suman 1)", loc="left", fontsize=9.5, color=INK)
        elif e == 2:
            r = np.linspace(0, 4 * par.sigma0, 200)
            a1.plot(r, np.exp(-r ** 2 / (2 * par.sigma0 ** 2)), color=AZUL, lw=2)
            a1.axvline(par.sigma0, color=INK2, lw=1, ls="--")
            a1.text(par.sigma0 + 3, 0.8, r"$\sigma_0$: P=0.61", fontsize=8.5, color=INK2)
            a1.set_title(r"Detección de un sensor $P_i$ vs distancia", loc="left", fontsize=9.5, color=INK)
            a1.set_xlabel("distancia [m]")
            # contraejemplo de no concavidad (informe 4.3): n=2, dos puntos a 4 sigma0
            pA, pB = np.array([500.0, 500.0]), np.array([500.0 + 4 * par.sigma0, 500.0])
            p2 = Problema(Parametros(n=2), P=np.array([pA, pB]), w=np.array([1.0, 1.0]), rho=np.zeros(2))
            t = np.linspace(0, 1, 101)
            Ft = [p2.F(p2.a_u((1 - s) * np.array([pA, pB]) + s * np.array([pB, pA]))) for s in t]
            a2.plot(t, Ft, color=AZUL, lw=2, label="F sobre el segmento")
            a2.plot([0, 1], [Ft[0], Ft[-1]], color=INK2, lw=1, ls="--", label="cuerda (cóncava ⇒ F ≥ cuerda)")
            a2.set_ylim(0, 1.08); a2.set_xlabel("t  (de $x^a$ a $x^b$)")
            a2.legend(frameon=False, fontsize=7.5, loc="lower center")
            a2.set_title(f"No concavidad: F(punto medio) = {Ft[50]:.3f}", loc="left", fontsize=9.5, color=INK)
        elif e == 3:
            cuentas = [("1.ª entrega", 125), ("(P')", pr.m)]
            a1.bar([c[0] for c in cuentas], [c[1] for c in cuentas], color=[INK2, AZUL], width=0.5)
            for i, c in enumerate(cuentas):
                a1.text(i, c[1] + 2, str(c[1]), ha="center", fontsize=9, color=INK)
            a1.set_title("Desigualdades con n=10", loc="left", fontsize=9.5, color=INK)
            ks = [("caja", "R1"), ("alc", "R3"), ("C", "C")]
            a2.bar([k[1] for k in ks], [100 * self.reg[k[0]].mean() for k in ks], color=AZUL, width=0.5)
            a2.set_ylim(0, 105)
            a2.set_title("% del cuadro donde un sensor cumple", loc="left", fontsize=9.5, color=INK)
        elif e == 4:
            F0 = [pr.F(c["u0"]) for c in d["corridas"]]
            a1.hist(F0, bins=15, color=NARANJA, edgecolor="white", lw=0.5)
            a1.set_title(f"F inicial de los {len(F0)} inicios", loc="left", fontsize=9.5, color=INK)
            a2.hist([c["n_iter"] for c in d["corridas"]], bins=15, color=AZUL, edgecolor="white", lw=0.5)
            a2.set_title("Iteraciones SQP-BFGS hasta KKT (por inicio)", loc="left", fontsize=9.5, color=INK)
            a2.set_xlabel("iteraciones")
        elif e == 5:
            H = self.hist()
            it = np.arange(len(H))
            a1.plot(it, [-h.f for h in H], color=AZUL, lw=2, label="SQP-BFGS (este inicio)")
            if self.run == d["mejor"]:
                ce = d["comparacion"]["SQP-Hess.exacta"]["historia"]
                a1.plot(np.arange(len(ce)), [-h.f for h in ce], color=VIOLETA, lw=1.4, label="SQP Hessiana exacta")
                cp = d["comparacion"]["Grad. proyectado"]["historia"]
                a1.plot(np.arange(len(cp)) * 5, [-h.f for h in cp], color=INK2, lw=1.2, ls="--", label="Grad. proyectado")
                ci = d["comparacion"]["Puntos interiores"]["historia"]
                a1.plot(np.arange(len(ci)), [-h.f for h in ci], color=AQUA, lw=1.4, ls="-.", label="Puntos interiores")
                a1.set_xscale("log")
            a1.axvline(max(self.k, 0.8), color=NARANJA, lw=1.5)
            a1.legend(frameon=False, fontsize=7.5, loc="lower right")
            a1.set_title("F(x_k)  (maximizar)", loc="left", fontsize=9.5, color=INK)
            a2.semilogy(it, np.maximum([h.estac for h in H], 1e-12), color=AZUL, lw=2)
            if self.run == d["mejor"]:
                a2.semilogy(np.arange(len(ce)), np.maximum([h.estac for h in ce], 1e-12), color=VIOLETA, lw=1.4)
                a2.semilogy(np.arange(len(cp)) * 5, np.maximum([h.estac for h in cp], 1e-12), color=INK2, lw=1.2, ls="--")
                a2.semilogy(np.arange(len(ci)), np.maximum([h.estac for h in ci], 1e-12), color=AQUA, lw=1.4, ls="-.")
                a2.set_xscale("log")
            a2.axhline(1e-6, color=ROJO, lw=0.9, ls=":"); a2.text(1, 1.5e-6, "tol 1e-6", color=ROJO, fontsize=7.5)
            a2.axvline(max(self.k, 0.8), color=NARANJA, lw=1.5)
            a2.set_title("Residuo de estacionariedad (KKT; grad. proyectado en gris)", loc="left", fontsize=9.5, color=INK)
            a2.set_xlabel("iteración")
        elif e == 6:
            nom = ["Uniforme", "SQP\nBFGS", "SQP\nHess.ex.", "Pun-\ntos int.", "Grad.\nproy.", "SLSQP", "GA\n(5 sem.)"]
            c = d["comparacion"]
            Fga = max(g_["F"] for g_ in d["ga"])
            val = [d["F_unif"], c["SQP-BFGS"]["F"], c["SQP-Hess.exacta"]["F"], c["Puntos interiores"]["F"],
                   c["Grad. proyectado"]["F"], c["SLSQP (SciPy)"]["F"], Fga]
            a1.bar(range(7), val, color=[INK2] + [AZUL] * 5 + [NARANJA], width=0.6); a1.set_xticks(range(7))
            a1.set_xticklabels(nom, fontsize=7.5)
            for i, v in enumerate(val):
                a1.text(i, v + 0.003, f"{v:.4f}", ha="center", fontsize=8, color=INK)
            a1.set_ylim(0, max(val) * 1.15)
            a1.set_title("F por método (mismo inicio; GA: mejor de 5 semillas)", loc="left", fontsize=9.5, color=INK)
            Fs = np.sort([cc["F"] for cc in d["corridas"]])[::-1]
            a2.plot(np.arange(1, len(Fs) + 1), Fs, "o", color=AZUL, ms=4)
            a2.set_ylim(min(Fs) - 0.0005, max(Fs) + 0.0005)
            a2.axhline(Fga, color=NARANJA, lw=1.3, ls="--"); a2.text(len(Fs), Fga, " GA", color=INK, fontsize=8, va="bottom", ha="right")
            a2.set_xlabel("inicio (ordenado)")
            a2.set_title(f"F final de {len(Fs)} inicios: {len(set(np.round(Fs, 5)))} valores distintos", loc="left",
                         fontsize=9.5, color=INK)
        elif e == 8:
            self._plots_pareto(a1, a2)
        else:
            s = d["sens_R"]
            Rs = [r["R"] for r in s]
            a1.plot(Rs, [r["F"] for r in s], "o-", color=AZUL, lw=2, ms=5)
            a1.plot(Rs[self.iR], s[self.iR]["F"], "o", color=NARANJA, ms=10, mfc="none", mew=2)
            a1.set_title("F*(R): óptimo según el alcance LoRa", loc="left", fontsize=9.5, color=INK)
            a2.bar([str(int(r)) for r in Rs], [r["n_act"] for r in s], color=[NARANJA if i == self.iR else AZUL for i in range(len(s))],
                   width=0.6)
            a2.set_title("Restricciones de alcance activas (de 10)", loc="left", fontsize=9.5, color=INK)
            a2.set_xlabel("R [m]")

    def _plots_pareto(self, a1, a2):
        P = self.d["pareto"]; ns = [r["n"] for r in P]
        a1.plot(ns, [r["F"] for r in P], "o-", color=AZUL, lw=2, ms=4, label="óptimo $F^*(n)$")
        a1.plot(ns, [r["F_unif"] for r in P], "s--", color=INK2, lw=1.2, ms=3.5, label="malla uniforme")
        a1.plot(ns[self.iN], P[self.iN]["F"], "o", color=NARANJA, ms=11, mfc="none", mew=2)
        a1.set_xlabel("n (costo ∝ n)"); a1.legend(frameon=False, fontsize=8, loc="lower right")
        a1.set_title("Frente de Pareto cobertura-costo", loc="left", fontsize=9.5, color=INK)
        dF = np.diff([r["F"] for r in P])
        cols = [NARANJA if i + 1 == self.iN else AZUL for i in range(len(dF))]
        a2.bar(ns[1:], dF, color=cols, width=0.7)
        a2.set_xlabel("n"); a2.set_title("Ganancia $F^*(n)-F^*(n-1)$ del sensor n-ésimo", loc="left", fontsize=9.5, color=INK)

    # ------------------------------------------------------------ interaccion
    def _on_key(self, ev):
        if ev.key in tuple("123456789"):
            self.set_etapa(int(ev.key) - 1)
        elif ev.key == " ":
            self.toggle_play()
        elif ev.key in ("right", "left") and self.etapa in (5, 7, 8):
            self.slider.set_val(int(np.clip(self.slider.val + (1 if ev.key == "right" else -1), 0, self.slider.valmax)))
        elif ev.key in ("n", "p") and self.etapa in (4, 5):
            i = self.sel.index(self.run) if self.run in self.sel else 0
            self.run = self.sel[(i + (1 if ev.key == "n" else -1)) % len(self.sel)]
            self.set_etapa(self.etapa) if self.etapa == 5 else self.redraw()

    def _on_click(self, ev):
        if self.etapa == 2 and ev.inaxes is self.ax_map and ev.xdata is not None:
            i = np.argmin(((self.S_man - [ev.xdata, ev.ydata]) ** 2).sum(1))
            self.S_man[i] = [ev.xdata, ev.ydata]
            self.redraw()

    def toggle_play(self):
        if self.etapa != 5:
            return
        if self.playing:
            self.stop_play()
        else:
            if self.k >= self.slider.valmax:
                self.slider.set_val(0)
            self.playing = True
            self.btn.label.set_text("❚❚ pausa")
            self.timer = self.fig.canvas.new_timer(interval=120)
            self.timer.add_callback(self._tick)
            self.timer.start()

    def stop_play(self):
        self.playing = False
        if self.timer is not None:
            self.timer.stop()
        self.btn.label.set_text("▶ play")

    def _tick(self):
        if self.k >= self.slider.valmax:
            self.stop_play(); self.fig.canvas.draw_idle(); return
        self.slider.set_val(min(self.k + 1, self.slider.valmax))


# --------------------------------------------------------------------------
def exportar(v, carpeta, sufijo=""):
    os.makedirs(carpeta, exist_ok=True)
    from PIL import Image
    for e in range(9):
        v.set_etapa(e)
        if e == 5:
            n = len(v.hist()) - 1
            for tag, k in (("inicio", 0), ("medio", n // 3), ("final", n)):
                v.slider.set_val(k)
                v.fig.savefig(os.path.join(carpeta, f"etapa6_sqp_{tag}{sufijo}.png"), dpi=110)
        elif e == 7:
            for tag, i in (("R_min", 0), ("R_max", len(v.d["sens_R"]) - 1), ("R_300", 3)):
                v.slider.set_val(i)
                v.fig.savefig(os.path.join(carpeta, f"etapa8_{tag}{sufijo}.png"), dpi=110)
        elif e == 8:
            for tag, n_ in (("n4", 4), ("n10", 10), ("n20", 20)):
                v.slider.set_val([r["n"] for r in v.d["pareto"]].index(n_))
                v.fig.savefig(os.path.join(carpeta, f"etapa9_{tag}{sufijo}.png"), dpi=110)
        else:
            v.fig.savefig(os.path.join(carpeta, f"etapa{e+1}{sufijo}.png"), dpi=110)
    v.set_etapa(5)
    n = len(v.hist()) - 1
    idx = sorted(set(np.linspace(0, n, 60).astype(int)) | set(range(0, min(n, 10))))
    frames = []
    for k in idx:
        v.slider.set_val(int(k)); v.fig.canvas.draw()
        im = Image.fromarray(np.asarray(v.fig.canvas.buffer_rgba())).convert("RGB").resize((1120, 630))
        frames.append(im.convert("P", palette=Image.ADAPTIVE, colors=128))
    frames[0].save(os.path.join(carpeta, f"optimizacion_sqp{sufijo}.gif"), save_all=True,
                   append_images=frames[1:] + [frames[-1]] * 12, duration=110, loop=0, optimize=True)
    print("exportado en", carpeta)


if __name__ == "__main__":
    print("Cargando/calculando resultados (la primera vez tarda ~1 min)...")
    par = caso_principal(R=ARGS.R, poligono=not ARGS.rect)
    datos = ejecutar(par, usar_cache=not ARGS.recalcular)
    v = Visor(datos)
    if ARGS.exportar:
        exportar(v, os.path.join(AQUI, "entregables", "figuras"), "" if (ARGS.R == 300 and not ARGS.rect) else f"_R{int(ARGS.R)}" + ("_rect" if ARGS.rect else ""))
    else:
        plt.show()
