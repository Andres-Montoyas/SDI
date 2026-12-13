"""
Entorno gráfico del SDI: modela el problema por etapas.

    python app.py                 # visor interactivo (ventana)
    python app.py --exportar      # genera PNG por etapa + GIF de la optimización
    python app.py --recalcular    # ignora la caché y vuelve a optimizar

Etapas: 1 Terreno | 2 Riesgo | 3 Objetivo F | 4 Restricciones | 5 Inicialización
        6 Optimización (animada) | 7 Resultados y verificación

Teclas: ←/→ cambia de iteración, espacio = play/pausa, 1..7 = etapa.
Etapa 3: clic en el mapa mueve el sensor más cercano (explora F a mano).
"""
import os, sys, argparse
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

# ---------------- paleta (validada, ver entregables/README) ----------------
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
AZUL, NARANJA, AQUA, VIOLETA, ROJO = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"
RAMPA_AZUL = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
RAMPA_NAR = ["#fff1e8", "#f9b48c", "#f47230", "#b8480f", "#6e2a08"]
RAMPA_GRIS = ["#f4f4f4", "#b5b5b5", "#6b6b6b", "#2e2e2e"]


def _args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exportar", action="store_true")
    ap.add_argument("--recalcular", action="store_true")
    return ap.parse_args()


ARGS = _args() if __name__ == "__main__" else argparse.Namespace(exportar=False, recalcular=False)
import matplotlib
if ARGS.exportar:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.widgets import RadioButtons, Slider, Button
from matplotlib.patches import Circle

from sdi.pipeline import ejecutar
from sdi.modelo import capas_riesgo

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#c2c2c2",
                     "axes.titlesize": 10, "axes.labelsize": 8.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "mathtext.default": "regular"})
CM_AZUL = LinearSegmentedColormap.from_list("az", RAMPA_AZUL)
CM_NAR = LinearSegmentedColormap.from_list("na", RAMPA_NAR)
CM_GRIS = LinearSegmentedColormap.from_list("gr", RAMPA_GRIS)
CM_BIN = ListedColormap(["#e7e7e7", "#84b9f3"])

ETAPAS = [
    dict(nom="1  Terreno", capas=[("z", "Cota z(x,y)"), ("pend", "Pendiente s(x)"), ("sol", "Factor solar f(x)")],
         txt=("Terreno analítico (suma de gaussianas): C$^\\infty$, así que\n"
              "$\\nabla z$ es exacto y la pendiente $s=\\arctan||\\nabla z||$\n"
              "es derivable (R3: $s\\leq s_{max}$).\n"
              "N&W §2.1: los métodos de gradiente exigen suavidad.")),
    dict(nom="2  Riesgo w(p)", capas=[("w", "Riesgo total w(p)"), ("veg", "Combustible"), ("pen", "Pendiente"),
                                      ("acc", "Accesos"), ("his", "Historial")],
         txt=("$w(p)=\\sum_k \\alpha_k r_k(p)$,  $W=\\sum_p w(p)$.\n"
              "Pesos $\\alpha=(0.4,0.3,0.2,0.1)$ (supuesto).\n"
              "$w/W$ suma 1: normaliza el objetivo en [0,1].")),
    dict(nom="3  Objetivo F(x)", capas=[("pdet", "P detección (config. manual)"), ("w", "Riesgo w(p)")],
         txt=("$P_i(p)=\\exp(-||p-x_i||^2/2\\sigma^2)$,  $P_{det}=1-\\prod(1-P_i)$\n"
              "$F=\\frac{1}{W}\\sum_p w(p)P_{det}(p)$.  Clic: mueve un sensor.\n"
              "F es C$^\\infty$ pero NO cóncava (contraejemplo n=2:\n"
              "F=1 en dos puntos, F=0.25 en el medio).")),
    dict(nom="4  Restricciones", capas=[("todas", "Factible (todas)"), ("pend", "R3 pendiente"),
                                        ("alc", "R5 alcance LoRa"), ("ene", "R6 energía"), ("zona", "R2 zona")],
         txt=("$g_k(x)\\leq 0$: cotas, zona, pendiente, separación, alcance, energía.\n"
              "Mapa: dónde UN sensor cumple cada una. R4 (separación)\n"
              "es complemento de una bola: conjunto factible no convexo.\n"
              "Compacto + F continua => existe máximo (Weierstrass).")),
    dict(nom="5  Inicialización", capas=[],
         txt=("F no convexa => varios óptimos locales (y $n!$ copias por\n"
              "simetría). Multi-inicio: k-means ponderado por w y\n"
              "muestreo $\\propto$ w. Los puntos iniciales pueden ser\n"
              "infactibles: el método de penalización lo tolera.")),
    dict(nom="6  Optimización", capas=[("pdet", "Cobertura P detección"), ("w", "Riesgo w(p)"), ("z", "Terreno")],
         txt=("Lagrangiano aumentado (N&W §17.4), subproblema por gradiente\n"
              "proyectado + Armijo (§3.1, §16.7):\n"
              "$L_A=-F+\\sum \\frac{1}{2\\mu}[\\max(0,\\lambda_k+\\mu g_k)^2-\\lambda_k^2]$\n"
              "$\\lambda_k \\leftarrow \\max(0,\\lambda_k+\\mu g_k)$ en cada ciclo externo.")),
    dict(nom="7  Resultados", capas=[("pdet", "Cobertura (final)"), ("w", "Riesgo w(p)")],
         txt=("KKT (N&W cap. 12): $\\nabla f+\\sum\\lambda_k\\nabla g_k=0$,\n"
              "$\\lambda\\geq 0$, $\\lambda_k g_k=0$. Residuo por NNLS.\n"
              "Contraste con SQP (cap. 18) y con multi-inicio.\n"
              "La malla uniforme es INFACTIBLE: referencia de F sin restricciones.")),
]


class Visor:
    def __init__(self, datos, res=101):
        self.d = datos
        self.prob = datos["prob"]
        self.par = self.prob.par
        L = self.par.L
        self.L = L
        g = np.linspace(0, L, res)
        self.X, self.Y = np.meshgrid(g, g)
        T = self.prob.terreno
        self.Z = T.z(self.X, self.Y)
        self.capas = {"z": self.Z, "pend": T.pendiente_deg(self.X, self.Y), "sol": T.factor_solar(self.X, self.Y)}
        c = capas_riesgo(T, self.X, self.Y)
        a = self.par.alfa
        self.capas.update(veg=c["veg"], pen=c["pen"], acc=c["acc"], his=c["his"],
                          w=a[0] * c["veg"] + a[1] * c["pen"] + a[2] * c["acc"] + a[3] * c["his"])
        self.feas = self.prob.factibilidad_mapa(self.X, self.Y)
        self.pts = np.c_[self.X.ravel(), self.Y.ravel()]
        self.sig_g = self.par.sigma0 * (1 - self.par.kappa * c["veg"]).ravel()
        self.etapa = 0
        self.capa = None
        self.run = datos["mejor"]
        self.k = 0
        self.S_man = datos["S_unif"].copy()
        self.sel_inicio = 0
        self.playing = False
        self.timer = None
        self._build()
        self.set_etapa(0)

    # ------------------------------------------------------------ layout
    def _build(self):
        self.fig = plt.figure(figsize=(16, 9), facecolor="white")
        self.fig.canvas.manager.set_window_title("SDI - Sistema de Detección de Incendios") if hasattr(self.fig.canvas, "manager") and self.fig.canvas.manager else None
        f = self.fig
        self.ax_title = f.add_axes([0.01, 0.925, 0.98, 0.07]); self.ax_title.axis("off")
        self.ax_stage = f.add_axes([0.01, 0.52, 0.19, 0.34], facecolor="white")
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
        self.radio_stage = RadioButtons(self.ax_stage, [e["nom"] for e in ETAPAS], active=0, activecolor=AZUL)
        for t in self.radio_stage.labels:
            t.set_fontsize(10)
        self.radio_stage.on_clicked(lambda lab: self.set_etapa([e["nom"] for e in ETAPAS].index(lab)))
        self.ax_stage.set_title("Etapas del proyecto", fontsize=10, loc="left", color=INK, pad=4)
        self.slider = Slider(self.ax_slider, "iter ", 0, 1, valinit=0, valstep=1, color=AZUL)
        self.slider.on_changed(self._on_slider)
        self.btn = Button(self.ax_play, "▶ play", color="#f0f0f0", hovercolor="#dcdcdc")
        self.btn.on_clicked(lambda e: self.toggle_play())
        f.canvas.mpl_connect("key_press_event", self._on_key)
        f.canvas.mpl_connect("button_press_event", self._on_click)
        # artistas del mapa
        self.im = self.ax_map.imshow(self.capas["z"], origin="lower", extent=[0, self.L, 0, self.L],
                                     cmap=CM_GRIS, interpolation="bilinear", zorder=0)
        self.cb = self.fig.colorbar(self.im, cax=self.ax_cb); self.ax_cb.tick_params(labelsize=7)
        self.cont = self.ax_map.contour(self.X, self.Y, self.Z, 12, colors="#ffffff", linewidths=0.4, alpha=0.5, zorder=1)
        self.ax_map.set_xlabel("Este [m]"); self.ax_map.set_ylabel("Norte [m]")
        self.ax_map.set_aspect("equal")
        for cx, cy, r in self.par.zonas_excl:
            self.ax_map.add_patch(Circle((cx, cy), r, fill=False, ec=ROJO, lw=1.6, ls="-", hatch="///", zorder=2))
            self.ax_map.text(cx, cy + r + 15, "reserva (R2)", color=ROJO, ha="center", fontsize=8, zorder=6)
        g = self.prob.gw
        self.ax_map.plot(*g, "D", color=VIOLETA, mec="white", ms=9, zorder=7)
        self.ax_map.text(g[0] + 18, g[1] - 40, "gateway", color=VIOLETA, fontsize=8, zorder=7)
        self.c_R = Circle(tuple(g), self.par.R, fill=False, ec=VIOLETA, lw=1.1, ls="--", zorder=2)
        self.ax_map.add_patch(self.c_R)
        self.ax_map.set_xlim(0, self.L); self.ax_map.set_ylim(0, self.L)
        self.sc_ini = self.ax_map.scatter([], [], s=70, facecolors="none", edgecolors=NARANJA, lw=1.8, zorder=5)
        self.sc = self.ax_map.scatter([], [], s=75, c=INK, edgecolors="white", lw=1.2, zorder=8)
        self.trails = [self.ax_map.plot([], [], "-", color=NARANJA, lw=1.1, alpha=0.8, zorder=4)[0] for _ in range(self.prob.n)]
        self.dcircs = []
        self.lbl = []
        # 3D
        Zs = self.Z[::2, ::2]; Xs = self.X[::2, ::2]; Ys = self.Y[::2, ::2]
        nz = (Zs - Zs.min()) / (Zs.max() - Zs.min())
        self.surf = self.ax3d.plot_surface(Xs, Ys, Zs, facecolors=CM_GRIS(0.15 + 0.6 * (1 - nz)), rstride=1, cstride=1,
                                           linewidth=0, antialiased=False, shade=True)
        self.ax3d.set_xlabel("Este", labelpad=-6, fontsize=8); self.ax3d.set_ylabel("Norte", labelpad=-6, fontsize=8)
        self.ax3d.set_zlabel("z [m]", labelpad=-4, fontsize=8)
        self.ax3d.tick_params(labelsize=7, pad=-3)
        self.ax3d.view_init(elev=38, azim=-62)
        self.ax3d.set_box_aspect((1, 1, 0.45))
        self.pts3d, = self.ax3d.plot([], [], [], "o", color=INK, mec="white", ms=6, zorder=10)
        self.stems = [self.ax3d.plot([], [], [], "-", color=INK, lw=0.8, alpha=0.7)[0] for _ in range(self.prob.n)]
        self.gw3d, = self.ax3d.plot([g[0]], [g[1]], [self.prob.terreno.z(*g) + 6], "D", color=VIOLETA, mec="white", ms=7)

    # ------------------------------------------------------------ estado
    def hist(self):
        return self.d["corridas"][self.run]["historia"]

    def S_actual(self):
        e = self.etapa
        if e == 2:
            return self.S_man
        if e == 3:
            return self.S_man
        if e == 4:
            return self.d["corridas"][self.sel_inicio]["S0"]
        if e == 5:
            return self.hist()[self.k].S
        if e == 6:
            return self.d["pulido"]["S"]
        return None

    def pdet_mapa(self, S):
        d2 = ((self.pts[:, None, :] - S[None]) ** 2).sum(2)
        Pm = np.exp(-d2 / (2 * self.sig_g[:, None] ** 2))
        return (1 - np.prod(1 - Pm, axis=1)).reshape(self.X.shape)

    # ------------------------------------------------------------ etapas
    def set_etapa(self, e):
        self.etapa = e
        self.stop_play()
        if self.radio_stage.value_selected != ETAPAS[e]["nom"]:
            self.radio_stage.set_active(e)
            return
        capas = ETAPAS[e]["capas"]
        if e == 4:
            capas = [(f"i{i}", f"Inicio: {c['nombre']}") for i, c in enumerate(self.d["corridas"])]
        if getattr(self, "radio_layer", None) is not None:
            self.radio_layer.disconnect_events(); self.radio_layer = None
        self.ax_layer.clear(); self.ax_layer.set_title("Capa del mapa", fontsize=10, loc="left", color=INK)
        self.layer_keys = [c[0] for c in capas]
        self.capa = self.layer_keys[0] if capas else None
        if capas:
            self.radio_layer = RadioButtons(self.ax_layer, [c[1] for c in capas], active=0, activecolor=AZUL)
            for t in self.radio_layer.labels:
                t.set_fontsize(9)
            self.radio_layer.on_clicked(lambda lab, cs=capas: self._on_layer([c[1] for c in cs].index(lab)))
        else:
            self.ax_layer.axis("off")
        n_frames = len(self.hist()) - 1
        self.slider.valmax = max(n_frames, 1); self.slider.ax.set_xlim(0, max(n_frames, 1))
        activo = e == 5
        self.ax_slider.set_visible(activo); self.ax_play.set_visible(activo)
        self.k = 0 if e == 5 else n_frames
        if activo:
            self.slider.set_val(0)
        self.ax_title.clear(); self.ax_title.axis("off")
        self.ax_title.text(0.0, 0.6, "Sistema de Detección de Incendios: ubicación óptima de sensores", fontsize=15,
                           fontweight="bold", color=INK, va="center")
        self.ax_title.text(0.0, 0.05, f"Etapa {ETAPAS[e]['nom'].strip()}   |   Programación No Lineal, UNAL 2026-02", fontsize=10.5,
                           color=INK2, va="center")
        self.ax_txt.clear(); self.ax_txt.axis("off")
        self.ax_txt.text(0.0, 1.0, ETAPAS[e]["txt"], va="top", fontsize=10, color=INK, linespacing=1.55)
        self.redraw()

    def _on_layer(self, i):
        self.capa = self.layer_keys[i]
        if self.etapa == 4:
            self.sel_inicio = i
        self.redraw()

    def _on_slider(self, val):
        if self.etapa == 5:
            self.k = int(val)
            self.redraw()

    # ------------------------------------------------------------ dibujo
    def _capa_img(self):
        e, c = self.etapa, self.capa
        if e == 3:
            return self.feas[c].astype(float), CM_BIN, 0, 1, {"todas": "Factible (todas)", "pend": "pendiente ≤ s_max",
                    "alc": "dentro del alcance LoRa", "ene": "balance de energía", "zona": "fuera de la reserva"}[c]
        if c in ("pdet",) or c is None or (e == 4 and c is None):
            S = self.S_actual()
            if S is None:
                return self.capas["w"], CM_NAR, 0, self.capas["w"].max(), "w(p)"
            return self.pdet_mapa(S), CM_AZUL, 0, 1, "P detección"
        if e == 4:
            return self.capas["w"], CM_NAR, 0, self.capas["w"].max(), "w(p)"
        if c == "z":
            return self.Z, CM_GRIS, self.Z.min(), self.Z.max(), "cota [m]"
        if c == "pend":
            return self.capas["pend"], CM_NAR, 0, 46, "pendiente [°]"
        if c == "sol":
            return self.capas["sol"], CM_NAR.reversed(), 0, 1, "factor solar"
        return self.capas[c], CM_NAR, 0, max(self.capas[c].max(), 1e-9), {"w": "riesgo w", "veg": "combustible", "pen": "pendiente",
                                                                          "acc": "accesos", "his": "historial"}.get(c, c)

    def redraw(self):
        e = self.etapa
        if e == 4:
            S = self.S_actual()
            img, cm, lo, hi, lab = self.capas["w"], CM_NAR, 0, self.capas["w"].max(), "riesgo w(p)"
        else:
            img, cm, lo, hi, lab = self._capa_img()
        self.im.set_data(img); self.im.set_cmap(cm); self.im.set_clim(lo, hi)
        self.cb.update_normal(self.im)
        self.ax_map.set_title(lab, loc="left", fontsize=10, color=INK)
        S = self.S_actual()
        for c in self.dcircs:
            c.remove()
        self.dcircs = []
        for t in self.lbl:
            t.remove()
        self.lbl = []
        mostrar_R = e in (3, 5, 6)
        self.c_R.set_visible(mostrar_R)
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
                ini = self.d["corridas"][self.run]["S0"]
                self.sc_ini.set_offsets(ini)
                H = self.hist()[: self.k + 1]
                for i, t in enumerate(self.trails):
                    t.set_data([h.S[i, 0] for h in H], [h.S[i, 1] for h in H])
            else:
                self.sc_ini.set_offsets(np.empty((0, 2)))
                for t in self.trails:
                    t.set_data([], [])
            if e in (2, 3):
                r = self.par.sigma0 if e == 2 else self.par.d_min / 2
                for s in S:
                    ccc = Circle(tuple(s), r, fill=False, ec="#1757ac", lw=0.9, ls="--", zorder=3)
                    self.ax_map.add_patch(ccc); self.dcircs.append(ccc)
            z = self.prob.terreno.z(S[:, 0], S[:, 1])
            self.pts3d.set_data_3d(S[:, 0], S[:, 1], z + 6)
            for i, s in enumerate(self.stems):
                s.set_data_3d([S[i, 0]] * 2, [S[i, 1]] * 2, [z[i], z[i] + 6])
        self._info(S)
        self._plots()
        self.fig.canvas.draw_idle()

    def _info(self, S):
        e = self.etapa
        ax = self.ax_info; ax.clear(); ax.axis("off")
        lines = []
        pr = self.prob
        if S is not None:
            lines += [("F(x)", f"{pr.F(S):.4f}"), ("viol. máx g", f"{pr.viol_max(S):.2e}")]
        if e == 5:
            h = self.hist()[self.k]
            lines += [("iteración", f"{self.k+1}/{len(self.hist())}"), ("mu", f"{h.mu:g}"),
                      ("paso α", f"{h.paso:.2e}")]
        if e == 6:
            k, ka = self.d["kkt"], self.d["kkt_al"]
            lines += [("KKT rel. (AL+SQP)", f"{k['rel']:.1e}"), ("KKT rel. (solo AL)", f"{ka['rel']:.2f}"),
                      ("restr. activas", f"{len(k['activas'])}")]
        if e == 0:
            lines += [("cota", f"{self.Z.min():.0f}-{self.Z.max():.0f} m"), ("pend. máx", f"{self.capas['pend'].max():.1f}°")]
        if e == 1:
            lines += [("W=Σw", f"{pr.W:.1f}"), ("puntos N", f"{len(pr.P)}")]
        if e == 3:
            lines += [("% área factible", f"{100*self.feas['todas'].mean():.0f}%")]
        y = 1.0
        for k, v in lines:
            ax.text(0.0, y, k, fontsize=10, color=INK2, va="top"); ax.text(1.0, y, v, fontsize=10.5, color=INK, va="top", ha="right",
                                                                           fontweight="bold")
            y -= 0.16

    # ---- gráficos auxiliares (derecha-abajo)
    def _plots(self):
        e = self.etapa
        a1, a2 = self.ax_p1, self.ax_p2
        for a in (a1, a2):
            a.clear(); a.grid(True, color=GRID, lw=0.7); a.set_axisbelow(True)
        pr, d = self.prob, self.d
        if e == 0:
            a1.hist(self.capas["pend"].ravel(), bins=30, color=AZUL, edgecolor="white", lw=0.5)
            a1.axvline(self.par.s_max, color=ROJO, lw=1.4); a1.text(self.par.s_max + 0.6, a1.get_ylim()[1] * 0.85, "$s_{max}$", color=ROJO, fontsize=9)
            a1.set_title("Distribución de pendientes [°]", loc="left", fontsize=9.5, color=INK)
            x = np.linspace(0, self.L, 200)
            a2.plot(x, pr.terreno.z(x, np.full_like(x, self.par.gateway[1])), color=INK, lw=1.8)
            a2.set_title("Corte Oeste-Este a la altura del gateway", loc="left", fontsize=9.5, color=INK)
            a2.set_xlabel("Este [m]"); a2.set_ylabel("z [m]")
        elif e == 1:
            a1.hist(pr.w, bins=30, color=NARANJA, edgecolor="white", lw=0.5)
            a1.set_title("Distribución de w(p) en la malla", loc="left", fontsize=9.5, color=INK)
            al = self.par.alfa
            a2.bar(["veg", "pend", "acc", "hist"], al, color=[AZUL, NARANJA, AQUA, VIOLETA], width=0.6)
            a2.set_title(r"Pesos $\alpha_k$ (suman 1)", loc="left", fontsize=9.5, color=INK)
        elif e == 2:
            r = np.linspace(0, 4 * self.par.sigma0, 200)
            a1.plot(r, np.exp(-r**2 / (2 * self.par.sigma0**2)), color=AZUL, lw=2)
            a1.axvline(self.par.sigma0, color=INK2, lw=1, ls="--"); a1.text(self.par.sigma0 + 3, 0.8, r"$\sigma_0$: P=0.61", fontsize=8.5, color=INK2)
            a1.set_title(r"Detección de 1 sensor $P_i$ vs distancia", loc="left", fontsize=9.5, color=INK)
            a1.set_xlabel("distancia [m]")
            Fk = [pr.F(self.S_man[:k]) for k in range(1, pr.n + 1)]
            a2.plot(range(1, pr.n + 1), Fk, "o-", color=AZUL, lw=2, ms=5)
            a2.set_title("F al sumar sensores (rendimientos decrecientes)", loc="left", fontsize=9.5, color=INK)
            a2.set_xlabel("n° de sensores")
        elif e == 3:
            nom = {"pend": "R3", "alc": "R5", "ene": "R6", "zona": "R2", "todas": "todas"}
            ks = ["pend", "alc", "ene", "zona", "todas"]
            a1.bar([nom[k] for k in ks], [100 * self.feas[k].mean() for k in ks], color=AZUL, width=0.6)
            a1.set_title("% de la región donde un sensor cumple", loc="left", fontsize=9.5, color=INK)
            g = pr.g(self.S_man)
            nm = pr.nombres_restricciones()
            grupos = ["R3 pendiente", "R5 alcance LoRa", "R6 energía", "R2 zona excluida 1", "R4 separación"]
            gm = [max(0.0, float(max(g[i] for i in range(len(nm)) if nm[i] == k))) for k in grupos]
            a2.bar(["R3", "R5", "R6", "R2", "R4"], gm, color=ROJO, width=0.6)
            a2.set_title(r"Violación máx. de la config. manual ($g_k^+$)", loc="left", fontsize=9.5, color=INK)
        elif e == 4:
            F0 = [c["S0"] for c in d["corridas"]]
            a1.bar(range(1, len(F0) + 1), [pr.F(s) for s in F0], color=NARANJA, width=0.6)
            a1.set_title("F inicial de cada arranque", loc="left", fontsize=9.5, color=INK)
            a2.bar(range(1, len(F0) + 1), [pr.viol_max(s) for s in F0], color=ROJO, width=0.6)
            a2.set_title("Violación inicial (infactible)", loc="left", fontsize=9.5, color=INK)
            a2.set_xlabel("arranque")
        elif e == 5:
            H = self.hist(); it = np.arange(len(H))
            a1.plot(it, [h.F for h in H], color=AZUL, lw=2, label="Lagr. aumentado")
            qp = d["qp"]["historia"] if self.run == d["mejor"] else []
            if len(qp):
                a1.plot(np.linspace(0, len(H) - 1, len(qp)), [h.F for h in qp], color=INK2, lw=1.2, ls="--", label="Penalización pura")
            a1.axvline(self.k, color=NARANJA, lw=1.5)
            a1.legend(frameon=False, fontsize=8, loc="lower right")
            a1.set_title("F(x_k) (maximizar)", loc="left", fontsize=9.5, color=INK)
            a2.semilogy(it, np.maximum([h.viol for h in H], 1e-9), color=ROJO, lw=1.8)
            a2.axvline(self.k, color=NARANJA, lw=1.5)
            a2.set_title("Violación máxima de restricciones", loc="left", fontsize=9.5, color=INK)
            a2.set_xlabel("iteración (cuadros)")
        else:
            nom = ["Uniforme\n(infact.)", "Pen.\npura", "Lagr.\naumen.", "SQP", "Lagr.+\nSQP"]
            b = d["corridas"][d["mejor"]]
            val = [d["F_unif"], d["qp"]["F"], b["F"], d["slsqp"]["F"], d["pulido"]["F"]]
            col = [INK2, AZUL, AZUL, AZUL, AZUL]
            a1.bar(range(5), val, color=col, width=0.6); a1.set_xticks(range(5)); a1.set_xticklabels(nom, fontsize=7.5)
            for i, v in enumerate(val):
                a1.text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=8, color=INK)
            a1.set_title("F por método (mismo arranque)", loc="left", fontsize=9.5, color=INK)
            a2.bar(range(1, len(d["corridas"]) + 1), [c["F"] for c in d["corridas"]], color=AZUL, width=0.6)
            a2.set_title("F final por arranque (multi-inicio)", loc="left", fontsize=9.5, color=INK)
            a2.set_xlabel("arranque")

    # ------------------------------------------------------------ interacción
    def _on_key(self, ev):
        if ev.key in ("1", "2", "3", "4", "5", "6", "7"):
            self.set_etapa(int(ev.key) - 1)
        elif ev.key == " ":
            self.toggle_play()
        elif ev.key in ("right", "left") and self.etapa == 5:
            self.slider.set_val(int(np.clip(self.k + (1 if ev.key == "right" else -1), 0, self.slider.valmax)))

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
            self.timer = self.fig.canvas.new_timer(interval=40)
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
        self.slider.set_val(min(self.k + max(1, int(self.slider.valmax // 150)), self.slider.valmax))


# --------------------------------------------------------------------------
def exportar(v, carpeta):
    os.makedirs(carpeta, exist_ok=True)
    from PIL import Image
    for e in range(7):
        v.set_etapa(e)
        if e == 5:
            n = len(v.hist()) - 1
            for tag, k in (("inicio", 0), ("medio", n // 3), ("final", n)):
                v.slider.set_val(k)
                v.fig.savefig(os.path.join(carpeta, f"etapa6_optimizacion_{tag}.png"), dpi=110)
        else:
            if e == 2:
                v.redraw()
            v.fig.savefig(os.path.join(carpeta, f"etapa{e+1}.png"), dpi=110)
    v.set_etapa(5)
    n = len(v.hist()) - 1
    idx = sorted(set(np.linspace(0, n, 70).astype(int)) | set(range(0, min(n, 12))))
    frames = []
    for k in idx:
        v.slider.set_val(int(k)); v.fig.canvas.draw()
        im = Image.fromarray(np.asarray(v.fig.canvas.buffer_rgba())).convert("RGB").resize((1120, 630))
        frames.append(im.convert("P", palette=Image.ADAPTIVE, colors=128))
    frames[0].save(os.path.join(carpeta, "optimizacion.gif"), save_all=True, append_images=frames[1:] + [frames[-1]] * 12,
                   duration=90, loop=0, optimize=True)
    print("exportado en", carpeta)


if __name__ == "__main__":
    print("Cargando/calculando resultados (la primera vez tarda ~30 s)...")
    datos = ejecutar(usar_cache=not ARGS.recalcular)
    v = Visor(datos)
    if ARGS.exportar:
        exportar(v, os.path.join(AQUI, "entregables", "figuras"))
    else:
        plt.show()
