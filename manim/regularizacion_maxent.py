"""Regularización ℓ₁ en MaxEnt, paso a paso (Phillips, Anderson y Schapire 2006, §2.1).

Versión Manim del explicador interactivo (../explicador/index.html).
Cada paso: primero la idea con una distribución sobre 8 clases de temperatura,
después el mismo concepto en el ejemplo (15 presencias en 1600 píxeles).
Todos los números se calculan aquí con el mismo modelo y la misma semilla que la página.

    manim -pql regularizacion_maxent.py Paso1     (… hasta Paso7)
    manim -qh  regularizacion_maxent.py Paso1 Paso2 Paso3 Paso4 Paso5 Paso6 Paso7
"""
from manim import *
import numpy as np
import re

f2 = lambda x: f"{0.0 if abs(x) < 5e-3 else x:.2f}"

# ---------- Estética viridis ----------
VIRIDIS = ["#440154", "#482878", "#3e4a89", "#31688e", "#26828e",
           "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"]
FONDO = "#0d0614"
TIERRA = "#1f1233"
TEXTO = "#ece6f5"
SUAVE = "#9d8fb5"
COL_MOD = VIRIDIS[4]     # modelo π̂ (azul verdoso)
COL_MUE = VIRIDIS[9]     # muestra / presencias (amarillo)
COL_RES = VIRIDIS[7]     # resultado (verde)
config.background_color = FONDO


def viridis(t):
    t = float(np.clip(t, 0, 1)) * (len(VIRIDIS) - 1)
    i = min(int(np.floor(t)), len(VIRIDIS) - 2)
    return interpolate_color(ManimColor(VIRIDIS[i]), ManimColor(VIRIDIS[i + 1]), t - i)


def bloque(*lineas, x=0.7, y=1.0, ancho_max=6.0):
    """Panel de texto a la derecha. lineas = (texto, tamaño, color)."""
    g = VGroup(*[Text(t, font_size=fs, color=col) for t, fs, col in lineas])
    g.arrange(DOWN, aligned_edge=LEFT, buff=0.16)
    if g.width > ancho_max:
        g.scale_to_fit_width(ancho_max)
    g.move_to([0, y, 0])
    return g.shift(RIGHT * (x - g.get_left()[0]))


# ======================================================================
# 1. Modelo (puerto exacto del JavaScript de la página)
# ======================================================================
M32 = 0xFFFFFFFF


def mulberry32(seed):
    s = [seed & M32]

    def rnd():
        s[0] = (s[0] + 0x6D2B79F5) & M32
        t = ((s[0] ^ (s[0] >> 15)) * (s[0] | 1)) & M32
        t = ((t + (((t ^ (t >> 7)) * (t | 61)) & M32)) & M32) ^ t
        return ((t ^ (t >> 14)) & M32) / 4294967296
    return rnd


G, NP, NT, OPT, SD = 40, 15, 200, 17, 2.2
gauss2 = lambda u, v, cu, cv, s: np.exp(-((u - cu) ** 2 + (v - cv) ** 2) / (2 * s * s))
jj, ii = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
u, v = ii.ravel() * 9 / (G - 1), jj.ravel() * 9 / (G - 1)
ripple = 120 * np.sin(u * 1.7 + v * 0.6) * np.cos(v * 1.3 - u * 0.4)
elev = 350 + 2300 * gauss2(u, v, 6.4, 3.2, 2.3) + 1100 * gauss2(u, v, 1.8, 7.2, 1.5) + 40 * (9 - v) + ripple
T = 27 - 0.0065 * elev
P = 900 + 1800 * (u / 9) + 700 * gauss2(u, v, 2.5, 2.5, 1.8) - 500 * gauss2(u, v, 7, 7.5, 1.6) + 150 * np.sin(u * 2.3) * np.cos(v * 1.9)
N = G * G
rand = mulberry32(7)
wTrue = np.exp(-((T - OPT) ** 2) / (2 * SD * SD))


def draw(n, uniq):
    out, pool = [], [[k, w] for k, w in enumerate(wTrue)]
    while len(out) < n:
        tot = sum(p[1] for p in pool)
        r = rand() * tot
        at = 0
        for at, p in enumerate(pool):
            r -= p[1]
            if r <= 0:
                break
        out.append(pool[at][0])
        if uniq:
            pool.pop(at)
    return np.array(out)


pres, test = draw(NP, True), draw(NT, False)
tl, th, pl, ph = T.min(), T.max(), P.min(), P.max()
KN = [0.2, 0.4, 0.6, 0.8]
zt, zp = (T - tl) / (th - tl), (P - pl) / (ph - pl)
FEAT, Fcols = [], []
for var, z, lo, hi in [("T", zt, tl, th), ("P", zp, pl, ph)]:
    real = (lambda k: f"{lo + k * (hi - lo):.0f}°") if var == "T" else (lambda k: f"{round((lo + k * (hi - lo)) / 50) * 50:.0f}")
    FEAT += [f"{var} lineal", f"{var}²"]; Fcols += [z, z * z]
    for k in KN:
        FEAT.append(f"{var} > {real(k)}"); Fcols.append(np.maximum(0, z - k) / (1 - k))
    for k in KN:
        FEAT.append(f"{var} < {real(k)}"); Fcols.append(np.maximum(0, k - z) / k)
F = np.stack(Fcols, axis=1)
D, DT = F.shape[1], F.shape[1] // 2
emp = F[pres].mean(0)
sdp = F[pres].std(0)
HMAX = np.log(N)


def dist(lam):
    raw = F @ lam
    top = raw.max()
    w = np.exp(raw - top)
    return w / w.sum(), np.log(w.sum()) + top


def solve(beta, l0, iters):
    x, y, t = l0.copy(), l0.copy(), 1.0
    for _ in range(iters):
        p, _ = dist(y)
        z = y - (F.T @ p - emp)
        xn = np.sign(z) * np.maximum(0, np.abs(z) - beta)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = xn + ((t - 1) / tn) * (xn - x)
        x, t = xn, tn
    return x


def resumen(lam, beta):
    p, _ = dist(lam)
    H = -np.sum(p[p > 0] * np.log(p[p > 0]))
    tr = np.log(p[pres]).mean() + HMAX
    te = np.log(p[test]).mean() + HMAX
    return dict(lam=lam, beta=beta, p=p, H=H, tr=tr, te=te, m=F.T @ p,
                act=int(np.sum(lam != 0)), actP=int(np.sum(lam[DT:] != 0)))


BM = [0.0] + [0.05 * (40 / 0.05) ** ((q - 1) / 23) for q in range(1, 25)]
PATH = [None] * len(BM)
_l = np.zeros(D)
for q in range(len(BM) - 1, -1, -1):
    beta = BM[q] * np.maximum(sdp, 0.02) / np.sqrt(NP)
    _l = solve(beta, _l, 3000 if q == 0 else 400)
    lam = np.where(np.abs(_l) < 1e-6, 0, _l)
    PATH[q] = resumen(lam, beta) | {"b": BM[q]}
PEAK = int(np.argmax([e["te"] for e in PATH]))
E0, EP = PATH[0], PATH[PEAK]


def solve_sub(idx, iters=1500):
    beta = np.array([0 if j in idx else 1e9 for j in range(D)], float)
    lam = solve(beta, np.zeros(D), iters)
    p, lnZ = dist(lam)
    H = -np.sum(p * np.log(p))
    ll = -np.log(p[pres]).mean()
    return lam, p, H, ll


L1, P1, H1, LL1 = solve_sub([0])
L2, P2, H2, LL2 = solve_sub([0, 1])
presMeanT, bgMeanT = T[pres].mean(), T.mean()
meanT = lambda p: float(p @ T)


def loss_T(l):
    raw = l * F[:, 0]
    top = raw.max()
    return np.log(np.exp(raw - top).sum()) + top - l * emp[0]


# ---------- El mundo de las 8 clases ----------
TT = np.arange(10, 25, 2)
TK = 8
piT = np.exp(-((TT - 14) ** 2) / (2 * 2.2 ** 2)); piT /= piT.sum()


def sample_toy(m, rng):
    out = []
    for _ in range(m):
        r, k = rng(), 0
        while k < TK - 1:
            r -= piT[k]
            if r <= 0:
                break
            k += 1
        out.append(k)
    return sorted(out)


TS0 = sample_toy(6, mulberry32(5))
H_of = lambda p: abs(float(-np.sum(p[p > 0] * np.log(p[p > 0]))))
mT = lambda p: float(np.dot(p, TT))
fz = (TT - 17) / 7


def gibbs(lam):
    w = np.exp(lam * fz)
    return w / w.sum(), w.sum()


def lam_para_media(mu):
    a, b = -40.0, 40.0
    for _ in range(80):
        c = (a + b) / 2
        a, b = (c, b) if mT(gibbs(c)[0]) < mu else (a, c)
    return (a + b) / 2


MU_S = float(np.mean(TT[TS0]))
LAM4 = lam_para_media(MU_S)
EMP8 = np.bincount(TS0, minlength=TK) / len(TS0)
FZ_S = float(np.mean(fz[TS0]))
loss8 = lambda l: np.log(gibbs(l)[1]) - l * FZ_S


def two_point(a, b, mu):
    w = np.clip((mu - TT[a]) / (TT[b] - TT[a]), 0, 1)
    p = np.zeros(TK); p[a] += 1 - w; p[b] += w
    return p


def CE(q):
    if np.any((q <= 0) & (piT > 1e-12)):
        return np.inf
    return float(-np.sum(piT * np.log(q)))


def l1max8(pt, beta, iters=2500):
    sm = lambda l: np.exp(l - l.max()) / np.exp(l - l.max()).sum()
    x = np.zeros(TK); y = x.copy(); t = 1.0
    for _ in range(iters):
        z = y - (sm(y) - pt)
        xn = np.sign(z) * np.maximum(0, np.abs(z) - beta)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = xn + ((t - 1) / tn) * (xn - x); x, t = xn, tn
    return sm(x)


B7 = np.linspace(0, 0.4, 41)
Q7 = [EMP8.copy()] + [l1max8(EMP8, b) for b in B7[1:]]
CE7 = np.array([CE(q) for q in Q7])
BEST7 = int(np.argmin(CE7))


# ======================================================================
# 2. Piezas gráficas
# ======================================================================
def ejes8(ymax=0.6, centro=LEFT * 3.4 + DOWN * 0.55, xl=5.8, yl=3.0):
    paso = 0.2 if ymax < 1 else 0.5
    ax = Axes(x_range=[9, 25, 2], y_range=[0, ymax, paso], x_length=xl, y_length=yl, tips=False,
              axis_config={"color": SUAVE, "stroke_width": 1.5, "include_ticks": False}).move_to(centro)
    lab = VGroup(*[Text(f"{t}°", font_size=15, color=SUAVE).next_to(ax.c2p(t, 0), DOWN, buff=0.1) for t in TT])
    ylab = VGroup(*[Text(f"{y:g}", font_size=15, color=SUAVE).next_to(ax.c2p(9, y), LEFT, buff=0.1)
                    for y in np.arange(0, ymax + 1e-9, paso)])
    return ax, VGroup(ax, lab, ylab)


def barras(ax, p, color=COL_MOD, lado=None, opac=0.9):
    g = VGroup()
    for k, t in enumerate(TT):
        a, b = (t - 0.8, t + 0.8) if lado is None else ((t - 0.8, t) if lado == "izq" else (t, t + 0.8))
        p0, p1 = ax.c2p(a, 0), ax.c2p(b, max(p[k], 1e-4))
        r = Rectangle(width=p1[0] - p0[0], height=p1[1] - p0[1], stroke_width=0, fill_color=color, fill_opacity=opac)
        g.add(r.move_to((p0 + p1) / 2))
    return g


def bandas(ax, lo, hi):
    g = VGroup()
    for k, t in enumerate(TT):
        p0, p1 = ax.c2p(t - 0.9, max(lo[k], 0)), ax.c2p(t + 0.9, min(hi[k], ax.y_range[1]))
        h = max(p1[1] - p0[1], 0.03)
        g.add(Rectangle(width=p1[0] - p0[0], height=h, stroke_width=0, fill_color=COL_MUE, fill_opacity=0.25)
              .move_to([(p0[0] + p1[0]) / 2, p0[1] + h / 2, 0]))
    return g


def silueta(ax, p):
    pts = []
    for k, t in enumerate(TT):
        pts += [ax.c2p(t - 1, p[k]), ax.c2p(t + 1, p[k])]
    return DashedVMobject(VMobject(stroke_color=SUAVE, stroke_width=2.5).set_points_as_corners(pts), num_dashes=40)


def triangulo(ax, t, color, hueco=False, dy=0.5):
    tr = Triangle(stroke_color=color, stroke_width=3.5 if hueco else 0, fill_color=color,
                  fill_opacity=0 if hueco else 1).scale(0.13)
    return tr.move_to(ax.c2p(t, 0) + DOWN * dy)


def puntos(ax, ks, dy=0.85):
    g, vistos = VGroup(), {}
    for k in ks:
        n = ks.count(k); j = vistos.get(k, 0); vistos[k] = j + 1
        g.add(Dot(ax.c2p(TT[k], 0) + DOWN * dy + RIGHT * (j - (n - 1) / 2) * 0.17, radius=0.065, color=COL_MUE))
    return g


def leyenda(*items, pos=None):
    g = VGroup()
    for color, txt, tipo in items:
        if tipo == "tri":
            ic = Triangle(fill_color=color, fill_opacity=1, stroke_width=0).scale(0.09)
        elif tipo == "hueco":
            ic = Triangle(stroke_color=color, stroke_width=2.5, fill_opacity=0).scale(0.09)
        elif tipo == "linea":
            ic = DashedLine(LEFT * 0.15, RIGHT * 0.15, color=color, stroke_width=2.5)
        else:
            ic = Square(0.18, fill_color=color, fill_opacity=0.9 if tipo != "banda" else 0.3, stroke_width=0)
        g.add(VGroup(ic, Text(txt, font_size=15, color=SUAVE)).arrange(RIGHT, buff=0.1))
    g.arrange(RIGHT, buff=0.3)
    return g.move_to(pos) if pos is not None else g


def ramp(t, a=TIERRA, b=VIRIDIS[5]):
    return interpolate_color(ManimColor(a), ManimColor(b), float(np.clip(t, 0, 1)))


def mapa(valores, color_de, alto=3.3):
    arr = np.zeros((G, G, 3), dtype=np.uint8)
    for k, val in enumerate(valores):
        arr[k // G, k % G] = (np.array(color_de(val).to_rgb()) * 255).astype(np.uint8)
    im = ImageMobject(arr)
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    return im.set_height(alto)


def presencias_en(im, ks=pres, r=0.05):
    w, h = im.width, im.height
    x0, y0 = im.get_left()[0], im.get_top()[1]
    return VGroup(*[Dot([x0 + (k % G + 0.5) / G * w, y0 - (k // G + 0.5) / G * h, 0], radius=r,
                        color=COL_MUE, stroke_color=FONDO, stroke_width=1) for k in ks])


HB0, HNB = int(np.floor(tl)), int(np.ceil(th) - np.floor(tl))
hbin = lambda x: np.clip(np.floor(x - HB0).astype(int), 0, HNB - 1)
HBG = np.bincount(hbin(T), minlength=HNB) / N
HPR = np.bincount(hbin(T[pres]), minlength=HNB) / NP


def hist_real(centro=LEFT * 3.2 + DOWN * 0.6, xl=6.2, yl=3.0):
    ax = Axes(x_range=[HB0, HB0 + HNB, 2], y_range=[0, 0.32, 0.1], x_length=xl, y_length=yl, tips=False,
              axis_config={"color": SUAVE, "stroke_width": 1.5, "include_ticks": False}).move_to(centro)
    g = VGroup(ax)
    for b in range(HNB):
        for val, col, off in [(HBG[b], SUAVE, 0), (HPR[b], COL_MUE, 0.5)]:
            p0, p1 = ax.c2p(HB0 + b + off + 0.04, 0), ax.c2p(HB0 + b + off + 0.46, max(min(val, 0.32), 1e-4))
            g.add(Rectangle(width=p1[0] - p0[0], height=p1[1] - p0[1], stroke_width=0, fill_color=col,
                            fill_opacity=0.8).move_to((p0 + p1) / 2))
    g.add(*[Text(f"{t}°", font_size=15, color=SUAVE).next_to(ax.c2p(t, 0), DOWN, buff=0.1)
            for t in range(HB0, HB0 + HNB + 1, 2)])
    g.add(*[Text(f"{int(y * 100)}%", font_size=15, color=SUAVE).next_to(ax.c2p(HB0, y), LEFT, buff=0.1)
            for y in (0, 0.1, 0.2, 0.3)])
    return ax, g


def linea_modelo(ax, p):
    mb = np.bincount(hbin(T), weights=p, minlength=HNB)
    pts = []
    for b in range(HNB):
        pts += [ax.c2p(HB0 + b, mb[b]), ax.c2p(HB0 + b + 1, mb[b])]
    return VMobject(stroke_color=COL_MOD, stroke_width=4).set_points_as_corners(pts)


def tri_real(ax, t, color, hueco=False):
    tr = Triangle(stroke_color=color, stroke_width=3.5 if hueco else 0, fill_color=color,
                  fill_opacity=0 if hueco else 1).scale(0.13)
    return tr.move_to(ax.c2p(t, 0) + DOWN * 0.5)


class PasoBase(Scene):
    n, titulo, eq, cita = 0, "", "", ""

    def encabezado(self):
        tt = Text(f"Paso {self.n} · {self.titulo}", font_size=30, color=TEXTO).to_corner(UL, buff=0.35)
        sub = Text(self.cita, font_size=15, color=SUAVE).next_to(tt, DOWN, aligned_edge=LEFT, buff=0.08)
        eq = VGroup(*[MathTex(re.sub(r"^\s*(\\qquad|\\quad)\s*", "", e), color=TEXTO).scale(0.8) for e in self.eq]).arrange(DOWN, aligned_edge=LEFT, buff=0.12).next_to(sub, DOWN, aligned_edge=LEFT, buff=0.2)
        self.play(Write(tt), FadeIn(sub))
        self.play(Write(eq))
        self.cab = VGroup(tt, sub, eq)
        return eq

    def fase(self, txt):
        f = Text(txt, font_size=17, color=COL_RES).to_corner(UR, buff=0.4)
        if hasattr(self, "_fase"):
            self.play(Transform(self._fase, f))
        else:
            self._fase = f
            self.play(FadeIn(f))

    def limpiar(self, *keep):
        quitar = [m for m in self.mobjects if m not in (self.cab, self._fase, *keep)]
        self.play(*[FadeOut(m) for m in quitar])


def H(texto, fs=22, col=TEXTO):
    return (texto, fs, col)


CITA = "Phillips, Anderson y Schapire (2006), §2.1"


# ======================================================================
# 3. Escenas
# ======================================================================
class Paso1(PasoBase):
    n, titulo, cita = 1, "El problema: una distribución que no vemos", CITA + ".1"
    eq = [r"\pi(x) \ge 0", r"\qquad \sum_{x \in X} \pi(x) = 1"]

    def construct(self):
        self.encabezado(); self.fase("① La idea")
        ax, base = ejes8()
        q = VGroup(*[Text("?", font_size=34, color=SUAVE).move_to(ax.c2p(t, 0.12)) for t in TT])
        self.play(Create(base), FadeIn(q))
        txt = bloque(H("X: 8 clases de temperatura (10–24 °C)."),
                     H("π reparte una unidad de probabilidad"), H("entre ellas: barras que suman 1."),
                     H("Pero π no se ve.", 24, COL_MUE), y=1.0)
        self.play(FadeIn(txt))
        pts = puntos(ax, TS0)
        txt2 = bloque(H("Solo tenemos una muestra:"), H(f"m = {len(TS0)} puntos que cayeron según π."), y=-0.9)
        self.play(LaggedStart(*[GrowFromCenter(d) for d in pts], lag_ratio=0.2), FadeIn(txt2))
        sil = silueta(ax, piT)
        nota = Text("π verdadera (en la vida real, oculta)", font_size=16, color=SUAVE).next_to(ax, UP, buff=0.1)
        self.play(FadeOut(q), Create(sil), FadeIn(nota))
        self.wait(1.5)

        self.limpiar(); self.fase("② En el ejemplo")
        im = mapa(T, lambda t: ramp((t - tl) / (th - tl))).move_to(LEFT * 3.3 + DOWN * 0.7)
        dots = presencias_en(im)
        cap = Text("temperatura y presencias", font_size=16, color=SUAVE).next_to(im, UP, buff=0.1)
        self.play(FadeIn(im), FadeIn(cap))
        self.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.08))
        txt = bloque(H(f"X = {N} píxeles (40 × 40)."), H(f"m = {NP} presencias."),
                     H("π sería la probabilidad de"), H("encontrar la especie en cada píxel."),
                     H("Igual que antes: no la vemos.", 24, COL_MUE), y=0.2)
        self.play(FadeIn(txt)); self.wait(2.5)


class Paso2(PasoBase):
    n, titulo, cita = 2, "La entropía: qué tan uniforme es la distribución", CITA + ".1"
    eq = [r"H(\hat\pi) = -\sum_{x \in X} \hat\pi(x)\,\ln \hat\pi(x)"]

    def construct(self):
        self.encabezado(); self.fase("① La idea")
        ax, base = ejes8(ymax=1.0)
        c = ValueTracker(0.0)
        dist_c = lambda: gibbs(-c.get_value())[0]
        estado = {"p": None}
        pfun = lambda: estado["p"] if estado["p"] is not None else dist_c()
        bars = always_redraw(lambda: barras(ax, pfun()))

        def stats():
            p = pfun(); h = H_of(p); mu = mT(p); va = float(np.dot(p, (TT - mu) ** 2))
            return bloque(H(f"H = {h:.2f}   (máx ln 8 = 2.08)", 22, COL_MOD),
                          H(f"elecciones efectivas eᴴ = {np.exp(h):.1f} de 8"),
                          H(f"varianza = {va:.0f} °C²", 22, SUAVE), y=-1.5)
        st = always_redraw(stats)
        txt = bloque(H("La entropía mide qué tan repartida"), H("está la probabilidad."),
                     H("Shannon: «cuánta elección hay»."), H("Más entropía = menos restringida.", 22, COL_RES), y=1.2)
        self.play(Create(base), FadeIn(bars), FadeIn(txt), FadeIn(st))
        self.play(c.animate.set_value(12), run_time=3)
        for nombre, p in [("todo en una clase", np.eye(TK)[0]),
                          ("extremos", np.array([.5, 0, 0, 0, 0, 0, 0, .5]))]:
            et = Text(nombre, font_size=20, color=COL_MUE).next_to(ax, UP, buff=0.1)
            estado["p"] = p
            self.play(FadeIn(et)); self.wait(1.5); self.play(FadeOut(et))
        aviso = bloque(H("«Extremos» tiene la mayor varianza"), H("y solo 2 elecciones:"),
                       H("entropía = equitatividad, no dispersión.", 22, COL_MUE), y=1.2)
        self.play(Transform(txt, aviso)); self.wait(2)
        estado["p"] = None; c.set_value(0)
        hill = bloque(H("Si las clases fueran especies:"), H("es el índice de Shannon H′,"),
                      H("y eᴴ es el número de Hill ¹D.", 22, COL_RES), y=1.2)
        self.play(Transform(txt, hill)); self.wait(2.5)

        self.limpiar(); self.fase("② En el ejemplo")
        unif = mapa(np.full(N, 0.5), viridis, alto=2.8).move_to(LEFT * 4.6 + DOWN * 0.6)
        solo = mapa(np.isin(np.arange(N), pres).astype(float), viridis, alto=2.8).move_to(LEFT * 1.4 + DOWN * 0.6)
        c1 = Text(f"uniforme · H = {HMAX:.2f}", font_size=17, color=TEXTO).next_to(unif, UP, buff=0.1)
        c2 = Text(f"solo presencias · H = {np.log(NP):.2f}", font_size=17, color=TEXTO).next_to(solo, UP, buff=0.1)
        self.play(FadeIn(unif), FadeIn(c1)); self.play(FadeIn(solo), FadeIn(c2))
        txt = bloque(H(f"Uniforme: ln {N} = {HMAX:.2f}"), H(f"→ {N} elecciones igual de probables."),
                     H(f"Solo en las presencias: ln {NP} = {np.log(NP):.2f}."),
                     H("MaxEnt buscará algo entre los dos.", 22, COL_RES), x=1.9, y=-0.4, ancho_max=4.9)
        self.play(FadeIn(txt)); self.wait(3)


class Paso3(PasoBase):
    n, titulo, cita = 3, "Lo que sí sabemos: la esperanza de un rasgo", CITA + ".2"
    eq = [r"\pi[f] = \sum_{x \in X} \pi(x)\, f(x)", r"\qquad \tilde\pi[f] = \frac{1}{m}\sum_{i=1}^{m} f(x_i)"]

    def construct(self):
        self.encabezado(); self.fase("① La idea")
        ax, base = ejes8()
        c = ValueTracker(0.0)
        p = lambda: gibbs(c.get_value())[0]
        bars = always_redraw(lambda: barras(ax, p()))
        tri_m = always_redraw(lambda: triangulo(ax, mT(p()), COL_MOD, hueco=True))
        tri_s = triangulo(ax, MU_S, COL_MUE)
        pts = puntos(ax, TS0)
        txt = bloque(H("Un rasgo f le da un número a cada clase:"), H("aquí, su temperatura."),
                     H("π[f] es la media de f bajo π:"), H("el centro de masa de las barras.", 22, COL_RES), y=1.3)
        st = always_redraw(lambda: bloque(H(f"media del modelo π̂[f] = {mT(p()):.1f} °C", 22, COL_MOD),
                                          H(f"media de la muestra π̃[f] = {MU_S:.1f} °C", 22, COL_MUE), y=-1.3))
        self.play(Create(base), FadeIn(bars), FadeIn(txt), FadeIn(pts), FadeIn(tri_s), FadeIn(tri_m), FadeIn(st))
        self.play(c.animate.set_value(5), run_time=2.5)
        self.play(c.animate.set_value(-5), run_time=3)
        self.play(c.animate.set_value(0), run_time=1.5)
        self.wait(1)

        self.limpiar(); self.fase("② En el ejemplo")
        hx, hg = hist_real()
        t_bg, t_pr = tri_real(hx, bgMeanT, SUAVE), tri_real(hx, presMeanT, COL_MUE)
        ley = leyenda((SUAVE, "todos los píxeles", "sq"), (COL_MUE, "presencias", "sq"),
                      pos=hx.get_bottom() + DOWN * 0.95)
        self.play(FadeIn(hg), FadeIn(ley)); self.play(FadeIn(t_bg), FadeIn(t_pr))
        txt = bloque(H("f = temperatura del píxel."), H(f"Media del fondo: {bgMeanT:.1f} °C", 22, SUAVE),
                     H(f"Media de las presencias: {presMeanT:.1f} °C", 22, COL_MUE),
                     H("Esa diferencia es la información", 22, COL_RES), H("que MaxEnt va a usar.", 22, COL_RES), x=0.9, y=0.0)
        self.play(FadeIn(txt)); self.wait(3)


class Paso4(PasoBase):
    n, titulo, cita = 4, "El principio de máxima entropía", CITA + ".2"
    eq = [r"\hat\pi[f_j] = \tilde\pi[f_j]", r"\quad \text{para cada rasgo } f_j \qquad (1)"]

    def construct(self):
        self.encabezado(); self.fase("① La idea")
        ax, base = ejes8(ymax=1.0)
        lo = int(np.searchsorted(TT, MU_S, side="right") - 1)
        half = two_point(0, TK - 1, 2 * MU_S - 17)
        cands = [("una sola clase" if MU_S in TT else "dos clases vecinas", two_point(lo, min(lo + 1, TK - 1), MU_S)),
                 ("dos extremos", two_point(0, TK - 1, MU_S)),
                 ("una mezcla cualquiera", 0.5 / TK + 0.5 * half),
                 ("máxima entropía", gibbs(LAM4)[0])]
        txt = bloque(H("Exigimos la misma media que la muestra (1)."), H("Hay infinitas distribuciones que lo cumplen."),
                     H("Se elige la de mayor entropía:", 22, COL_RES), H("la que solo se inclina lo necesario.", 22, COL_RES), y=1.3)
        self.play(Create(base), FadeIn(txt), FadeIn(puntos(ax, TS0)), FadeIn(triangulo(ax, MU_S, COL_MUE)))
        bars = barras(ax, cands[0][1]); trm = triangulo(ax, mT(cands[0][1]), COL_MOD, hueco=True)
        tabla = VGroup()
        for i, (nom, p) in enumerate(cands):
            fila = Text(f"{nom}: H = {H_of(p):.2f}", font_size=21, color=COL_RES if i == 3 else TEXTO)
            tabla.add(fila)
        tabla.arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([0, -1.5, 0]); tabla.shift(RIGHT * (0.7 - tabla.get_left()[0]))
        self.play(FadeIn(bars), FadeIn(trm), FadeIn(tabla[0]))
        for i in range(1, 4):
            self.wait(0.8)
            self.play(Transform(bars, barras(ax, cands[i][1])), FadeIn(tabla[i]), run_time=1.2)
        marco = SurroundingRectangle(tabla[3], color=COL_RES, buff=0.06)
        jaynes = Text("Jaynes: «concuerda con todo lo que se sabe, pero evita asumir lo que no se sabe»",
                      font_size=17, color=SUAVE).to_edge(DOWN, buff=0.3)
        self.play(Create(marco), FadeIn(jaynes)); self.wait(2.5)

        self.limpiar(); self.fase("② En el ejemplo")
        hx, hg = hist_real()
        self.play(FadeIn(hg), FadeIn(tri_real(hx, presMeanT, COL_MUE)))
        lm = linea_modelo(hx, P1); tm = tri_real(hx, meanT(P1), COL_MOD, hueco=True)
        txt = bloque(H("Con f = T solo fijamos la media:"), H("el fondo × una rampa exponencial en T"), H(f"H = {H1:.2f}", 22, COL_MOD), x=0.9, y=0.9)
        self.play(Create(lm), FadeIn(tm), FadeIn(txt)); self.wait(2)
        txt2 = bloque(H("Con T y T² también la dispersión:"), H("el fondo × una campana"),
                      H(f"H = {H2:.2f}", 22, COL_MOD), H("Cada rasgo es una restricción más;", 20, COL_RES),
                      H("la entropía baja.", 20, COL_RES), x=0.9, y=0.6)
        self.play(Transform(lm, linea_modelo(hx, P2)), Transform(tm, tri_real(hx, meanT(P2), COL_MOD, hueco=True)),
                  Transform(txt, txt2), run_time=2)
        self.wait(3)


class Paso5(PasoBase):
    n, titulo, cita = 5, "Dualidad convexa: forma de Gibbs y verosimilitud", CITA + ".2"
    eq = [r"q_\lambda(x) = \frac{e^{\lambda \cdot f(x)}}{Z_\lambda}\ \ (2)",
          r"\qquad \tilde\pi[-\ln q_\lambda] = \ln Z_\lambda - \frac{1}{m}\sum_{i=1}^{m}\lambda\cdot f(x_i)\ \ (3)"]

    def construct(self):
        self.encabezado(); self.fase("① La idea")
        ax, base = ejes8(ymax=1.0, centro=LEFT * 3.4 + DOWN * 0.5, yl=2.0)
        lt = ValueTracker(0.0)
        p = lambda: gibbs(lt.get_value())[0]
        bars = always_redraw(lambda: barras(ax, p()))
        trm = always_redraw(lambda: triangulo(ax, mT(p()), COL_MOD, hueco=True, dy=0.45))
        trs = triangulo(ax, MU_S, COL_MUE, dy=0.45)
        xs = np.linspace(-5, 5, 101); ys = np.array([loss8(x) for x in xs])
        cx = Axes(x_range=[-5, 5, 5], y_range=[np.floor(ys.min()), np.ceil(ys.max()), 1], x_length=5.4, y_length=1.2, tips=False,
                  axis_config={"color": SUAVE, "stroke_width": 1.2, "include_ticks": False}).move_to(LEFT * 3.4 + DOWN * 3.0)
        curva = cx.plot_line_graph(xs, ys, line_color=COL_RES, add_vertex_dots=False, stroke_width=3)
        clab = VGroup(Text("log loss", font_size=15, color=SUAVE).next_to(cx, UP, buff=0.05).align_to(cx, LEFT),
                      Text("λ", font_size=17, color=SUAVE).next_to(cx, RIGHT, buff=0.1))
        punto = always_redraw(lambda: Dot(cx.c2p(lt.get_value(), loss8(lt.get_value())), radius=0.08, color=COL_MOD))
        trm.clear_updaters(); trm = always_redraw(lambda: triangulo(ax, mT(p()), COL_MOD, hueco=True, dy=0.42)); trs = triangulo(ax, MU_S, COL_MUE, dy=0.42)
        txt = bloque(H("La ganadora del paso 4 siempre es"), H("una distribución de Gibbs (2):"),
                     H("exponencial del rasgo × un peso λ."), H("Además maximiza la verosimilitud:", 22, COL_RES),
                     H("minimiza la log loss (3).", 22, COL_RES), y=1.2)
        st = always_redraw(lambda: bloque(H(f"λ = {lt.get_value():+.2f}   log loss = {loss8(lt.get_value()):.3f}", 21, COL_MOD),
                                          H(f"media modelo {mT(p()):.1f} °C · muestra {MU_S:.1f} °C", 21), y=-1.6))
        self.play(Create(base), FadeIn(bars), FadeIn(trm), FadeIn(trs), FadeIn(txt), Create(cx), Create(curva), FadeIn(clab), FadeIn(punto), FadeIn(st))
        self.play(lt.animate.set_value(-4.5), run_time=2.5)
        self.play(lt.animate.set_value(3.0), run_time=3)
        self.play(lt.animate.set_value(LAM4), run_time=2)
        fin = Text("En el mínimo, las dos medias coinciden.", font_size=21, color=COL_RES).move_to([3.7, -2.6, 0])
        self.play(FadeIn(fin)); self.wait(2)

        self.limpiar(); self.fase("② En el ejemplo")
        lam_s = float(L1[0]); lo, hi = min(0, lam_s) - 3, max(0, lam_s) + 3
        xs = np.linspace(lo, hi, 101); ys = np.array([loss_T(x) for x in xs])
        cx = Axes(x_range=[lo, hi, (hi - lo) / 2], y_range=[ys.min() - 0.02, ys.max() + 0.02, (ys.max() - ys.min()) / 2],
                  x_length=6, y_length=3.2, tips=False, axis_config={"color": SUAVE, "include_ticks": False}).move_to(LEFT * 3.2 + DOWN * 0.7)
        curva = cx.plot_line_graph(xs, ys, line_color=COL_RES, add_vertex_dots=False, stroke_width=3)
        lt2 = ValueTracker(0.0)
        punto = always_redraw(lambda: Dot(cx.c2p(lt2.get_value(), loss_T(lt2.get_value())), radius=0.09, color=COL_MOD))
        etq = VGroup(Text("λ del rasgo T", font_size=16, color=SUAVE).next_to(cx, DOWN, buff=0.15),
                     Text("log loss de las 15 presencias", font_size=16, color=SUAVE).next_to(cx, UP, buff=0.1))
        txt = bloque(H("T reescalada de 0 (frío) a 1 (cálido):"), H("el píxel más cálido pesa exp(λ) veces"),
                     H("lo que el más frío."), H(f"Mínimo: λ = {lam_s:+.2f}", 22, COL_MOD),
                     H(f"log loss = {LL1:.2f} = H del modelo = {H1:.2f}", 22, COL_RES), x=0.9, y=0.2)
        self.play(Create(cx), Create(curva), FadeIn(etq), FadeIn(punto))
        self.play(lt2.animate.set_value(lo), run_time=1.5); self.play(lt2.animate.set_value(hi), run_time=2)
        self.play(lt2.animate.set_value(lam_s), run_time=1.5); self.play(FadeIn(txt)); self.wait(3)


class Paso6(PasoBase):
    n, titulo, cita = 6, "El problema: copiar la muestra (sobreajuste)", CITA + ".2"
    eq = [r"\tilde\pi[f_j] \approx \pi[f_j]", r"\quad \text{(se parecen, no son iguales)}"]

    def construct(self):
        self.encabezado(); self.fase("① La idea")
        ax, base = ejes8()
        txt = bloque(H("Caso extremo: un rasgo por clase"), H("(«¿cayó el punto en la clase k?»)."),
                     H("Su media es la fracción de la muestra"), H("en esa clase, así que (1) obliga"),
                     H("al modelo a copiar la muestra.", 22, COL_MUE), y=1.2)
        self.play(Create(base), FadeIn(txt), FadeIn(puntos(ax, TS0)), Create(silueta(ax, piT)))
        self.play(FadeIn(barras(ax, EMP8, COL_MUE, "izq")), FadeIn(barras(ax, EMP8, COL_MOD, "der")))
        st = bloque(H("Clases sin puntos → probabilidad 0."),
                    H(f"log loss con la muestra: {H_of(EMP8):.2f}", 22, COL_MUE),
                    H("log loss con datos nuevos: ∞", 22, COL_MOD),
                    H(f"(uniforme con datos nuevos: {CE(np.full(TK, 1 / TK)):.2f})", 20, SUAVE), y=-1.5)
        ley = leyenda((COL_MUE, "muestra", "sq"), (COL_MOD, "modelo", "sq"), (SUAVE, "π verdadera", "linea"), pos=ax.get_bottom() + DOWN * 1.35)
        self.play(FadeIn(st), FadeIn(ley)); self.wait(3)

        self.limpiar(); self.fase("② En el ejemplo")
        p0 = E0["p"]
        im = mapa(p0 / p0.max(), viridis).move_to(LEFT * 3.3 + DOWN * 0.7)
        cap = Text("probabilidad relativa con β = 0", font_size=16, color=SUAVE).next_to(im, UP, buff=0.1)
        self.play(FadeIn(im), FadeIn(cap), FadeIn(presencias_en(im)))
        txt = bloque(H("20 rasgos y solo 15 presencias, sin relajar (1):"),
                     H(f"usa {E0['act']} rasgos, {E0['actP']} de precipitación,"), H("aunque la lluvia no le importa."),
                     H(f"Ganancia con las presencias: {E0['tr']:.2f}", 22, COL_MUE),
                     H(f"Ganancia con 200 nuevas: {E0['te']:.2f}", 22, COL_MOD),
                     H("Peor que un mapa uniforme (0).", 22, COL_RES), x=0.9, y=0.0)
        self.play(FadeIn(txt)); self.wait(3.5)


class Paso7(PasoBase):
    n, titulo, cita = 7, "Relajar la restricción: regularización ℓ₁", CITA + ".2"
    eq = [r"|\hat\pi[f_j]-\tilde\pi[f_j]| \le \beta_j\ \ (4)",
          r"\qquad \tilde\pi[-\ln q_\lambda] + \sum_j \beta_j|\lambda_j|\ \ (5)"]

    def construct(self):
        self.encabezado(); self.fase("① La idea")
        ax, base = ejes8(centro=LEFT * 3.4 + DOWN * 0.5, yl=2.0)
        bi = ValueTracker(0)
        idx = lambda: int(round(bi.get_value()))
        bnd = always_redraw(lambda: bandas(ax, EMP8 - B7[idx()], EMP8 + B7[idx()]))
        bars = always_redraw(lambda: barras(ax, Q7[idx()], opac=0.85))
        cx = Axes(x_range=[0, 0.4, 0.2], y_range=[1, 4, 1.5], x_length=5.4, y_length=1.2, tips=False,
                  axis_config={"color": SUAVE, "stroke_width": 1.2, "include_ticks": False}).move_to(LEFT * 3.4 + DOWN * 3.0)
        curva = cx.plot_line_graph(B7, np.minimum(CE7, 4), line_color=COL_RES, add_vertex_dots=False, stroke_width=3)
        clab = VGroup(Text("log loss con datos nuevos", font_size=15, color=SUAVE).next_to(cx, UP, buff=0.05).align_to(cx, LEFT),
                      Text("β", font_size=17, color=SUAVE).next_to(cx, RIGHT, buff=0.1))
        punto = always_redraw(lambda: Dot(cx.c2p(B7[idx()], min(CE7[idx()], 4)), radius=0.08, color=COL_MOD))
        txt = bloque(H("Relajar (1): el modelo solo tiene que"), H("caer dentro de una banda ±β (4)."),
                     H("Del otro lado de la dualidad:"), H("log loss + penalización por |λ| (5).", 22, COL_RES),
                     H("ℓ₁ deja pesos en cero: el lasso.", 22, COL_RES), y=1.2)
        st = always_redraw(lambda: bloque(H(f"β = {B7[idx()]:.2f}", 22, COL_MOD),
                                          H("log loss con datos nuevos: " + ("∞" if np.isinf(CE7[idx()]) else f"{CE7[idx()]:.2f}"), 21),
                                          H(f"H = {H_of(Q7[idx()]):.2f} (máx 2.08)", 21, SUAVE), y=-1.7))
        self.play(Create(base), FadeIn(puntos(ax, TS0, dy=0.45)), Create(silueta(ax, piT)), FadeIn(bnd), FadeIn(bars),
                  FadeIn(txt), Create(cx), Create(curva), FadeIn(clab), FadeIn(punto), FadeIn(st))
        self.play(bi.animate.set_value(40), run_time=4, rate_func=linear)
        self.play(bi.animate.set_value(BEST7), run_time=2)
        fin = Text("β = 0: copia (paso 6). β grande: uniforme (paso 2).", font_size=19, color=COL_RES).to_edge(DOWN, buff=0.15).shift(RIGHT * 3.4)
        self.play(FadeIn(fin)); self.wait(2)

        self.limpiar(); self.fase("② En el ejemplo")
        filas = [0, 5, 10, 15]
        x0, x1 = -4.9, -1.6
        vx = lambda val: x0 + np.clip(val, 0, 1) * (x1 - x0)
        ys = [0.9 - 0.85 * r for r in range(4)]
        qi = ValueTracker(0)
        e = lambda: PATH[int(round(qi.get_value()))]
        fijo = VGroup(Text("media del rasgo (0–1)", font_size=16, color=SUAVE).move_to([(x0 + x1) / 2, 1.55, 0]))
        for r, j in enumerate(filas):
            fijo.add(Text(FEAT[j], font_size=18, color=TEXTO).move_to([-6.5, ys[r], 0], aligned_edge=LEFT))
            fijo.add(Line([x0, ys[r], 0], [x1, ys[r], 0], color=SUAVE, stroke_width=1))
            fijo.add(Dot([vx(emp[j]), ys[r], 0], radius=0.09, color=COL_MUE))

        def moviles():
            g = VGroup(); ee = e()
            for r, j in enumerate(filas):
                a, b = vx(emp[j] - ee["beta"][j]), vx(emp[j] + ee["beta"][j])
                g.add(Rectangle(width=max(b - a, 0.01), height=0.32, stroke_width=0, fill_color=COL_MUE, fill_opacity=0.25).move_to([(a + b) / 2, ys[r], 0]))
                g.add(Dot([vx(ee["m"][j]), ys[r], 0], radius=0.08, color=COL_MOD))
                on = ee["lam"][j] != 0
                g.add(Text("activo" if on else "λ = 0", font_size=16, color=COL_RES if on else SUAVE).move_to([-0.9, ys[r], 0]))
            return g
        mov = always_redraw(moviles)
        st = always_redraw(lambda: bloque(H(f"β = {e()['b']:.2f}", 22, COL_MOD), H(f"rasgos activos: {e()['act']} de 20 ({e()['actP']} de P)"),
                                          H(f"ganancia con datos nuevos: {f2(e()['te'])}", 22, COL_RES), x=0.7, y=0.4))
        self.play(FadeIn(fijo), FadeIn(mov), FadeIn(st))
        self.play(qi.animate.set_value(len(PATH) - 1), run_time=5, rate_func=linear)
        self.play(qi.animate.set_value(PEAK), run_time=2.5)
        self.wait(1.5)

        self.play(*[FadeOut(m) for m in self.mobjects if m not in (self.cab, self._fase)])
        mapas = Group()
        for e2, nom in [(E0, "β = 0"), (EP, f"β = {EP['b']:.1f}"), (PATH[-1], f"β = {PATH[-1]['b']:.0f} (uniforme)")]:
            pp = e2["p"]
            im = mapa(pp / pp.max(), viridis, alto=2.6)
            cap = Text(f"{nom} · prueba {f2(e2['te'])}", font_size=17, color=TEXTO).next_to(im, UP, buff=0.1)
            mapas.add(Group(im, cap))
        mapas.arrange(RIGHT, buff=0.5).move_to(DOWN * 0.4)
        self.play(LaggedStart(*[FadeIn(m) for m in mapas], lag_ratio=0.4))
        cierre = Text("La regularización decide cuánto creerle a la muestra.", font_size=28, color=COL_RES).to_edge(DOWN, buff=0.4)
        self.play(Write(cierre)); self.wait(3)
