"""Independent numerical checks of the formulas used by build4.py / verify4.py (review; AI Assistant)."""
import sys, math, numpy as np
from fractions import Fraction as Fr
from scipy.special import jv, comb as scomb
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..')); import build4 as BE
BE.DIM = 4
ok = True
def rep(name, err, tol):
    global ok
    flag = err <= tol; ok &= flag
    print("%-62s max err %.2e  %s" % (name, err, "ok" if flag else "FAIL"))

def U(l, c):
    th = np.arccos(np.clip(c, -1, 1)); s = np.sin(th)
    return np.where(s > 1e-12, np.sin((l + 1) * th) / np.where(s > 1e-12, s, 1), (l + 1) * np.sign(c) ** l)
# Gauss-Chebyshev (2nd kind) for the normalised weight (2/pi) sqrt(1-c^2) dc
N = 400; kk = np.arange(1, N + 1); cn = np.cos(kk * np.pi / (N + 1)); wn = 2 / (N + 1) * np.sin(kk * np.pi / (N + 1)) ** 2
rep("weight normalised (sum w = 1)", abs(wn.sum() - 1), 1e-14)
# ipow
e = max(abs(float(BE.ipow(p)) - np.sum(wn * ((1 + cn) / 2) ** p)) for p in range(30)); rep("ipow(p) = (2/pi) int x^p sqrt(1-c^2)", e, 1e-13)
# orthonormality of U_l under w, P_l = U_l/(l+1), int P_l^2 dw = 1/h_l
G = np.array([[np.sum(wn * U(a, cn) * U(b, cn)) for b in range(20)] for a in range(20)]); rep("int U_a U_b dw = delta_ab", np.abs(G - np.eye(20)).max(), 1e-12)
# bern4
for K in (6, 12):
    beta = BE.bern4(K); x = (1 + cn) / 2; err = 0
    for a in range(K + 1):
        Ba = scomb(K, a) * x ** a * (1 - x) ** (K - a)
        for l in range(K + 3):
            num = np.sum(wn * U(l, cn) * Ba); ref = float(beta[a][l]) if l <= K else 0.0
            err = max(err, abs(num - ref))
    rep("bern4(%d): beta[a][l] = int U_l B_a dw (l<=K+2)" % K, err, 1e-12)
# row identity: sum_l beta[a][l] (l+1) G_l = E_w[g B_a] for g = sum h_l G_l P_l
K = 12; beta = BE.bern4(K); rng = np.random.default_rng(1); Gl = rng.normal(size=K + 6)
g = sum((l + 1) ** 2 * Gl[l] * U(l, cn) / (l + 1) for l in range(K + 6)); x = (1 + cn) / 2
err = max(abs(sum(float(beta[a][l]) * (l + 1) * Gl[l] for l in range(K + 1)) - np.sum(wn * g * scomb(K, a) * x ** a * (1 - x) ** (K - a))) for a in range(K + 1))
rep("Bernstein row = E_w[g B_a] (g with degree > K terms)", err, 1e-11)
# hP and cheb_u
c = Fr(3, 7); H = BE.hP(10, c); rep("hP(l,c) = (l+1) U_l(c)", max(abs(float(H[l]) - (l + 1) * U(l, 3 / 7)) for l in range(11)), 1e-12)
# addition theorem  Om(t|a u - b v|) = sum h_l w_l(at) w_l(bt) P_l(c)
w = lambda l, x: 2 * jv(l + 1, x) / x
err = 0
for (a, b, t, cc) in [(0.2, 0.8, 3.7, 0.3), (1.0, 0.6, 11.0, -0.7), (0.4, 0.4, 25.0, 0.95), (1.0, 1.0, 40.0, -0.2)]:
    d = math.sqrt(a * a + b * b - 2 * a * b * cc)
    s = sum((l + 1) ** 2 * w(l, a * t) * w(l, b * t) * U(l, cc) / (l + 1) for l in range(150))
    err = max(err, abs(2 * jv(1, t * d) / (t * d) - s))
rep("addition theorem (S^3, Gegenbauer lambda=1)", err, 1e-12)
# Funk-Hecke / Fourier: int e^{ixc} P_l(c) dw(c) = i^l w_l(x)
err = 0
for x in (0.3, 2.0, 9.5):
    for l in range(8):
        v = np.sum(wn * np.exp(1j * x * cn) * U(l, cn) / (l + 1)); err = max(err, abs(v - 1j ** l * w(l, x)))
rep("int e^{ixc} P_l dw = i^l w_l(x)  (=> |w_l^(m)| <= 1)", err, 1e-12)
# Om' = -2 J_2/x  (dF1),  d/dd Om(t d) at d=1 = -2 J_2(t)
h = 1e-6; err = max(abs((2 * jv(1, t * (1 + h)) / (t * (1 + h)) - 2 * jv(1, t * (1 - h)) / (t * (1 - h))) / (2 * h) + 2 * jv(2, t)) for t in (0.5, 3.0, 17.0))
rep("d/dd Om(td)|_{d=1} = -2 J_2(t)", err, 1e-7)
# band bound |P_l(cos th)| <= 1/((lo+1) sin th) for l >= lo
err = 0
for c in np.linspace(-0.999, 0.999, 401):
    for lo in (17, 33, 65):
        ls = np.arange(lo, lo + 400); v = np.abs(U(ls, c)) / (ls + 1)
        err = max(err, (v - 1 / ((lo + 1) * math.sqrt(1 - c * c))).max())
rep("|P_l| <= 1/((lo+1) sin th) (excess, should be <= 0)", max(err, 0), 0)
# Landau: sup_x x^(1/3) |J_nu(x)| <= 0.786, nu = 0..80
xs = np.concatenate([np.linspace(1e-3, 50, 200001), np.linspace(50, 2000, 200001)])
mx = max((xs ** (1 / 3) * np.abs(jv(nu, xs))).max() for nu in range(81))
print("sup x^(1/3)|J_nu(x)| over nu<=80, x<=2000: %.10f (Landau c = 0.7857468704)" % mx); ok &= mx < 0.786
# env bounds for w_l, w_l', w_l'' (compare with numerical values, nu = l+1 <= 30)
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..')); import verify4 as V
xs = np.linspace(0.05, 300, 30001); worst = 0
for l in range(0, 30):
    f = w(l, xs); hh = 1e-4
    f1 = (w(l, xs + hh) - w(l, xs - hh)) / (2 * hh); f2 = (w(l, xs + hh) - 2 * f + w(l, xs - hh)) / hh ** 2
    for m, fm in enumerate((f, f1, f2)):
        envv = np.array([V.env(m, x) for x in xs[::10]]); worst = max(worst, (np.abs(fm[::10]) / envv).max())
print("max |w_l^(m)(x)| / env(m, x), l<30, m<=2: %.4f (must be <= 1)" % worst); ok &= worst <= 1 + 1e-6
print("ALL OK" if ok else "SOME CHECK FAILED")
