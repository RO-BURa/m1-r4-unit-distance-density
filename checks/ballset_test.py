"""Concrete-set test of the coded constraints (review script, AI Assistant).

Set: one ball B of radius rho in a torus whose period p -> oo (so delta -> 0); for rho < 1/2 it avoids distance 1.
All quantities are computed independently of build4:
  phi(d)   = vol(B & (B+d))/vol(B)                     (lens, 1-D quadrature)
  m_ij(c)  = vol(B & (B-a) & (B-b))/vol(B), |a|=r_i, |b|=r_j, <a,b>=r_i r_j c   (2-D integral over the plane of 0,a,b)
  M_l[ij]  = int m_ij P_l dw  (Gauss-Chebyshev 2nd kind),   h_l = (l+1)^2
  mu(dt)   = 4 J_2(rho t)^2 / t dt  (Fourier transform of the ball; mass 1), used for int w_l w_l dmu, int J_2 dmu
Then every constraint of build4.System is evaluated and its sign checked, and the certificate's Lagrangian is evaluated.
"""
import sys, json, math, numpy as np
from fractions import Fraction as Fr
from scipy.special import jv
from scipy.integrate import quad
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..')); import build4 as BE
BE.DIM = 4
rho = float(sys.argv[1]); cert = sys.argv[2] if len(sys.argv) > 2 else None
avoid = 2 * rho < 1
doc = json.load(open(cert)); S = int(doc['scale'])
Sy = BE.System(doc['R'], L=doc['L'], K=doc['K'], SOS=doc['SOS'], SOSD=doc['D'], dgrid=Fr(doc['DGRID']), bridge0=doc['BR0'] == '1')
C = Sy.build(); R = [float(r) for r in Sy.R]; n = len(R); L = Sy.L
volB = math.pi ** 2 * rho ** 4 / 2
def lens(d):
    if d >= 2 * rho: return 0.0
    return 2 * quad(lambda x: 4 / 3 * math.pi * (rho * rho - x * x) ** 1.5, d / 2, rho, epsabs=1e-14, epsrel=1e-13)[0] / volB
def dlens(d):   # derivative
    if d >= 2 * rho: return 0.0
    return -4 / 3 * math.pi * (rho * rho - d * d / 4) ** 1.5 / volB
# ---------- M side
NC = 320; kk = np.arange(1, NC + 1); cn = np.cos(kk * np.pi / (NC + 1)); wn = 2 / (NC + 1) * np.sin(kk * np.pi / (NC + 1)) ** 2
h = rho / 320; g1 = np.arange(-rho + h / 2, rho, h); Y1, Y2 = np.meshgrid(g1, g1); msk = Y1 ** 2 + Y2 ** 2 < rho * rho
Y1 = Y1[msk]; Y2 = Y2[msk]; Q0 = Y1 ** 2 + Y2 ** 2
def mtrip(ri, rj, cs):
    cs = np.atleast_1d(cs); out = np.empty(len(cs)); Qa = (Y1 + ri) ** 2 + Y2 ** 2; base = np.maximum(Q0, Qa)
    for s in range(0, len(cs), 16):
        c = cs[s:s + 16, None]; bx = rj * c; by = rj * np.sqrt(np.maximum(0, 1 - c * c))
        Qb = (Y1 + bx) ** 2 + (Y2 + by) ** 2
        out[s:s + 16] = (np.pi * np.maximum(0, rho * rho - np.maximum(base, Qb))).sum(axis=1) * h * h / volB
    return out
def U(l, c):
    th = np.arccos(np.clip(c, -1, 1)); return np.sin((l + 1) * th) / np.sin(th)
LH = 128
Mfull = np.zeros((LH + 1, n, n)); mvals = {}
for i in range(n):
    for j in range(i, n):
        mv = mtrip(R[i], R[j], cn); mvals[(i, j)] = mv
        for l in range(LH + 1):
            Mfull[l, i, j] = Mfull[l, j, i] = np.sum(wn * mv * U(l, cn) / (l + 1))
phiR = np.array([lens(r) for r in R])
print("rho = %.3f (unit-avoiding: %s); phi(r_i) =" % (rho, avoid), np.round(phiR, 6))
print("diag normalisation: phi(r_i) - sum_{l<=%d} h_l M_l[ii] =" % LH, np.round(phiR - np.array([sum((l + 1) ** 2 * Mfull[l, i, i] for l in range(LH + 1)) for i in range(n)]), 6))
# ---------- mu side: int f dmu with mu = 4 J_2(rho t)^2/t dt  (+ cross-check against phi projection)
T = np.concatenate([np.linspace(1e-6, 200, 400001), np.linspace(200, 6000, 1200001)[1:]])
dT = np.diff(T); Tm = (T[:-1] + T[1:]) / 2; dens = 4 * jv(2, rho * Tm) ** 2 / Tm * dT
print("mu mass (should be 1): %.6f" % dens.sum())
wfun = lambda l, x: 2 * jv(l + 1, x) / x
cache = {}
def Imu(b):
    if b in cache: return cache[b]
    if b[0] == 'one': v = 1.0
    elif b[0] == 'J2': v = float(np.sum(dens * jv(2, Tm)))
    elif b[0] == 'om':
        v = lens(math.sqrt(float(b[1])))   # = int Om(t d) dmu, delta = 0 (checked below on a sample)
    else:
        l, a, bb = b[1], float(b[2]), float(b[3])
        v = float(np.sum(dens * wfun(l, a * Tm) * wfun(l, bb * Tm)))
    cache[b] = v; return v
# check phi(d) = int Om(td) dmu and int ww dmu = int phi(d(c)) P_l(c) dw(c)
e1 = max(abs(float(np.sum(dens * 2 * jv(1, d * Tm) / (d * Tm))) - lens(d)) for d in (0.1, 0.37, 0.8, 1.3))
NCb = 1500; kb = np.arange(1, NCb + 1); cb = np.cos(kb * np.pi / (NCb + 1)); wb = 2 / (NCb + 1) * np.sin(kb * np.pi / (NCb + 1)) ** 2
e2 = 0
for (l, a, bb) in [(0, R[0], R[2]), (1, R[1], R[1]), (3, R[0], R[4]), (7, R[2], R[3]), (12, R[1], R[3])]:
    dd = np.sqrt(a * a + bb * bb - 2 * a * bb * cb); proj = np.sum(wb * np.array([lens(x) for x in dd]) * U(l, cb) / (l + 1))
    e2 = max(e2, abs(proj - Imu(('ww', l, Fr(a).limit_denominator(1000), Fr(bb).limit_denominator(1000)))))
print("mu vs geometry: |phi(d) - int Om(td) dmu| <= %.1e ;  |int w_l w_l dmu - int phi(d(c)) P_l dw| <= %.1e" % (e1, e2))
print("int J_2 dmu = %.2e  (dF1; = -phi'(1)/2 = %.2e)" % (Imu(('J2',)), -dlens(1.0) / 2))
# ---------- variable values (delta -> 0)
bands = Sy.bands
def bandsum(i, j, c):   # tail l > L split by band, using l <= LH and putting the rest in band 3
    vals = np.zeros(len(bands)); P = lambda l: (np.sin((l + 1) * math.acos(c)) / math.sin(math.acos(c)) / (l + 1)) if abs(c) < 1 else 1.0
    for b, (lo, hi) in enumerate(bands):
        for l in range(lo, min(hi if hi else LH, LH) + 1): vals[b] += (l + 1) ** 2 * Mfull[l, i, j] * P(l)
    return vals
X = {('dl',): 0.0}
for i in range(n):
    X[('phiR', i)] = phiR[i]; sb = bandsum(i, i, 1.0); sb[3] += phiR[i] - sum((l + 1) ** 2 * Mfull[l, i, i] for l in range(LH + 1))
    for b in range(len(bands)): X[('s', b, i)] = sb[b]
for l in range(L + 1):
    for i in range(n):
        for j in range(i, n): X[('M', l, i, j)] = Mfull[l, i, j]
for k, (i, j, c) in enumerate(Sy.points):
    c = float(c); eb = bandsum(i, j, c)
    eb[3] += float(mtrip(R[i], R[j], [c])[0]) - sum((l + 1) ** 2 * Mfull[l, i, j] * U(l, np.array(c)) / (l + 1) for l in range(LH + 1))
    for b in range(len(bands)): X[('e', k, b)] = eb[b]
def val(t, mu, k0): return float(k0) + sum(float(x) * X[v] for v, x in t.items()) + sum(float(x) * Imu(b) for b, x in mu.items())
need_avoid = ('F1', 'dF1', 'chord')
worst = {}; lag = 0.0; tight = {}
yeq = {int(k): int(v) / S for k, v in doc['eq'].items()}; yle = {int(k): int(v) / S for k, v in doc['le'].items()}
Zs = {int(k): np.array([[int(x) / S for x in r] for r in M]) for k, M in doc['psd'].items()}
for ci, c in enumerate(C):
    tag = c[4][0]
    if c[0] in ('eq', 'le'):
        v = val(c[1], c[2], c[3]); bad = abs(v) if c[0] == 'eq' else max(v, 0)
        lag += (yeq.get(ci, 0) if c[0] == 'eq' else yle.get(ci, 0)) * v
        if tag == 'bern': tight[c[4][1]] = max(tight.get(c[4][1], -1e9), v)
    else:
        nn = c[2]; Mx = np.zeros((nn, nn))
        for (a, b), (t, mu, k0) in c[1].items(): Mx[a, b] = val(t, mu, k0)
        if ci in Zs: lag -= float(np.sum(Zs[ci] * Mx))
        if tag == 'bridge' and not avoid: Mx = Mx[:n, :n]   # extra radius-1 row needs unit avoidance
        bad = max(0.0, -np.linalg.eigvalsh(Mx).min())
    if tag in need_avoid and not avoid: continue
    key = tag + ('' if tag != 'bern' else '-' + c[4][1])
    worst[key] = max(worst.get(key, 0), bad)
print("largest violation per family (numerical error level ~1e-5 expected):")
for k_, v in sorted(worst.items()): print("   %-10s %.2e%s" % (k_, v, "   <-- CHECK" if v > 1e-4 else ""))
# reroot geometry check (direct, no expansion)
ang = lambda p, q, o: (p * p + q * q - o * o) / (2 * p * q); er = 0
for i in range(n):
    for j in range(i, n):
        for k in range(j, n):
            a, b, cc = R[i], R[j], R[k]
            if a + b <= cc or a + cc <= b or b + cc <= a: continue
            v1 = mtrip(a, b, [ang(a, b, cc)])[0]; v2 = mtrip(a, cc, [ang(a, cc, b)])[0]; v3 = mtrip(b, cc, [ang(b, cc, a)])[0]
            er = max(er, abs(v1 - v2), abs(v1 - v3))
print("closest-to-tight Bernstein row value per type (0 = tight):", {k_: '%.2e' % v for k_, v in tight.items()})
if avoid: print("certificate Lagrangian at this point (sum y*value - <Z,X>; must be <= 0 up to num. error): %.3e" % lag)
print("reroot (direct triangle volumes): max |difference| = %.1e" % er)
