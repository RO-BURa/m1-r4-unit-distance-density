"""Independent re-summation of the Lagrangian certificate (exact rationals) and an independent float scan of the
kernel g(t) (scipy Bessel functions; NOT rigorous, only a cross-check of verify4's ball-arithmetic covering).
Uses build4.System only to obtain the constraint list.  Review script, AI Assistant."""
import sys, json, math, numpy as np
from fractions import Fraction as Fr
from collections import defaultdict
from scipy.special import jv
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..')); import build4 as BE
doc = json.load(open(sys.argv[1])); S = int(doc['scale']); BE.DIM = 4
Sy = BE.System(doc['R'], L=doc['L'], K=doc['K'], SOS=doc['SOS'], SOSD=doc['D'], dgrid=Fr(doc['DGRID']), bridge0=doc['BR0'] == '1')
C = Sy.build()
# own PSD test: Cholesky-like with exact rationals via Sylvester? use eigen-free LDL with pivoting on largest diagonal
def psd(Z):
    A = [r[:] for r in Z]; n = len(A); idx = list(range(n))
    while idx:
        k = max(idx, key=lambda i: A[i][i]); p = A[k][k]
        if p < 0: return False
        if p == 0: return all(A[i][j] == 0 for i in idx for j in idx)
        idx.remove(k)
        for i in idx:
            f = A[i][k] / p
            for j in idx: A[i][j] -= f * A[k][j]
    return True
lin = defaultdict(Fr); ker = defaultdict(Fr); c0 = Fr(0); fam = defaultdict(Fr); famcount = defaultdict(int)
def add(t, mu, k0, w, tag):
    global c0
    for v, x in t.items(): lin[v] += w * x
    for b, x in mu.items(): ker[b] += w * x
    c0 += w * k0; fam[tag[0]] += w * k0; famcount[tag[0]] += 1
for k, v in doc['eq'].items():
    k = int(k); assert C[k][0] == 'eq'; add(C[k][1], C[k][2], C[k][3], Fr(int(v), S), C[k][4])
for k, v in doc['le'].items():
    k = int(k); assert C[k][0] == 'le' and int(v) >= 0; add(C[k][1], C[k][2], C[k][3], Fr(int(v), S), C[k][4])
for k, M in doc['psd'].items():
    k = int(k); assert C[k][0] == 'psd'; Z = [[Fr(int(x), S) for x in r] for r in M]
    n = C[k][2]; assert len(Z) == n and all(len(r) == n for r in Z) and all(Z[a][b] == Z[b][a] for a in range(n) for b in range(n))
    assert psd(Z), k
    assert set(C[k][1].keys()) == {(a, b) for a in range(n) for b in range(n)}, "psd entries incomplete"
    for (a, b), (t, mu, k0) in C[k][1].items(): add(t, mu, k0, -Z[a][b], C[k][4])
Gd = lin.pop(('dl',)); assert Gd > 0
kinds = defaultdict(int)
for v in lin: kinds[v[0]] += 1
rho = {k: BE.rho_exact(c, Sy.bands) for k, (i, j, c) in enumerate(Sy.points)}
res = sum(abs(x) * (rho[v[1]][v[2]] if v[0] == 'e' else 1) for v, x in lin.items())
eta = Fr(int(doc['eta']), S)
B = (-c0 + res + eta) / Gd
print("constraints used: eq %d, le %d, psd %d of %d" % (len(doc['eq']), len(doc['le']), len(doc['psd']), len(C)))
print("families used:", dict(famcount))
print("C0 by family:", {k: round(float(v), 10) for k, v in fam.items() if v})
print("leftover finite variables by kind:", dict(kinds), " max |G_v| = %.3e" % max(abs(float(x)) for x in lin.values()))
print("G_delta = %.15f  C0 = %.15f  resid = %.3e  eta = %.1e" % (Gd, c0, res, eta))
print("bound B = %.12f  (< 1/11 = %.12f: %s)" % (B, 1 / 11, B < Fr(1, 11)))
# kernel scan (float)
c1 = ker.pop(('one',), Fr(0)); cJ = float(ker.pop(('J2',), Fr(0)))
oms = [(math.sqrt(float(b[1])), float(x)) for b, x in ker.items() if b[0] == 'om']
prs = [(b[1], float(b[2]), float(b[3]), float(x)) for b, x in ker.items() if b[0] == 'ww']
assert len(oms) + len(prs) == len(ker)
def g(t):
    v = float(c1) + cJ * jv(2, t)
    for s, x in oms: v = v + x * 2 * jv(1, s * t) / (s * t)
    for l, a, b, x in prs: v = v + x * (2 * jv(l + 1, a * t) / (a * t)) * (2 * jv(l + 1, b * t) / (b * t))
    return v
ts = np.concatenate([np.linspace(1e-4, 80, 400001), np.linspace(80, 3000, 300001)])
gv = g(ts); i = gv.argmin()
print("float scan of g on (0, 3000]: min %.9f at t = %.5f;  -eta = %.1e;  min + eta = %.3e" % (gv[i], ts[i], -float(eta), gv[i] + float(eta)))
print("float scan: g(t) on [1000,3000] in [%.6f, %.6f], c_1 = %.6f" % (gv[ts > 1000].min(), gv[ts > 1000].max(), float(c1)))
