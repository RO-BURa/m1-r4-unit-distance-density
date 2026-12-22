"""build4.py -- constraint system of the single-anchored relaxation for unit-distance-avoiding sets in R^4,
in exact rational arithmetic.  Shared by the float search and the exact verifier.  Written with AI Assistant.

Setting (n = 4).  A = measurable unit-avoiding set of density delta > 0 (periodic sets suffice).  Pair density
F(d) = delta phi(d), phi(d) = delta + int Om(t d) dmu(t), Om(x) = 2 J_1(x)/x, mu >= 0 on t > 0 with
delta + mu(0, oo) = 1 (phi(0) = 1).  Conditional triple density for an occupied anchor a and points a + r_i u,
a + r_j v (|u| = |v| = 1, c = <u, v>):
    m_ij(c) = sum_l h_l M_l[ij] P_l(c),   h_l = (l+1)^2,  P_l(c) = U_l(c)/(l+1)   (Gegenbauer, S^3).
Addition theorem:  Om(t |r_i u - r_j v|) = sum_l h_l w_l(r_i t) w_l(r_j t) P_l(c),   w_l(x) = 2 J_{l+1}(x)/x.

Variables (finite):  ('dl',) delta;  ('phiR', i) phi(r_i);  ('M', l, i, j) i <= j, l <= L;
  ('s', b, i) = sum_{l in band b} h_l M_l[ii] (tail mass, >= 0);  ('e', k, b) tail of the k-th point evaluation.
Constraint = (kind, terms, mu, const, tag), value = const + sum terms[v] x_v + int sum mu[basis] f_basis(t) dmu(t);
kind 'eq' (= 0), 'le' (<= 0), 'psd' (matrix of such values is PSD; terms is then a dict (a, b) -> (terms, mu, const)).
Kernel bases: ('one',) = 1;  ('om', q) = Om(t sqrt q);  ('ww', l, a, b) = w_l(a t) w_l(b t) (a <= b);  ('J2',) = J_2(t).
"""
from fractions import Fraction as Fr
from math import comb, factorial
from flint import arb, ctx
ctx.prec = max(ctx.prec, 200)


def A(x):
    if isinstance(x, arb): return x
    x = Fr(x); return arb(x.numerator) / arb(x.denominator)


def addto(d, k, v):
    if v:
        d[k] = d.get(k, 0) + v


DIM = 4   # 4 = the real system;  3 = test mode (Legendre / sinc), used only to cross-check against the R^3 pipeline


def hP(L, c):
    """h_l P_l(c), l = 0..L"""
    if DIM == 4:
        U = cheb_u(L, c); return [(l + 1) * U[l] for l in range(L + 1)]
    P = [Fr(1), c]
    for l in range(1, L): P.append(((2 * l + 1) * c * P[l] - l * P[l - 1]) / (l + 1))
    return [(2 * l + 1) * P[l] for l in range(L + 1)]


def hdim(l): return (l + 1) ** 2 if DIM == 4 else 2 * l + 1


def cheb_u(L, c):
    U = [Fr(1), 2 * c]
    for l in range(1, L): U.append(2 * c * U[l] - U[l - 1])
    return U[:L + 1]


# tail bands for l > L.  |P_l(cos th)| = |sin((l+1) th)| / ((l+1) sin th) <= min(1, 1/((l+1) sin th)).
_ALLB = [(lo, None) for lo in ()]


def make_bands(L):
    out = []; lo = L + 1
    for hi in (2 * L, 4 * L, 8 * L, 16 * L, 64 * L):
        out.append((lo, hi)); lo = hi + 1
    out.append((lo, None)); return out


def rho_exact(c, bands):
    """rational upper bounds of |P_l(c)| for l in each band (proved by the formula above)"""
    out = []
    s2 = 1 - c * c
    for lo, hi in bands:
        if s2 <= 0: out.append(Fr(1)); continue
        # 1/((lo+1) sqrt(s2)) rounded up to a rational
        if DIM == 3:   # test mode only: |P_l(cos th)| <= sqrt(2/(pi l sin th))
            out.append(min(Fr(1), Fr(float((2 / (3.14159 * lo * float(s2) ** 0.5)) ** 0.5 * 1.001)).limit_denominator(10 ** 9))); continue
        x = 1 / ((lo + 1) * float(s2) ** 0.5)
        r = Fr(x * (1 + 1e-9) + 1e-12).limit_denominator(10 ** 12) + Fr(1, 10 ** 12)
        while r * r * (lo + 1) ** 2 * s2 < 1: r += Fr(1, 10 ** 9)
        out.append(min(Fr(1), r))
    return out


def ipow(p):
    """(2/pi) int_{-1}^{1} x^p sqrt(1-c^2) dc, x = (1+c)/2"""
    return Fr(4 * factorial(2 * p + 2), 4 ** (p + 1) * factorial(p + 1) * factorial(p + 2))


def upoly(l):
    """U_l(2x-1) as a list of rational coefficients in powers of x"""
    P = [[Fr(1)], [Fr(-2), Fr(4)]]
    for k in range(1, l):
        a = P[k]; b = P[k - 1]; n = [Fr(0)] * (len(a) + 1)
        for i, v in enumerate(a):   # 2c U_k = (4x - 2) U_k
            n[i + 1] += 4 * v; n[i] -= 2 * v
        for i, v in enumerate(b): n[i] -= v
        P.append(n)
    return P[l]


_bc = {}


def bern4(K):
    """beta[a][l] = E_w[P_l(c) B_{a,K}(x)] h_l / (l+1), w = normalised weight sqrt(1-c^2) (DIM 4: = (2/pi) int U_l B w),
    l <= K (zero for l > K by orthogonality).  The row is sum_l beta[a][l] (l+1) G_l = E_w[g B_a]."""
    if K in _bc: return _bc[K]
    if DIM == 3:
        out = []
        for a in range(K + 1):
            row = []
            for l in range(K + 1):
                P = [[Fr(1)], [Fr(-1), Fr(2)]]
                for k in range(1, l):
                    n_ = [Fr(0)] * (len(P[k]) + 1)
                    for i, v in enumerate(P[k]): n_[i + 1] += Fr(2 * k + 1, k + 1) * 2 * v; n_[i] -= Fr(2 * k + 1, k + 1) * v
                    for i, v in enumerate(P[k - 1]): n_[i] -= Fr(k, k + 1) * v
                    P.append(n_)
                s = Fr(0)
                for i, u in enumerate(P[l]):
                    for j in range(K - a + 1):
                        s += u * comb(K, a) * comb(K - a, j) * (-1) ** j * Fr(1, a + j + i + 1)
                row.append(s * Fr(2 * l + 1, l + 1))
            out.append(row)
        _bc[K] = out; return out
    Up = [upoly(l) for l in range(K + 1)]
    out = []
    for a in range(K + 1):
        Bp = [Fr(0)] * (K + 1)
        for j in range(K - a + 1): Bp[a + j] += comb(K, a) * comb(K - a, j) * (-1) ** j
        row = []
        for l in range(K + 1):
            s = Fr(0)
            for i, u in enumerate(Up[l]):
                if not u: continue
                for j, bb in enumerate(Bp):
                    if bb: s += u * bb * ipow(i + j)
            row.append(s)
        out.append(row)
    _bc[K] = out; return out


def ulin(a, b):
    """U_a U_b = sum_{k=0}^{min(a,b)} U_{a+b-2k}: dict degree -> multiplicity"""
    d = {}
    for k in range(min(a, b) + 1): d[a + b - 2 * k] = d.get(a + b - 2 * k, 0) + 1
    return d


def umul(p, q):
    out = {}
    for a, x in p.items():
        for b, y in q.items():
            for c, m in ulin(a, b).items(): out[c] = out.get(c, 0) + x * y * m
    return out


ONE_MINUS_C2 = {0: Fr(3, 4), 2: Fr(-1, 4)}   # 1 - c^2 = (3 - U_2)/4


class System:
    def __init__(self, R, L=32, K=32, SOS=None, SOSD=16, BTYPES=("U", "Lo", "Si", "Sj", "V"), dgrid=Fr(1, 200), dmax=Fr(3),
                 bridge0=True):
        self.R = [Fr(r) for r in R]; self.n = len(self.R); self.L = L; self.K = K
        self.SOS = set(SOS or []); self.D = SOSD; self.BT = BTYPES
        assert 2 * SOSD <= L or not self.SOS
        self.bands = make_bands(L); self.cons = []; self.npoint = 0; self.points = []
        self.dgrid = dgrid; self.dmax = dmax; self.bridge0 = bridge0

    def M(self, l, i, j): return ('M', l, min(i, j), max(i, j))

    def point(self, i, j, c):
        c = Fr(c); t = {}
        if c == 1 and i == j:
            for l in range(self.L + 1): addto(t, self.M(l, i, i), hdim(l))
            for b in range(len(self.bands)): addto(t, ('s', b, i), 1)
            return t
        H = hP(self.L, c)
        for l in range(self.L + 1): addto(t, self.M(l, i, j), H[l])
        k = self.npoint; self.npoint += 1; self.points.append((i, j, c))
        rb = rho_exact(c, self.bands)
        for b in range(len(self.bands)):
            addto(t, ('e', k, b), 1)
            for sg in (1, -1):   # sg e - rho/2 (s_bi + s_bj) <= 0
                tt = {('e', k, b): sg}; addto(tt, ('s', b, i), -rb[b] / 2); addto(tt, ('s', b, j), -rb[b] / 2)
                self.cons.append(('le', tt, {}, Fr(0), ('err', k, b, sg)))
        return t

    def gfun(self, typ, i, j, lmax):
        """G_l (l <= lmax) of the function g <= 0 of Boolean type typ on the pair of spheres (i, j), as (terms, mu, const)"""
        R = self.R; out = []
        for l in range(lmax + 1):
            t = {}; mu = {}; c0 = Fr(0)
            if typ == "U":
                t[self.M(l, i, j)] = Fr(1); mu[('ww', l, min(R[i], R[j]), max(R[i], R[j]))] = Fr(-1)
                if l == 0: t[('dl',)] = Fr(-1)
            elif typ == "Lo":
                t[self.M(l, i, j)] = Fr(-1)
            elif typ in ("Si", "Sj"):
                t[self.M(l, i, j)] = Fr(1)
                if l == 0: t[('phiR', i if typ == "Si" else j)] = Fr(-1)
            elif typ == "V":
                t[self.M(l, i, j)] = Fr(-1)
                if l == 0: t[('phiR', i)] = t.get(('phiR', i), 0) + 1; t[('phiR', j)] = t.get(('phiR', j), 0) + 1; c0 = Fr(-1)
            out.append((t, mu, c0))
        return out

    def build(self):
        R, n, L = self.R, self.n, self.L; C = self.cons
        for i in range(n):
            C.append(('eq', {('phiR', i): 1, ('dl',): -1}, {('om', R[i] ** 2): -1}, Fr(0), ('phiR', i)))
        C.append(('eq', {('dl',): 1}, {('one',): 1}, Fr(-1), ('mass',)))
        C.append(('eq', {('dl',): 1}, {('om', Fr(1)): 1}, Fr(0), ('F1',)))
        C.append(('eq', {}, {('J2',): 1}, Fr(0), ('dF1',)))
        k = 1
        while self.dgrid * k <= self.dmax:
            d2 = (self.dgrid * k) ** 2
            if d2 != 1:
                C.append(('le', {('dl',): -1}, {('om', d2): -1}, Fr(0), ('phi>=0', k)))
            C.append(('le', {('dl',): 1}, {('om', d2): 1}, Fr(-1), ('phi<=1', k)))
            k += 1
        for i in range(n):
            t = self.point(i, i, Fr(1)); addto(t, ('phiR', i), -1); C.append(('eq', t, {}, Fr(0), ('diag', i)))
        for i in range(n):
            for j in range(i, n):
                c = (R[i] ** 2 + R[j] ** 2 - 1) / (2 * R[i] * R[j])
                if -1 < c < 1:
                    t = self.point(i, j, c); C.append(('eq', t, {}, Fr(0), ('chord', i, j, self.npoint - 1)))
        ang = lambda p, q, o: (p * p + q * q - o * o) / (2 * p * q)
        for i in range(n):
            for j in range(i, n):
                for kk in range(j, n):
                    a, b, cc = R[i], R[j], R[kk]
                    if a + b <= cc or a + cc <= b or b + cc <= a: continue
                    k0 = self.npoint
                    e1 = self.point(i, j, ang(a, b, cc)); e2 = self.point(i, kk, ang(a, cc, b)); e3 = self.point(j, kk, ang(b, cc, a))
                    for w_, e in ((1, e2), (2, e3)):   # tag: m at point k0 equals m at point k0 + w_
                        t = dict(e1)
                        for v, c in e.items(): addto(t, v, -c)
                        C.append(('eq', t, {}, Fr(0), ('reroot', i, j, kk, k0, k0 + w_)))
        # Boolean inequalities g <= 0, tested against nonnegative polynomials of c (weight sqrt(1-c^2))
        K = self.K; beta = bern4(K) if (set(self.BT) - self.SOS) else None; D = self.D
        for i in range(n):
            for j in range(i, n):
                for typ in self.BT:
                    if typ == "Sj" and i == j: continue
                    if typ in self.SOS:
                        G = self.gfun(typ, i, j, 2 * D)
                        for (nb, w) in ((D + 1, {0: Fr(1)}), (D, ONE_MINUS_C2)):
                            ent = {}
                            for a in range(nb):
                                for b in range(a, nb):
                                    pr = umul(umul({a: 1}, {b: 1}), w); t = {}; mu = {}; c0 = Fr(0)
                                    for l, mult in pr.items():   # entry = -(2/pi) int g U_a U_b w = -sum mult (l+1) G_l
                                        tl, ml, cl = G[l]; f = -mult * (l + 1)
                                        for v, x in tl.items(): addto(t, v, f * x)
                                        for v, x in ml.items(): addto(mu, v, f * x)
                                        c0 += f * cl
                                    ent[(a, b)] = ent[(b, a)] = (t, mu, c0)
                            C.append(('psd', ent, nb, None, ('sos', typ, i, j, 0 if w == {0: Fr(1)} else 1)))
                    else:
                        G = self.gfun(typ, i, j, K)
                        for a in range(K + 1):
                            t = {}; mu = {}; c0 = Fr(0)
                            for l in range(K + 1):
                                f = beta[a][l] * (l + 1)
                                if not f: continue
                                tl, ml, cl = G[l]
                                for v, x in tl.items(): addto(t, v, f * x)
                                for v, x in ml.items(): addto(mu, v, f * x)
                                c0 += f * cl
                            C.append(('le', t, mu, c0, ('bern', typ, i, j, a)))
        for b in range(len(self.bands)):
            for i in range(n): C.append(('le', {('s', b, i): -1}, {}, Fr(0), ('s>=0', b, i)))
        for l in range(L + 1):
            ent = {}; off = 1 if l == 0 else 0
            for i in range(n):
                for j in range(n): ent[(i + off, j + off)] = ({self.M(l, i, j): Fr(1)}, {}, Fr(0))
            if l == 0:
                ent[(0, 0)] = ({}, {}, Fr(1))
                for i in range(n): ent[(0, i + 1)] = ent[(i + 1, 0)] = ({('phiR', i): Fr(1)}, {}, Fr(0))
            C.append(('psd', ent, n + off, None, ('mode', l)))
            if l >= 1 or self.bridge0:
                ext = R + [Fr(1)]; ent = {}
                for a in range(n + 1):
                    for b in range(n + 1):
                        t = {self.M(l, a, b): Fr(-1)} if (a < n and b < n) else {}
                        if l == 0: t[('dl',)] = Fr(1)
                        ent[(a, b)] = (t, {('ww', l, min(ext[a], ext[b]), max(ext[a], ext[b])): Fr(1)}, Fr(0))
                C.append(('psd', ent, n + 1, None, ('bridge', l)))
        return C
