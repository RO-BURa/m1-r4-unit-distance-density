#!/usr/bin/env python3
"""verify_indep.py CERT.json -- independent exact verifier for a Lagrangian certificate bounding the density of
measurable unit-distance-avoiding sets in R^4.  Written with AI Assistant; independent of build4.py / verify4.py
(nothing is imported or copied from them).  Every constraint is rebuilt from its tag and the point list alone.

Argument.  With y_eq free, y_le >= 0 and Z PSD (all exact rationals),
    sum y_eq val + sum y_le val - sum <Z, X> = C0 + sum_v G_v x_v + int g dmu  <= 0
for every admissible point.  If g(t) >= -eta on t > 0 (mu >= 0 has mass 1 - delta <= 1) and |x_v| <= B_v, then
    delta <= (-C0 + sum_{v != delta} |G_v| B_v + eta) / G_delta      (G_delta > 0).

Kernel check (own method).  g = c1 + cJ J_2(t) + sum_r c_r Om(r t) + sum c w_l(a t) w_l(b t).
 * [0, T] is cut into pieces with exact dyadic ends.  On each piece g is expanded in a Taylor polynomial of degree
   N-1 about an exact centre (about t = 0: exact rational power series; elsewhere: arb ball values of J_n), with
   remainder <= Mtot h^N / N!,  Mtot = |cJ| + sum |c_r| r^N + sum |c| (a+b)^N, using |d^m/dx^m J_n| <= 1 (Bessel's
   integral, integer n >= 0), |w_l^(m)| <= 1 (Funk-Hecke: w_l(x) = i^-l E_{u in S^3}[e^{i x u_1} U_l(u_1)/(l+1)])
   and Leibniz for products.  The polynomial is bounded below by recursive bisection with exact centres: at each
   centre the shifted coefficients q_m are formed in arb and the bound is
   (q0 - q1^2/(4 q2) if q2 > 0 else q0 - |q1| e - |q2| e^2) - sum_{m>=3} |q_m| e^m - remainder.
 * t >= T: Landau |J_nu(x)| <= 0.7858 x^(-1/3) (nu >= 0, x > 0), so |w_l(x)| <= min(1, 1.5716 x^(-4/3)); all these
   bounds decrease in t, so |g - c1| <= tail(T) on [T, oo), evaluated in arb.
Usage:  python3 verify_indep.py CERT.json [--rho-pad=1e-9]
"""
import sys, os, json, time
from fractions import Fraction as Fr
from math import comb, factorial
from multiprocessing import Pool
from flint import arb, ctx

T_START = time.time()
NB = 6                      # number of tail bands
LANDAU = Fr(7858, 10000)    # >= 0.7857468704...
RHO_PAD = Fr(0)             # optional relative enlargement of rho_b (--rho-pad=1e-9); any pad >= 0 stays valid


def fail(msg):
    print("FAILED: " + msg); sys.exit(1)


def need(cond, msg):
    if not cond: fail(msg)


# ------------------------------------------------------------------ exact helpers
def is_psd(Z):
    """exact PSD test of a symmetric rational matrix: LDL^T with diagonal pivoting (largest diagonal first)"""
    A = [row[:] for row in Z]; idx = list(range(len(A)))
    while idx:
        p = max(idx, key=lambda q: A[q][q])
        d = A[p][p]
        if d < 0: return False
        if d == 0:
            return all(A[a][b] == 0 for a in idx for b in idx)
        idx.remove(p)
        for a in idx:
            f = A[a][p] / d
            if f:
                for b in idx: A[a][b] -= f * A[p][b]
    return True


def cheb_u_vals(L, c):
    """U_0(c) .. U_L(c), exact"""
    U = [Fr(1), 2 * c]
    while len(U) < L + 1: U.append(2 * c * U[-1] - U[-2])
    return U[:L + 1]


def cheb_u_coeffs(l):
    """integer coefficients of U_l in powers of c"""
    P0, P1 = [1], [0, 2]
    if l == 0: return P0
    for _ in range(l - 1):
        n = [0] * (len(P1) + 1)
        for i, v in enumerate(P1): n[i + 1] += 2 * v
        for i, v in enumerate(P0): n[i] -= v
        P0, P1 = P1, n
    return P1


def polymul(p, q):
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q): out[i + j] += a * b
    return out


def beta_table(K):
    """beta[a][l] = (2/pi) int_{-1}^{1} U_l(c) B_{a,K}((1+c)/2) sqrt(1-c^2) dc, via semicircle moments:
    (2/pi) int c^(2p) sqrt(1-c^2) dc = Catalan(p) / 4^p, odd moments vanish."""
    mom = lambda m: Fr(0) if m % 2 else Fr(comb(m, m // 2), (m // 2 + 1) * 4 ** (m // 2))
    out = []
    for a in range(K + 1):
        B = [Fr(comb(K, a))]
        for _ in range(a): B = polymul(B, [Fr(1, 2), Fr(1, 2)])
        for _ in range(K - a): B = polymul(B, [Fr(1, 2), Fr(-1, 2)])
        row = []
        for l in range(K + 1):
            pr = polymul(cheb_u_coeffs(l), B)
            row.append(sum(v * mom(m) for m, v in enumerate(pr) if v))
        out.append(row)
    return out


def rho_band(c, lo):
    """rational rho >= min(1, 1/((lo+1) sqrt(1-c^2))): the least multiple of 2^-40 that is >= the bound"""
    s2 = 1 - c * c
    if s2 <= 0: return Fr(1)
    # need N^2 (lo+1)^2 s2 >= 2^80, N integer
    X = Fr(2 ** 80) / ((lo + 1) ** 2 * s2)
    Xc = -((-X.numerator) // X.denominator)
    N = isqrt_ceil(Xc)
    r = Fr(N, 2 ** 40)
    assert r * r * (lo + 1) ** 2 * s2 >= 1
    return min(Fr(1), r)


def isqrt_ceil(n):
    from math import isqrt
    s = isqrt(n)
    return s if s * s == n else s + 1


# ------------------------------------------------------------------ main
def main(path):
    doc = json.load(open(path))
    S = int(doc["scale"]); need(S > 0, "scale")
    R = [Fr(r) for r in doc["R"]]; n = len(R)
    need(all(r > 0 for r in R), "radii must be positive")
    K = int(doc["K"]); L = int(doc["L"])
    need(0 <= K <= L, "need K <= L (Bernstein rows use M_l, l <= K)")
    need(list(doc.get("SOS", [])) == [], "SOS blocks present: this verifier refuses them")
    DG = Fr(doc["DGRID"]); need(DG > 0, "DGRID")
    eta = Fr(int(doc["eta"]), S); need(eta >= 0, "eta")
    need("tags" in doc and "points" in doc, "certificate has no tags / points")
    tags = {int(k): [str(x) for x in v] for k, v in doc["tags"].items()}
    pts = []
    for p in doc["points"]:
        i, j, c = int(p[0]), int(p[1]), Fr(str(p[2]))
        need(0 <= i < n and 0 <= j < n and -1 <= c <= 1, "bad point %s" % (p,))
        pts.append((i, j, c))
    bands_lo = [L + 1, 2 * L + 1, 4 * L + 1, 8 * L + 1, 16 * L + 1, 64 * L + 1]
    rho = [[min(Fr(1), rho_band(c, lo) * (1 + RHO_PAD)) for lo in bands_lo] for (i, j, c) in pts]
    print("certificate: n = %d radii %s, K = %d, L = %d, %d points, %d tags, scale %d, eta = %s, BR0 = %s"
          % (n, [str(r) for r in R], K, L, len(pts), len(tags), S, eta, doc.get("BR0")), flush=True)

    # multipliers
    yeq = {int(k): Fr(int(v), S) for k, v in doc["eq"].items()}
    yle = {}
    for k, v in doc["le"].items():
        need(int(v) >= 0, "negative le multiplier at %s" % k); yle[int(k)] = Fr(int(v), S)
    Zs = {}
    for k, M in doc["psd"].items():
        Z = [[Fr(int(v), S) for v in row] for row in M]
        m = len(Z)
        need(all(len(r) == m for r in Z), "Z not square")
        need(all(Z[a][b] == Z[b][a] for a in range(m) for b in range(a)), "Z not symmetric")
        need(is_psd(Z), "Z not PSD at constraint %s" % k)
        Zs[int(k)] = Z
    print("multipliers: %d eq, %d le (all >= 0), %d psd (all PSD, exact)  (%.1fs)"
          % (len(yeq), len(yle), len(Zs), time.time() - T_START), flush=True)

    # accumulators
    G = {}; KER = {}; C0 = [Fr(0)]

    def addv(key, w):
        if w: G[key] = G.get(key, 0) + w

    def addk(key, w):
        if w: KER[key] = KER.get(key, 0) + w

    Mv = lambda l, i, j: ('M', l, min(i, j), max(i, j))
    ww = lambda l, a, b: ('ww', l, min(a, b), max(a, b))

    def ev(k, w):   # w * ev_k
        i, j, c = pts[k]
        U = cheb_u_vals(L, c)
        for l in range(L + 1): addv(Mv(l, i, j), w * (l + 1) * U[l])
        for b in range(NB): addv(('e', k, b), w)

    beta = None
    kinds = {'phiR': 'eq', 'mass': 'eq', 'F1': 'eq', 'dF1': 'eq', 'phi>=0': 'le', 'phi<=1': 'le', 'diag': 'eq',
             'chord': 'eq', 'reroot': 'eq', 'err': 'le', 'bern': 'le', 's>=0': 'le', 'mode': 'psd', 'bridge': 'psd'}
    used = [(k, 'eq', y) for k, y in yeq.items()] + [(k, 'le', y) for k, y in yle.items()] + \
           [(k, 'psd', Z) for k, Z in Zs.items()]
    cnt = {}
    sq = lambda x: x * x
    for ci, kind, w in used:
        need(ci in tags, "constraint %d has a multiplier but no tag" % ci)
        t = tags[ci]; name = t[0]; a = t[1:]
        need(kinds.get(name) == kind, "tag %s does not match kind %s" % (t, kind))
        cnt[name] = cnt.get(name, 0) + 1
        if kind == 'psd':
            Z = w
            l = int(a[0]); need(0 <= l <= L and len(a) == 1, "bad psd tag %s" % t)
            if name == 'mode':
                if l >= 1:
                    need(len(Z) == n, "mode size")
                    for p in range(n):
                        for q in range(n): addv(Mv(l, p, q), -Z[p][q])
                else:
                    need(len(Z) == n + 1, "mode 0 size")
                    C0[0] -= Z[0][0]
                    for p in range(n):
                        addv(('phiR', p), -(Z[0][p + 1] + Z[p + 1][0]))
                        for q in range(n): addv(Mv(0, p, q), -Z[p + 1][q + 1])
            else:
                need(len(Z) == n + 1, "bridge size")
                ext = R + [Fr(1)]
                for p in range(n + 1):
                    for q in range(n + 1):
                        z = Z[p][q]
                        if not z: continue
                        if l == 0: addv(('dl',), -z)
                        addk(ww(l, ext[p], ext[q]), -z)
                        if p < n and q < n: addv(Mv(l, p, q), z)
            continue
        y = w
        if name == 'phiR':
            i = int(a[0]); need(0 <= i < n and len(a) == 1, "tag %s" % t)
            addv(('phiR', i), y); addv(('dl',), -y); addk(('om', R[i]), -y)
        elif name == 'mass':
            addv(('dl',), y); addk(('one',), y); C0[0] -= y
        elif name == 'F1':
            addv(('dl',), y); addk(('om', Fr(1)), y)
        elif name == 'dF1':
            addk(('J2',), y)
        elif name in ('phi>=0', 'phi<=1'):
            k = int(a[0]); need(k >= 1 and len(a) == 1, "tag %s" % t); d = k * DG
            if name == 'phi>=0':
                addv(('dl',), -y); addk(('om', d), -y)
            else:
                addv(('dl',), y); addk(('om', d), y); C0[0] -= y
        elif name == 'diag':
            i = int(a[0]); need(0 <= i < n and len(a) == 1, "tag %s" % t)
            for l in range(L + 1): addv(Mv(l, i, i), y * (l + 1) ** 2)
            for b in range(NB): addv(('s', b, i), y)
            addv(('phiR', i), -y)
        elif name == 'chord':
            i, j, k = map(int, a); need(0 <= k < len(pts), "tag %s" % t)
            pi_, pj, c = pts[k]
            need({pi_, pj} == {i, j} or (pi_, pj) == (i, j), "chord point radii mismatch %s" % t)
            need(-1 < c < 1 and sq(R[pi_]) + sq(R[pj]) - 2 * R[pi_] * R[pj] * c == 1, "chord geometry %s" % t)
            ev(k, y)
        elif name == 'reroot':
            i, j, kk, k1, k2 = map(int, a)
            need(0 <= k1 < len(pts) and 0 <= k2 < len(pts), "tag %s" % t)
            tri = sorted([sq(R[i]), sq(R[j]), sq(R[kk])])
            for k in (k1, k2):
                pi_, pj, c = pts[k]
                need(-1 < c < 1, "reroot point degenerate %s" % t)
                side = sorted([sq(R[pi_]), sq(R[pj]), sq(R[pi_]) + sq(R[pj]) - 2 * R[pi_] * R[pj] * c])
                need(side == tri, "reroot points are not the triangle %s" % t)
            ev(k1, y); ev(k2, -y)
        elif name == 'err':
            k, b, sg = int(a[0]), int(a[1]), int(a[2])
            need(0 <= k < len(pts) and 0 <= b < NB and sg in (1, -1), "tag %s" % t)
            i, j, c = pts[k]; r = rho[k][b]
            addv(('e', k, b), sg * y); addv(('s', b, i), -y * r / 2); addv(('s', b, j), -y * r / 2)
        elif name == 'bern':
            typ = a[0]; i, j, aa = int(a[1]), int(a[2]), int(a[3])
            need(typ in ('U', 'Lo', 'Si', 'Sj', 'V') and 0 <= i < n and 0 <= j < n and 0 <= aa <= K, "tag %s" % t)
            if beta is None: beta = beta_table(K)
            for l in range(K + 1):
                f = y * (l + 1) * beta[aa][l]
                if not f: continue
                if typ == 'U':
                    addv(Mv(l, i, j), f); addk(ww(l, R[i], R[j]), -f)
                    if l == 0: addv(('dl',), -f)
                elif typ == 'Lo':
                    addv(Mv(l, i, j), -f)
                elif typ in ('Si', 'Sj'):
                    addv(Mv(l, i, j), f)
                    if l == 0: addv(('phiR', i if typ == 'Si' else j), -f)
                else:  # V
                    addv(Mv(l, i, j), -f)
                    if l == 0: addv(('phiR', i), f); addv(('phiR', j), f); C0[0] -= f
        elif name == 's>=0':
            b, i = int(a[0]), int(a[1]); need(0 <= b < NB and 0 <= i < n, "tag %s" % t)
            addv(('s', b, i), -y)
        else:
            fail("unknown tag %s" % t)
    C0 = C0[0]
    print("constraints used: " + ", ".join("%s %d" % kv for kv in sorted(cnt.items())), flush=True)

    Gd = G.pop(('dl',), Fr(0)); need(Gd > 0, "coefficient of delta must be positive")
    resid = Fr(0)
    for v, c in G.items():
        if not c: continue
        if v[0] == 'e': Bv = rho[v[1]][v[2]]
        elif v[0] in ('phiR', 'M', 's'): Bv = Fr(1)
        else: fail("unknown variable %s" % (v,))
        resid += abs(c) * Bv
    c1 = KER.pop(('one',), Fr(0)); cJ = KER.pop(('J2',), Fr(0))
    oms = sorted([(k[1], c) for k, c in KER.items() if k[0] == 'om' and c])
    prods = sorted([(k[1], k[2], k[3], c) for k, c in KER.items() if k[0] == 'ww' and c])
    need(all(k[0] in ('om', 'ww') for k in KER), "unknown kernel")
    print("identity: G_delta = %.12f  C0 = %.12f  residual = %.4e  kernel: c1 = %.9e, cJ = %.4e, %d Om, %d products"
          % (Gd, C0, resid, c1, cJ, len(oms), len(prods)), flush=True)

    # ---------------- kernel: tail
    floor = c1 + eta
    need(floor > 0, "c1 + eta must be positive")
    T = 16
    while not (tail_bound(T, cJ, oms, prods) < floor_arb(floor)):
        T += 8; need(T <= 4096, "tail bound never below c1 + eta")
    tb = tail_bound(T, cJ, oms, prods)
    print("tail: for t >= %d, |g - c1| <= %.4e < c1 + eta = %.4e  (Landau)" % (T, float(tb.mid()), float(floor)), flush=True)

    # ---------------- kernel: covering of [0, T]
    payload = dict(c1=str(c1), cJ=str(cJ), eta=str(eta), oms=[(str(r), str(c)) for r, c in oms],
                   prods=[(l, str(a_), str(b_), str(c)) for l, a_, b_, c in prods])
    pieces = [(Fr(0), Fr(2))] + [(Fr(2) + Fr(k, 2), Fr(2) + Fr(k + 1, 2)) for k in range(2 * (T - 2))]
    nproc = max(1, min(int(os.environ.get("NPROC", "4")), os.cpu_count() or 1))
    with Pool(nproc, initializer=w_init, initargs=(payload,)) as pool:
        res = pool.map(w_piece, [(str(a_), str(b_)) for a_, b_ in pieces], chunksize=1)
    bad = [r for r in res if not r[0]]
    need(not bad, "kernel inequality not verified on %s" % [r[1] for r in bad])
    cover = sorted((Fr(r[1][0]), Fr(r[1][1])) for r in res)
    need(cover[0][0] == 0 and cover[-1][1] == T and all(cover[q][1] == cover[q + 1][0] for q in range(len(cover) - 1)),
         "pieces do not cover [0, T]")
    nb = sum(r[2] for r in res); gmin = min(r[3] for r in res); tmin = [r[4] for r in res if r[3] == gmin][0]
    print("kernel: g(t) >= -eta on (0, %d] (%d pieces with exact ends, %d boxes); sampled min of g about %.9e near t = %.4f  (%.1fs)"
          % (T, len(pieces), nb, gmin, tmin, time.time() - T_START), flush=True)

    B = (-C0 + resid + eta) / Gd
    num = B.numerator * 10 ** 9; Bd = Fr(-((-num) // B.denominator), 10 ** 9)
    print("bound (exact) B = %.12f" % B)
    print("RESULT: unit-distance-avoiding measurable sets in R^4 have upper density <= %.9f   (%.1fs)"
          % (Bd, time.time() - T_START))
    print("        1/B > %d, so the measurable chromatic number of R^4 is >= %d." % (-(-Bd.denominator // Bd.numerator) - 1, -(-Bd.denominator // Bd.numerator)))


# ------------------------------------------------------------------ arb helpers
def A(q):
    q = Fr(q); return arb(q.numerator) / arb(q.denominator)


def floor_arb(f):
    return A(f)


def tail_bound(T, cJ, oms, prods):
    ctx.prec = 128
    lam = A(LANDAU); Ta = A(T)

    def wb(x):   # bound for |w_l(x)|, |Om(x)|
        v = 2 * lam * x ** (A(-4) / 3)
        return v if v < 1 else arb(1)
    s = abs(A(cJ)) * lam * Ta ** (A(-1) / 3)
    for r, c in oms: s += abs(A(c)) * wb(A(r) * Ta)
    for l, a, b, c in prods: s += abs(A(c)) * wb(A(a) * Ta) * wb(A(b) * Ta)
    return s


# ------------------------------------------------------------------ kernel worker
W = {}
N_MID = 14     # Taylor degree + 1 on interior pieces
N_ZERO = 44    # on the piece at t = 0


def w_init(p):
    ctx.prec = 256
    W["c1"] = Fr(p["c1"]); W["eta"] = Fr(p["eta"]); W["cJ"] = Fr(p["cJ"])
    W["oms"] = [(Fr(r), Fr(c)) for r, c in p["oms"]]
    W["prods"] = [(l, Fr(a), Fr(b), Fr(c)) for l, a, b, c in p["prods"]]
    rad = {}
    for l, a, b, c in W["prods"]:
        for r in (a, b): rad[r] = max(rad.get(r, -1), l)
    W["rad"] = rad
    # derivative weights: J_n^(m)(x)/m! = sum_k D[m][k] J_{n-m+2k}(x),  D[m][k] = (-1)^k C(m,k) / (2^m m!)
    W["D"] = [[A(Fr((-1) ** k * comb(m, k), 2 ** m * factorial(m))) for k in range(m + 1)] for m in range(max(N_MID, 2))]
    W["fl"] = A(-W["eta"])


def mtot(N):
    """sup over t of |d^N/dt^N (g - c1)|, bounded above (exact rational)"""
    s = abs(W["cJ"])
    for r, c in W["oms"]: s += abs(c) * r ** N
    for l, a, b, c in W["prods"]: s += abs(c) * (a + b) ** N
    return s


def series_zero(N):
    """exact Taylor coefficients (degree < N) of g about t = 0"""
    def wser(l, r):   # w_l(r t) = sum_k (-1)^k (r t / 2)^(2k+l) / (k! (k+l+1)!)
        co = [Fr(0)] * N; k = 0
        while 2 * k + l < N:
            co[2 * k + l] = Fr((-1) ** k) * (r / 2) ** (2 * k + l) / (factorial(k) * factorial(k + l + 1)); k += 1
        return co
    g = [Fr(0)] * N; g[0] += W["c1"]
    k = 0
    while 2 * k + 2 < N:   # J_2(t)
        g[2 * k + 2] += W["cJ"] * Fr((-1) ** k, 2 ** (2 * k + 2) * factorial(k) * factorial(k + 2)); k += 1
    for r, c in W["oms"]:
        for m, v in enumerate(wser(0, r)): g[m] += c * v
    cache = {}
    for l, a, b, c in W["prods"]:
        for r in (a, b):
            if (l, r) not in cache: cache[(l, r)] = wser(l, r)
        pa, pb = cache[(l, a)], cache[(l, b)]
        for i in range(N):
            if pa[i]:
                for j in range(N - i):
                    if pb[j]: g[i + j] += c * pa[i] * pb[j]
    return [A(v) for v in g]


def jvals(x, top):
    """arb enclosures of J_0..J_top(x), x > 0: two orders directly, then downward three-term recurrence"""
    J = [None] * (top + 1)
    J[top] = x.bessel_j(top); J[top - 1] = x.bessel_j(top - 1)
    for nu in range(top - 1, 0, -1): J[nu - 1] = (2 * nu) / x * J[nu] - J[nu + 1]
    return J


def jget(J, k):
    return J[k] if k >= 0 else (J[-k] if (-k) % 2 == 0 else -J[-k])


def wl_series(l, x, J, N):
    """Taylor coefficients in s of w_l(x + s) = 2 J_{l+1}(x+s)/(x+s), degree < N"""
    D = W["D"]; nu = l + 1
    y = [sum((D[m][k] * jget(J, nu - m + 2 * k) for k in range(m + 1)), arb(0)) for m in range(N)]
    w = []
    for m in range(N):
        w.append((2 * y[m] - (w[m - 1] if m else 0)) / x)
    return w


def series_at(t0, N):
    """arb Taylor coefficients (degree < N) of g - c1 about t0 > 0, in s = t - t0"""
    ta = A(t0); D = W["D"]
    g = [arb(0)] * N
    J = jvals(ta, N + 3)
    cJ = A(W["cJ"])
    for m in range(N):
        g[m] += cJ * sum((D[m][k] * jget(J, 2 - m + 2 * k) for k in range(m + 1)), arb(0))
    for r, c in W["oms"]:
        ra = A(r); x = ra * ta; Jx = jvals(x, N + 2)
        ws = wl_series(0, x, Jx, N); ca = A(c); rp = arb(1)
        for m in range(N):
            g[m] += ca * rp * ws[m]; rp *= ra
    WS = {}
    for r, lm in W["rad"].items():
        ra = A(r); x = ra * ta; Jx = jvals(x, lm + N + 2)
        for l in range(lm + 1):
            ws = wl_series(l, x, Jx, N); rp = arb(1)
            for m in range(N): ws[m] *= rp; rp *= ra
            WS[(l, r)] = ws
    for l, a, b, c in W["prods"]:
        pa, pb = WS[(l, a)], WS[(l, b)]; ca = A(c)
        for i in range(N):
            for j in range(N - i): g[i + j] += ca * pa[i] * pb[j]
    g[0] += A(W["c1"])
    return g


def shift(p, u):
    """coefficients of p(u + s) in s (arb)"""
    q = list(p); n = len(q)
    for i in range(n - 1):
        for j in range(n - 2, i - 1, -1): q[j] += u * q[j + 1]
    return q


def poly_lb(p, u, e, rem):
    q = shift(p, A(u)); ea = A(e)
    Q = lambda s: q[0] + q[1] * s + q[2] * s * s
    if q[2] > 0:                       # convex quadratic part: minimum at the clamped vertex
        sv = -q[1] / (2 * q[2])
        if sv >= ea: base = [Q(ea)]
        elif sv <= -ea: base = [Q(-ea)]
        else: base = [q[0] - q[1] * q[1] / (4 * q[2])]
    elif q[2] < 0:                     # concave: minimum at an end point
        base = [Q(ea), Q(-ea)]
    else:
        base = [q[0] - abs(q[1]) * ea - abs(q[2]) * ea * ea]
    tail = arb(0); ep = ea * ea
    for m in range(3, len(q)):
        ep = ep * ea; tail += abs(q[m]) * ep
    return [x - tail - rem for x in base], q[0]


def cover_poly(p, lo, hi, rem):
    """prove p(s) - rem > -eta on [lo, hi] by bisection; returns (ok, boxes, approx min of p)"""
    stack = [(Fr(lo), Fr(hi))]; boxes = 0; pmin = None; fl = W["fl"]
    while stack:
        a, b = stack.pop(); u = (a + b) / 2; e = (b - a) / 2; boxes += 1
        lb, v = poly_lb(p, u, e, rem)
        for z in range(33):   # report only (floats): sample the polynomial in the box
            sz = float(a) + (float(b) - float(a)) * z / 32
            fv = sum(float(c.mid()) * sz ** m for m, c in enumerate(p))
            if pmin is None or fv < pmin[0]: pmin = (fv, sz)
        if all(x > fl for x in lb): continue
        if e < Fr(1, 2 ** 30): return False, boxes, pmin
        stack += [(a, u), (u, b)]
    return True, boxes, pmin


def w_piece(seg):
    a, b = Fr(seg[0]), Fr(seg[1])
    if a == 0:
        N = N_ZERO; p = series_zero(N)
        rem = A(mtot(N) * b ** N / factorial(N))
        ok, boxes, pm = cover_poly(p, 0, b, rem)
        return (ok, (seg[0], seg[1]), boxes, pm[0], pm[1])
    return piece_mid(a, b, 0)


def piece_mid(a, b, depth):
    t0 = (a + b) / 2; h = (b - a) / 2; N = N_MID
    p = series_at(t0, N)
    rem = A(mtot(N) * h ** N / factorial(N))
    ok, boxes, pm = cover_poly(p, -h, h, rem)
    if ok: return (True, (str(a), str(b)), boxes, pm[0], pm[1] + float(t0))
    if depth >= 6: return (False, (str(a), str(b)), boxes, pm[0], pm[1] + float(t0))
    r1 = piece_mid(a, t0, depth + 1); r2 = piece_mid(t0, b, depth + 1)
    ok = r1[0] and r2[0]
    best = r1 if r1[3] <= r2[3] else r2
    return (ok, (str(a), str(b)), r1[2] + r2[2] + boxes, best[3], best[4])


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--rho-pad=")]
    for x in sys.argv[1:]:
        if x.startswith("--rho-pad="): RHO_PAD = Fr(x.split("=", 1)[1])
    if len(args) != 1 or RHO_PAD < 0: print(__doc__); sys.exit(2)
    if RHO_PAD: print("rho_b enlarged by the relative factor 1 + %s" % RHO_PAD)
    main(args[0])
