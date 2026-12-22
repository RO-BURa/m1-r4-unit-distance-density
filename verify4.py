#!/usr/bin/env python3
"""verify4.py CERT.json -- exact verification of a Lagrangian certificate for the single-anchored relaxation in R^4
(constraint system build4.System).  Prepared with an AI Assistant; not reviewed by mathematicians.

Every constraint of the system holds for the normalised quantities of any measurable unit-distance-avoiding set in R^4
of density delta > 0 (see build4.py).  With multipliers y_eq (free), y_le >= 0, Z >= 0 (PSD, checked exactly):
    C0 + sum_v G_v x_v + int g dmu <= 0,
hence  delta <= ( -C0 + sum_{v != delta} |G_v| B_v + eta ) / G_delta   if g(t) >= -eta for all t > 0
(mu >= 0 has mass 1 - delta <= 1) and |x_v| <= B_v.  Bounds: |phi| <= 1, |M_l[ij]| <= 1, 0 <= s <= 1, |e_b| <= rho_b.

Kernel g(t) = c_1 + c_J J_2(t) + sum c_q Om(t sqrt q) + sum c w_l(a t) w_l(b t),  Om = w_0,  w_l(x) = 2 J_{l+1}(x)/x.
Checked by a covering of [0, T] (value and derivative at the midpoint in ball arithmetic, |g''| bounded on [a, oo)),
and for t >= T by an explicit decay bound.  Facts used (n = 4, nu >= 0, x > 0):
  (i)  |w_l^(m)(x)| <= 1 and |J_nu^(m)(x)| <= 1 for all m (integral representations
       w_l(x) = i^-l E_u[e^{i x u_1} P_l(u_1)] over the unit sphere S^3, and J_nu(x) = (1/pi) int_0^pi cos(x sin th - nu th) dth
       for integer nu);
  (ii) Landau's bound |J_nu(x)| <= c x^(-1/3), c = 0.7857468704... (L. Landau, J. London Math. Soc. 61 (2000) 197-215);
       we use c = 0.786.  With J_nu' = (J_{nu-1} - J_{nu+1})/2 and J_nu'' = (J_{nu-2} - 2 J_nu + J_{nu+2})/4 (J_{-k} = (-1)^k J_k)
       the same bound holds for |J_nu'|, |J_nu''|; and for f = J_nu(x)/x:
       |f| <= c x^(-4/3), |f'| <= c x^(-1/3) (1/x + 1/x^2), |f''| <= c x^(-1/3) (1/x + 2/x^2 + 2/x^3).
"""
import sys, os, json, math, time
from fractions import Fraction as Fr
from multiprocessing import Pool
from flint import arb, ctx
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import build4 as BE
ctx.prec = 200; T0 = time.time()
LANDAU = 0.786


def need(c, m):
    if not c: raise SystemExit("FAILED: " + m)


def psd_exact(rows):
    """exact LDL^T test of positive semidefiniteness for a symmetric rational matrix"""
    h = len(rows); a = [list(r) for r in rows]
    for k in range(h):
        p = a[k][k]
        if p < 0: return False
        if p == 0:
            if any(a[k][j] for j in range(k + 1, h)): return False
            continue
        for i in range(k + 1, h):
            z = a[i][k] / p
            if z:
                for j in range(k + 1, h): a[i][j] -= z * a[k][j]
    return True


def env(m, x):
    """upper bound for |w_l^(m)(x)| (any l >= 0), x > 0 float; also valid for |Om^(m)|"""
    if x <= 0: return 1.0
    c = LANDAU * x ** (-1 / 3)
    e = [2 * c / x, 2 * c * (1 / x + 1 / x ** 2), 2 * c * (1 / x + 2 / x ** 2 + 2 / x ** 3)][m]
    return min(1.0, e * (1 + 1e-9))


def envJ(x):
    return 1.0 if x <= 0 else min(1.0, LANDAU * x ** (-1 / 3) * (1 + 1e-9))


def main(path):
    doc = json.load(open(path)); S = int(doc["scale"])
    need(doc.get("format") == "m1r4-lagrange-v1", "format")
    R = doc["R"]; K = doc["K"]; L = doc["L"]
    BE.DIM = 4
    Sys = BE.System(R, L=L, K=K, SOS=doc["SOS"], SOSD=doc["D"], dgrid=Fr(doc["DGRID"]), bridge0=doc["BR0"] == "1")
    C = Sys.build()
    print("system: %d constraints, %d radii, %d point evaluations, L = %d, K = %d, SOS %s (D = %d) (%.0fs)"
          % (len(C), len(R), Sys.npoint, L, K, ",".join(doc["SOS"]) or "-", doc["D"], time.time() - T0), flush=True)
    # (1) band bounds: rho_b(c) >= min(1, 1/((lo+1) sqrt(1-c^2)))
    for (i, j, c) in Sys.points:
        rb = BE.rho_exact(c, Sys.bands)
        for b, (lo, hi) in enumerate(Sys.bands):
            need(rb[b] >= 1 or rb[b] * rb[b] * (lo + 1) ** 2 * (1 - c * c) >= 1, "band bound")
    print("band bounds checked", flush=True)
    # (2) multipliers
    yeq = {int(k): Fr(int(v), S) for k, v in doc["eq"].items()}
    yle = {}
    for k, v in doc["le"].items():
        need(int(v) >= 0, "le multiplier must be >= 0"); yle[int(k)] = Fr(int(v), S)
    Zs = {}
    for k, M in doc["psd"].items():
        need(C[int(k)][0] == 'psd', "psd index")
        Z = [[Fr(int(v), S) for v in r] for r in M]
        need(len(Z) == C[int(k)][2], "psd size")
        need(all(Z[a][b] == Z[b][a] for a in range(len(Z)) for b in range(len(Z))), "Z symmetric")
        need(psd_exact(Z), "Z not PSD (constraint %s)" % k); Zs[int(k)] = Z
    for k in yeq: need(C[k][0] == 'eq', "eq index")
    for k in yle: need(C[k][0] == 'le', "le index")
    print("multipliers: %d eq, %d le, %d psd (all PSD, exact) (%.0fs)" % (len(yeq), len(yle), len(Zs), time.time() - T0), flush=True)
    G = {}; g = {}; C0 = Fr(0)
    def acc(t, mu, k0, w):
        nonlocal C0
        for v, c in t.items(): BE.addto(G, v, w * c)
        for b, c in mu.items(): BE.addto(g, b, w * c)
        C0 += w * k0
    for ci, c in enumerate(C):
        if c[0] == 'eq' and ci in yeq: acc(c[1], c[2], c[3], yeq[ci])
        elif c[0] == 'le' and ci in yle: acc(c[1], c[2], c[3], yle[ci])
        elif c[0] == 'psd' and ci in Zs:
            Z = Zs[ci]
            for (a, b), (t, mu, k0) in c[1].items():
                if Z[a][b]: acc(t, mu, k0, -Z[a][b])
    Gd = G.pop(('dl',), Fr(0)); need(Gd > 0, "coefficient of delta must be positive")
    rho_of = {k: BE.rho_exact(c, Sys.bands) for k, (i, j, c) in enumerate(Sys.points)}
    resid = Fr(0)
    for v, c in G.items():
        resid += abs(c) * (rho_of[v[1]][v[2]] if v[0] == 'e' else 1)
    eta = Fr(int(doc["eta"]), S); need(eta >= 0, "eta")
    c_one = g.pop(('one',), Fr(0)); c_J = g.pop(('J2',), Fr(0))
    need(all(b[0] in ('om', 'ww') for b in g), "unknown kernel basis")
    oms = [(b[1], c) for b, c in g.items() if b[0] == 'om' and c]
    prods = [(b[1], b[2], b[3], c) for b, c in g.items() if b[0] == 'ww' and c]
    print("identity: G_delta = %.12f, C0 = %.10f, residual bound %.3e;  kernel: %d Om terms, %d products, const %.6e, J2 %.3e"
          % (float(Gd), float(C0), float(resid), len(oms), len(prods), float(c_one), float(c_J)), flush=True)
    floor_inf = float(c_one + eta)
    need(floor_inf > 0, "need const + eta > 0")
    sl = [(abs(float(c)) * (1 + 1e-12), math.sqrt(float(q)) * (1 - 1e-12)) for q, c in oms]
    pl = [(abs(float(c)) * (1 + 1e-12), float(a) * (1 - 1e-12), float(b) * (1 - 1e-12)) for l, a, b, c in prods]
    cJ = abs(float(c_J)) * (1 + 1e-12)
    def tailbound(T):
        return (cJ * envJ(T) + sum(c * env(0, d * T) for c, d in sl) + sum(c * env(0, a * T) * env(0, b * T) for c, a, b in pl)) * (1 + 1e-9)
    T = 64.0
    while tailbound(T) >= floor_inf: T *= 1.25
    print("  tail: for t >= %.1f, |g - c_1| <= %.3e < c_1 + eta = %.3e" % (T, tailbound(T), floor_inf), flush=True)
    payload = dict(oms=[(str(q), str(c)) for q, c in oms], prods=[(l, str(a), str(b), str(c)) for l, a, b, c in prods],
                   cJ=str(c_J), c1=str(c_one), eta=str(eta))
    nproc = max(1, min(int(os.environ.get("NPROC", "4")), os.cpu_count() or 1)); NS = nproc * 8
    T = Fr(math.ceil(T)); cuts = [T * k / NS for k in range(NS + 1)]
    with Pool(nproc, initializer=_init, initargs=(payload,)) as pool:
        res = pool.map(_cover, [(cuts[k], cuts[k + 1]) for k in range(NS)], chunksize=1)
    for r in res: need(r[0] != "FAIL", "kernel inequality cannot be verified near t=%.6f (value %s)" % (r[1], r[2]) if r[0] == "FAIL" else "")
    vmin, tmin = min((r[1], r[2]) for r in res)
    print("  kernel g(t) >= -eta verified on [0, %.1f] (exact rational interval ends), %d evaluations (min of g about %.9f at t = %.4f) (%.0fs)"
          % (float(T), sum(r[0] for r in res), vmin, tmin, time.time() - T0), flush=True)
    B = (-C0 + resid + eta) / Gd
    Bd = Fr(math.ceil(float(B) * 10 ** 9 + 1), 10 ** 9); need(Bd > B, "rounding")
    print("RESULT: every measurable set in R^4 avoiding unit distances has upper density <= %.9f   (verified; %.0fs)" % (float(Bd), time.time() - T0))
    k = math.ceil(1 / Bd) if (1 / Bd).denominator != 1 else int(1 / Bd)
    print("        1/%.9f = %.4f, so the measurable chromatic number of R^4 is at least %d." % (float(Bd), float(1 / Bd), k))


# ---------------------------------------------------------------- kernel covering (worker)
W = {}


def _ar(q):
    q = Fr(q); return arb(q.numerator) / arb(q.denominator)


def _init(p):
    ctx.prec = 128
    W["om"] = [(_ar(c), _ar(q).sqrt(), abs(float(Fr(c))), math.sqrt(float(Fr(q)))) for q, c in p["oms"]]
    radii = {}
    for l, a, b, c in p["prods"]:
        for r in (a, b): radii[r] = max(radii.get(r, 0), l)
    W["radii"] = [(_ar(r), float(Fr(r)), Lm) for r, Lm in sorted(radii.items(), key=lambda z: Fr(z[0]))]
    idx = {r: k for k, r in enumerate(sorted(radii, key=Fr))}
    W["p"] = [(l, idx[a], idx[b], _ar(c), float(Fr(a)), float(Fr(b)), abs(float(Fr(c))) * (1 + 1e-12)) for l, a, b, c in p["prods"]]
    W["cJ"] = _ar(p["cJ"]); W["cJf"] = abs(float(Fr(p["cJ"]))) * (1 + 1e-12)
    W["floor"] = -_ar(p["eta"]) - _ar(p["c1"])   # need  g - c1 > -eta - c1
    W["M2"] = {}


def _Jall(x, top):
    """enclosures of J_0 .. J_top(x) (x > 0 an arb) by downward recurrence from two directly computed orders"""
    J = [None] * (top + 1)
    J[top] = x.bessel_j(top); J[top - 1] = x.bessel_j(top - 1)
    for nu in range(top - 1, 0, -1): J[nu - 1] = 2 * nu / x * J[nu] - J[nu + 1]
    return J


def _gd(ta):
    """value and derivative of g - c_1 at the point ta (an arb; ball arithmetic)"""
    J = _Jall(ta, 3)
    v = W["cJ"] * J[2]; dv = W["cJ"] * (J[1] - 2 * J[2] / ta)
    for c, s, _, _ in W["om"]:
        x = s * ta; Jx = _Jall(x, 2)
        v += c * 2 * Jx[1] / x; dv += c * s * (-2 * Jx[2] / x)
    WV = []; WD = []
    for ra, _, Lm in W["radii"]:
        x = ra * ta; Jx = _Jall(x, Lm + 2)
        WV.append([2 * Jx[l + 1] / x for l in range(Lm + 1)])
        WD.append([ra * (2 * l * Jx[l + 1] / (x * x) - 2 * Jx[l + 2] / x) for l in range(Lm + 1)])
    for l, i, j, c, *_ in W["p"]:
        v += c * WV[i][l] * WV[j][l]; dv += c * (WD[i][l] * WV[j][l] + WV[i][l] * WD[j][l])
    return v, dv


def _M2(a):
    key = 0.0 if a < 1 / 64 else 2.0 ** math.floor(math.log2(a))
    if key in W["M2"]: return W["M2"][key]
    m = W["cJf"] * (1.0 if key == 0 else min(1.0, LANDAU * key ** (-1 / 3) * 1.000001))
    for _, _, cf, d in W["om"]: m += cf * d * d * env(2, d * key)
    for l, i, j, _, a_, b_, cf in W["p"]:
        x, y = a_ * key, b_ * key
        m += cf * (a_ * a_ * env(2, x) * env(0, y) + 2 * a_ * b_ * env(1, x) * env(1, y) + b_ * b_ * env(0, x) * env(2, y))
    m *= (1 + 1e-9); W["M2"][key] = m; return m


def _cover(seg):
    """certify g - c_1 > -eta - c_1 on [a, end].  Interval ends are exact rationals (dyadic), so consecutive intervals
    [a, a + w] share their endpoints exactly; the midpoint is converted to a ball containing it."""
    a, end = Fr(seg[0]), Fr(seg[1]); wdt = Fr(1, 1024); nev = 0; vmin = None; tmin = None; fl = W["floor"]
    while a < end:
        M2 = _M2(float(a))
        while True:
            w = min(wdt, end - a)
            if a == 0:   # first interval [0, w]: Taylor expansion about t = w, covering [0, w]
                c = w; h = _ar(w)
            else:
                c = a + w / 2; h = _ar(w) / 2
            v, dv = _gd(_ar(c)); nev += 1
            lb = v - abs(dv) * h - arb(M2) * h * h / 2
            if lb > fl: break
            wdt = w / 2
            if wdt < Fr(1, 2 ** 34): return ("FAIL", float(c), str(v))   # reported by the main process
        fv = float(v.mid())
        if vmin is None or fv < vmin: vmin, tmin = fv, float(c)
        a += w; wdt = min(w * 3 / 2, Fr(1, 4))
    return nev, vmin, tmin


if __name__ == "__main__": main(sys.argv[1])
