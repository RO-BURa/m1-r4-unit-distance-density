#!/usr/bin/env python3
"""mkcert4.py MULT.pkl OUT.json [ETA] -- round the multipliers of search4.py to an exact certificate (integers / scale),
shifting each Z by a multiple of the identity until it is exactly PSD.  Written with AI Assistant."""
import sys, os, pickle, json, numpy as np
from fractions import Fraction as Fr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from verify4 import psd_exact
m = pickle.load(open(sys.argv[1], "rb")); out = sys.argv[2]; eta = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-6
S = 10 ** 15
eq = {}
for ci, y in m["eq"]: eq[ci] = eq.get(ci, 0) + y
eqo = {str(ci): int(round(y * S)) for ci, y in eq.items() if round(y * S)}
le = {}
for ci, sg, y in m["le"]: le[ci] = le.get(ci, 0) + y
leo = {str(ci): max(0, int(round(y * S))) for ci, y in le.items()}
leo = {k: v for k, v in leo.items() if v}
def rat(Z):
    Z = (Z + Z.T) / 2; n = len(Z); lam = np.linalg.eigvalsh(Z).min(); sh = max(0.0, -lam) + 1e-13
    while True:
        Zq = [[int(round((Z[a, b] + (sh if a == b else 0)) * S)) for b in range(n)] for a in range(n)]
        Zq = [[Zq[min(a, b)][max(a, b)] for b in range(n)] for a in range(n)]
        if psd_exact([[Fr(v, S) for v in r] for r in Zq]): return Zq
        sh *= 4
psd = {str(ci): rat(Z) for ci, Z in m["psd"]}
doc = dict(format="m1r4-lagrange-v1", scale=S, R=m["R"], K=m["K"], L=m["L"], SOS=m["SOS"], D=m["D"], DGRID=m["DGRID"], BR0=m["BR0"],
           eta=int(eta * S), eq=eqo, le=leo, psd=psd)
import build4 as BE
BE.DIM = 4
Sys = BE.System(m["R"], L=m["L"], K=m["K"], SOS=m["SOS"], SOSD=m["D"], dgrid=Fr(m["DGRID"]), bridge0=m["BR0"] == "1"); C = Sys.build()
used = set(int(k) for k in list(eqo) + list(leo) + list(psd))
doc["points"] = [[i, j, str(c)] for (i, j, c) in Sys.points]   # point evaluation k: (radius index i, j, cosine c)
doc["tags"] = {str(i): [str(x) for x in C[i][4]] for i in sorted(used)}   # descriptive only; the verifier rebuilds C
json.dump(doc, open(out, "w")); print("written", out, len(eqo), len(leo), len(psd))
