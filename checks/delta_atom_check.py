"""Structural check: delta must enter every constraint exactly as an atom of the spectral measure at t = 0
(phi(d) = delta + int Om(td) dmu = int Om(td) d(delta*point_0 + mu)).  So for every constraint (and every PSD entry)
coef(delta) == sum_basis coef(basis) * basis(0), with one(0)=1, Om(0)=1, w_0(0)=1, w_l(0)=0 (l>=1), J_2(0)=0.
Review script, AI Assistant."""
import sys
from fractions import Fraction as Fr
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..')); import build4 as BE
BE.DIM = 4
Sy = BE.System(['1/5', '2/5', '3/5', '4/5', '1'], L=16, K=12, SOS=[], SOSD=8); C = Sy.build()
def at0(b): return {'one': 1, 'om': 1, 'J2': 0}.get(b[0], 1 if (b[0] == 'ww' and b[1] == 0) else 0)
bad = 0; n = 0
for c in C:
    ents = c[1].values() if c[0] == 'psd' else [(c[1], c[2], c[3])]
    for t, mu, k0 in ents:
        n += 1
        if t.get(('dl',), 0) != sum(x * at0(b) for b, x in mu.items()): bad += 1; print("mismatch", c[4])
print("checked %d constraint rows/entries, %d mismatches" % (n, bad))
