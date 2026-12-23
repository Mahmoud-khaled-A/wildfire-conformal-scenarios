"""Two-scenario benchmark family: Harris et al. 10x10 networks S0-S7, replications 0-9 (80 networks),
4 spatial patterns x 2 amplitudes.  Scenario 0 multiplies arcs in region R by (1-d) and others by (1+d);
scenario 1 the reverse.  Region by arc midpoint (vertical: x<=5.5, i.e. an end with x<=5).
Computes RP(0.5), WS_X, WS, and the exact C(p) via the supported outcome points (dichotomic search).
Usage: python3 family2.py OUT.json id [id ...]   (id = network index 0..79)"""
import json, sys, time
import numpy as np
from harris import small
from wf import solve_shared, check

PATTERNS = ["vertical", "horizontal", "diagonal", "checkerboard"]
DELTAS = [0.1, 0.2]

def region(g, pat):
    mx = np.array([(g.nodes[a[0]][0] + g.nodes[a[1]][0]) / 2 for a in g.arcs])
    my = np.array([(g.nodes[a[0]][1] + g.nodes[a[1]][1]) / 2 for a in g.arcs])
    if pat == "vertical": return mx <= 5.5
    if pat == "horizontal": return my <= 5.5
    if pat == "diagonal": return mx + my <= 10.5
    return ((np.floor(mx / 2) + np.floor(my / 2)) % 2) == 0

def outcomes(g, cs, w, tie=0.0):
    x = solve_shared(g, cs, w, g.T, g.A, g.Delta, g.H, tie=tie)
    B, ok = check(g, cs, x, g.Delta, g.H); assert ok
    return tuple(B), x

def supported(g, cs):
    eps = 1e-3
    a, _ = outcomes(g, cs, [1.0, eps]); b, _ = outcomes(g, cs, [eps, 1.0])
    pts = {a, b}; stack = [(a, b)] if a != b else []
    while stack:
        p, q = stack.pop()
        w0, w1 = p[1] - q[1], q[0] - p[0]
        if w0 <= 0 or w1 <= 0: continue
        c, _ = outcomes(g, cs, [w0 / (w0 + w1), w1 / (w0 + w1)])
        if w0 * c[0] + w1 * c[1] < w0 * p[0] + w1 * p[1] - 1e-6:
            pts.add(c); stack += [(p, c), (c, q)]
    return sorted(pts), a[0], b[1]

def run(nid):
    i, rep = nid % 8, nid // 8
    g = small("10", i, rep)
    out = []
    for pat in PATTERNS:
        R = region(g, pat)
        for d in DELTAS:
            cs = [g.base * np.where(R, 1 - d, 1 + d), g.base * np.where(R, 1 + d, 1 - d)]
            (B, _) = outcomes(g, cs, [0.5, 0.5], tie=1e-4)
            RP = float(np.mean(B))
            ws = [check(g, [cs[s]], solve_shared(g, [cs[s]], [1.0], g.T, g.A, g.Delta, g.H), g.Delta, g.H)[0][0] for s in range(2)]
            pts, m0, m1 = supported(g, cs)
            WSX = (m0 + m1) / 2
            # exact C(p) = min_k p(B0k-m0)+(1-p)(B1k-m1); max over breakpoints
            lines = [(b0 - m0, b1 - m1) for b0, b1 in pts]
            cand = [0.0, 1.0]
            for u in range(len(lines)):
                for v in range(u + 1, len(lines)):
                    (a0, a1), (b0, b1) = lines[u], lines[v]
                    den = (a0 - a1) - (b0 - b1)
                    if abs(den) > 1e-12:
                        pp = (b1 - a1) / den
                        if 0 < pp < 1: cand.append(pp)
            Cf = lambda p: min(p * l0 + (1 - p) * l1 for l0, l1 in lines)
            pmax = max(cand, key=Cf)
            out.append(dict(net=i, rep=rep, N=g.N, pattern=pat, delta=d, RP=RP, WSX=WSX, WS=float(np.mean(ws)),
                            C=RP - WSX, F=WSX - float(np.mean(ws)), C05=Cf(0.5), Cmax=Cf(pmax), pmax=pmax, frontier=pts))
    return out

if __name__ == "__main__":
    allr = []
    for nid in [int(x) for x in sys.argv[2:]]:
        t0 = time.time(); allr += run(nid)
        print(nid, "%.0fs" % (time.time() - t0), [(r["pattern"][:2], r["delta"], r["C"], r["F"]) for r in allr[-8:]], flush=True)
        json.dump(allr, open(sys.argv[1], "w"))
