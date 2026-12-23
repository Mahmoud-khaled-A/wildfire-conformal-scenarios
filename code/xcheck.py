"""Cross-check RP with LBBD vs the arrival-potential MILP. Usage: python3 xcheck.py OUT.json part nparts"""
import json, sys, time, numpy as np
from harris import small
from wf import solve_shared, check, Grid
from lbbd import lbbd
from family2 import region, PATTERNS, DELTAS
part, nparts = int(sys.argv[2]), int(sys.argv[3])
cases = []
for nid in range(80):
    for pat in PATTERNS:
        for d in DELTAS: cases.append(("two", nid, pat, d))
for i in range(8): cases.append(("benchwind", i, None, None))
for sd in range(1, 11): cases.append(("synwind", sd, None, None))
out = []
for ci, case in enumerate(cases):
    if ci % nparts != part: continue
    kind, a, pat, d = case
    if kind == "two":
        g = small("10", a % 8, a // 8); R = region(g, pat)
        cs = [g.base * np.where(R, 1 - d, 1 + d), g.base * np.where(R, 1 + d, 1 - d)]; T, A, D, H = g.T, g.A, g.Delta, g.H
    elif kind == "benchwind":
        g = small("10", a, 0); cs = [g.scenario_times(k * np.pi / 2, 0.4) for k in range(4)]; T, A, D, H = g.T, g.A, g.Delta, g.H
    else:
        g = Grid(7, seed=a); cs = [g.scenario_times(k * np.pi / 2, 0.4) for k in range(4)]; T, A, D, H = [10, 15], [3, 3], 12.0, 28.0
    p = np.ones(len(cs)) / len(cs)
    t0 = time.time(); x = solve_shared(g, cs, p, T, A, D, H); tm = time.time() - t0
    rp = float(np.mean(check(g, cs, x, D, H)[0]))
    f, s, it, tl = lbbd(g, cs, p, T, A, D, H)
    rl = float(np.mean(check(g, cs, s, D, H)[0])) if s is not None else None
    out.append(dict(case=[kind, a, pat, d], S=len(cs), N=g.N, milp=rp, lbbd=rl, lbbd_bound=f, it=it, t_milp=tm, t_lbbd=tl))
    if ci % 40 == 0: print(ci, out[-1], flush=True)
    json.dump(out, open(sys.argv[1], "w"))
