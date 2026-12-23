"""Learning study and gap split on Harris et al.'s 10x10 benchmark instances S0-S7 (rep 0)
with four wind scenarios superimposed on their arc times.  Usage: python3 bench.py OUT.json id [id ...]"""
import json, sys, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from harris import small
from wf import solve_shared, solve_soft, soft_outcome, check
from experiment2 import contexts, conformal_q
K = 4; ANG = [k * np.pi / 2 for k in range(K)]; DW = 0.4
N_TR, N_CAL, N_TE = 2000, 1000, 300
POLS = ["robust", "prob_only", "point", "conf_0.02", "conf_0.05", "conf_0.1", "conf_0.2", "naive_0.05", "oracle"]

def run(i):
    g = small("10", i, 0); cs = [g.scenario_times(t, DW) for t in ANG]
    D, H, T, A = g.Delta, g.H, g.T, g.A
    # gap split
    x = solve_shared(g, cs, np.ones(K) / K, T, A, D, H); RP = np.mean(check(g, cs, x, D, H)[0])
    m, w = [], []
    for s in range(K):
        ww = np.zeros(K); ww[s] = 1
        m.append(check(g, cs, solve_shared(g, cs, ww, T, A, D, H), D, H)[0][s])
        w.append(check(g, [cs[s]], solve_shared(g, [cs[s]], [1.0], T, A, D, H), D, H)[0][0])
    xs, fs, st = solve_soft(g, cs, np.ones(K) / K, T, A, D, H)
    rs = [soft_outcome(g, c, xs, D, H) for c in cs]
    split = dict(RP=RP, WSX=float(np.mean(m)), WS=float(np.mean(w)), RPsoft=float(np.mean([r[0] for r in rs])),
                 soft_unsafe=float(np.mean([len(r[1]) > 0 for r in rs])), N=g.N)
    # learning
    rng = np.random.default_rng(555 + i)
    Xtr, ytr = contexts(rng, N_TR, 0.6); Xca, yca = contexts(rng, N_CAL, 0.6); Xte, yte = contexts(rng, N_TE, 0.6)
    clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    Pca, Pte = clf.predict_proba(Xca), clf.predict_proba(Xte)
    sc = 1 - Pca[np.arange(N_CAL), yca]
    q = {p: conformal_q(sc, float(p[5:])) for p in POLS if p.startswith("conf_")}
    cache = {}
    def plan(S, wv):
        wv = np.asarray(wv, float); wv = np.round(wv / wv.sum(), 1)
        if wv.sum() == 0: wv = np.ones(len(S))
        key = (tuple(S), tuple(wv))
        if key not in cache: cache[key] = solve_shared(g, [cs[s] for s in S], wv / wv.sum(), T, A, D, H)
        return cache[key]
    res = {p: {"burn": [], "viol": [], "size": []} for p in POLS}
    for j in range(N_TE):
        pr, ys = Pte[j], int(yte[j])
        for p in POLS:
            if p == "robust": S, wv = list(range(K)), np.ones(K)
            elif p == "prob_only": S, wv = list(range(K)), pr + 1e-9
            elif p == "point": S, wv = [int(np.argmax(pr))], [1.0]
            elif p == "oracle": S, wv = [ys], [1.0]
            elif p.startswith("conf_"):
                S = [k for k in range(K) if 1 - pr[k] <= q[p]] or [int(np.argmax(pr))]; wv = pr[S] + 1e-9
            else:
                order = np.argsort(-pr); S, cum = [], 0.0
                for k in order:
                    S.append(int(k)); cum += pr[k]
                    if cum >= 0.95: break
                S = sorted(S); wv = pr[S] + 1e-9
            b, late = soft_outcome(g, cs[ys], plan(S, wv), D, H)
            res[p]["burn"].append(b); res[p]["viol"].append(int(len(late) > 0)); res[p]["size"].append(len(S))
    return {"id": i, "split": split, "acc": float(clf.score(Xte, yte)), "solves": len(cache),
            "summary": {p: {k: float(np.mean(v[k])) for k in v} for p, v in res.items()}}

if __name__ == "__main__":
    allr = []
    for i in [int(x) for x in sys.argv[2:]]:
        t0 = time.time(); r = run(i); allr.append(r)
        print(i, "N", r["split"]["N"], r["split"], "solves", r["solves"], "%.0fs" % (time.time() - t0), flush=True)
        for p, v in r["summary"].items(): print("   %-10s burn %.2f viol %.3f size %.2f" % (p, v["burn"], v["viol"], v["size"]), flush=True)
        json.dump(allr, open(sys.argv[1], "w"))
