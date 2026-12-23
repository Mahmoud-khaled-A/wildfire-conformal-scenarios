"""81-node (9x9) version of the main learning comparison. Usage: python3 experiment81.py OUT.json seeds..."""
import json, sys, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from wf import Grid, solve_shared, soft_outcome
from experiment2 import contexts, conformal_q
DELTA_WIND, DELAY, H, T, A, K = 0.4, 12.0, 36.0, [10, 15, 20], [3, 3, 3], 4
ANG = [k * np.pi / 2 for k in range(K)]
N_TR, N_CAL, N_TE = 2000, 1000, 200
POLS = ["robust", "prob_only", "point", "conf_0.05", "conf_0.1", "oracle"]
def run(seed):
    g = Grid(9, seed=seed); cs = [g.scenario_times(t, DELTA_WIND) for t in ANG]
    rng = np.random.default_rng(777 + seed)
    Xtr, ytr = contexts(rng, N_TR, 0.6); Xca, yca = contexts(rng, N_CAL, 0.6); Xte, yte = contexts(rng, N_TE, 0.6)
    clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    Pca, Pte = clf.predict_proba(Xca), clf.predict_proba(Xte)
    sc = 1 - Pca[np.arange(N_CAL), yca]
    q = {p: conformal_q(sc, float(p[5:])) for p in POLS if p.startswith("conf_")}
    cache, times = {}, []
    def plan(S, w):
        w = np.asarray(w, float); w = np.round(4 * w / w.sum()) / 4
        if w.sum() == 0: w = np.ones(len(S))
        key = (tuple(S), tuple(w))
        if key not in cache:
            t0 = time.time(); cache[key] = solve_shared(g, [cs[s] for s in S], w / w.sum(), T, A, DELAY, H, time_limit=300); times.append((len(S), time.time() - t0))
        return cache[key]
    res = {p: {"burn": [], "viol": [], "size": []} for p in POLS}
    for i in range(N_TE):
        pr, ys = Pte[i], int(yte[i])
        for p in POLS:
            if p == "robust": S, w = list(range(K)), np.ones(K)
            elif p == "prob_only": S, w = list(range(K)), pr + 1e-9
            elif p == "point": S, w = [int(np.argmax(pr))], [1.0]
            elif p == "oracle": S, w = [ys], [1.0]
            else:
                S = [k for k in range(K) if 1 - pr[k] <= q[p]] or [int(np.argmax(pr))]; w = pr[S] + 1e-9
            b, late = soft_outcome(g, cs[ys], plan(S, w), DELAY, H)
            res[p]["burn"].append(b); res[p]["viol"].append(int(len(late) > 0)); res[p]["size"].append(len(S))
    return {"seed": seed, "acc": float(clf.score(Xte, yte)), "times": times, "res": res}
if __name__ == "__main__":
    allr = []
    for s in [int(x) for x in sys.argv[2:]]:
        t0 = time.time(); allr.append(run(s)); print("seed", s, "%.0fs" % (time.time() - t0), "solves", len(allr[-1]["times"]), flush=True)
        json.dump(allr, open(sys.argv[1], "w"))
