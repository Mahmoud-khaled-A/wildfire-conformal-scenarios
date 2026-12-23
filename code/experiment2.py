"""Learning experiments for the contextual wildfire paper (all configurations share one solve cache per grid).

Usage: python3 experiment2.py OUT.json seed [seed ...]
"""
import json, sys, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from wf import Grid, solve_shared, soft_outcome, check

DELTA_WIND, DELAY, H = 0.4, 12.0, 28.0
T, A = [10, 15], [3, 3]
K = 4
ANG = [k * np.pi / 2 for k in range(K)]
N_CAL, N_TE = 1000, 300


def contexts(rng, m, sigma):
    y = rng.integers(0, K, m)
    true_ang = y * np.pi / 2 + rng.uniform(-np.pi / 4, np.pi / 4, m)
    fc = true_ang + rng.normal(0, sigma, m)
    speed = rng.uniform(5, 40, m)
    moist = rng.uniform(0.05, 0.3, m)
    return np.c_[np.cos(fc), np.sin(fc), speed / 40, moist], y


def make_model(name, seed):
    if name == "logreg":
        return LogisticRegression(max_iter=2000)
    if name == "boosting":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=seed)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=1500, random_state=seed)
    raise ValueError(name)


def conformal_q(scores, alpha):
    n = len(scores)
    lev = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return np.quantile(scores, lev, method="higher")


# (name, model, sigma_fit, sigma_test, n_train, policies)
CONFIGS = [
    ("main", "logreg", 0.6, 0.6, 2000,
     ["robust", "prob_only", "point", "conf_0.02", "conf_0.05", "conf_0.1", "conf_0.2",
      "mond_0.05", "mond_0.1", "naive_0.05", "naive_0.1", "oracle"]),
    ("boosting", "boosting", 0.6, 0.6, 2000, ["prob_only", "point", "conf_0.05", "conf_0.1", "naive_0.05", "naive_0.1"]),
    ("mlp", "mlp", 0.6, 0.6, 2000, ["prob_only", "point", "conf_0.05", "conf_0.1", "naive_0.05", "naive_0.1"]),
    ("sigma0.3", "logreg", 0.3, 0.3, 2000, ["robust", "prob_only", "point", "conf_0.05", "conf_0.1", "oracle"]),
    ("sigma0.9", "logreg", 0.9, 0.9, 2000, ["robust", "prob_only", "point", "conf_0.05", "conf_0.1", "oracle"]),
    ("n50", "logreg", 0.6, 0.6, 50, ["point", "conf_0.05", "conf_0.1"]),
    ("n200", "logreg", 0.6, 0.6, 200, ["point", "conf_0.05", "conf_0.1"]),
    ("n500", "logreg", 0.6, 0.6, 500, ["point", "conf_0.05", "conf_0.1"]),
    ("shift", "logreg", 0.6, 0.9, 2000, ["point", "conf_0.05", "conf_0.1", "oracle", "robust"]),
]


def run(seed):
    g = Grid(7, seed=seed)
    cs = [g.scenario_times(t, DELTA_WIND) for t in ANG]
    cache = {}
    stats = {"solves": 0, "solve_time": 0.0}

    def plan(S, w):
        w = np.asarray(w, float)
        w = np.round(w / w.sum(), 1)
        if w.sum() == 0:
            w = np.ones(len(S))
        key = (tuple(S), tuple(w))
        if key not in cache:
            t0 = time.time()
            cache[key] = solve_shared(g, [cs[s] for s in S], np.array(w) / sum(w), T, A, DELAY, H)
            stats["solves"] += 1; stats["solve_time"] += time.time() - t0
        return cache[key]

    out = {}
    for ci, (cname, mname, sfit, stest, ntr, pols) in enumerate(CONFIGS):
        rng = np.random.default_rng(10_000 * seed + ci)
        Xtr, ytr = contexts(rng, ntr, sfit)
        Xca, yca = contexts(rng, N_CAL, sfit)
        Xte, yte = contexts(rng, N_TE, stest)
        clf = make_model(mname, seed).fit(Xtr, ytr)
        Pca, Pte = clf.predict_proba(Xca), clf.predict_proba(Xte)
        sc = 1 - Pca[np.arange(N_CAL), yca]
        q = {}
        for p in pols:
            if p.startswith("conf_"):
                q[p] = conformal_q(sc, float(p[5:]))
            if p.startswith("mond_"):
                al = float(p[5:])
                q[p] = [conformal_q(sc[yca == k], al) for k in range(K)]
        res = {p: {"burn": [], "viol": [], "size": []} for p in pols}
        for i in range(N_TE):
            pr, ys = Pte[i], int(yte[i])
            for p in pols:
                if p == "robust":
                    S, w = list(range(K)), np.ones(K)
                elif p == "prob_only":
                    S, w = list(range(K)), pr + 1e-9
                elif p == "point":
                    S, w = [int(np.argmax(pr))], [1.0]
                elif p == "oracle":
                    S, w = [ys], [1.0]
                elif p.startswith("conf_"):
                    S = [k for k in range(K) if 1 - pr[k] <= q[p]] or [int(np.argmax(pr))]
                    w = pr[S] + 1e-9
                elif p.startswith("mond_"):
                    S = [k for k in range(K) if 1 - pr[k] <= q[p][k]] or [int(np.argmax(pr))]
                    w = pr[S] + 1e-9
                elif p.startswith("naive_"):
                    al = float(p[6:]); order = np.argsort(-pr); S, cum = [], 0.0
                    for k in order:
                        S.append(int(k)); cum += pr[k]
                        if cum >= 1 - al:
                            break
                    S = sorted(S); w = pr[S] + 1e-9
                sched = plan(S, w)
                b, late = soft_outcome(g, cs[ys], sched, DELAY, H)
                res[p]["burn"].append(b); res[p]["viol"].append(int(len(late) > 0)); res[p]["size"].append(len(S))
        out[cname] = {"acc": float(clf.score(Xte, yte)), "y": yte.tolist(), "res": res}
        print(seed, cname, "acc %.3f" % out[cname]["acc"], "solves", stats["solves"], flush=True)
    for (S, _), sched in list(cache.items())[:20]:
        assert check(g, [cs[s] for s in S], sched, DELAY, H)[1]
    return {"seed": seed, "stats": stats, "configs": out}


if __name__ == "__main__":
    outp = sys.argv[1]
    allres = []
    for s in [int(x) for x in sys.argv[2:]]:
        t0 = time.time()
        allres.append(run(s))
        print("seed", s, "done %.0fs" % (time.time() - t0), flush=True)
        json.dump(allres, open(outp, "w"))
