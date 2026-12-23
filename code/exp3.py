"""Round-1 review experiments (synthetic 7x7 wind grids; same design as experiment2.py).
A  continuous-truth evaluation, K in {4, 8, 12} scenario directions      (review R1)
B  decision-aware conformal score, lambda chosen on validation            (review R3)
C  20 repeated calibration/test splits per grid                           (review R4)
D  recalibration after a forecast-quality shift                           (review S2)
E  effect of rounding probabilities before optimization                   (review S4)
Usage: python3 exp3.py MODULE OUT.json seed [seed ...]"""
import json, sys, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from wf import Grid, solve_shared, soft_outcome

DW, DELAY, H, T, A = 0.4, 12.0, 28.0, [10, 15], [3, 3]


def gen(rng, m, K, sigma):
    th = rng.uniform(0, 2 * np.pi, m)
    y = np.round(th / (2 * np.pi / K)).astype(int) % K
    fc = th + rng.normal(0, sigma, m)
    X = np.c_[np.cos(fc), np.sin(fc), rng.uniform(5, 40, m) / 40, rng.uniform(0.05, 0.3, m)]
    return X, y, th


def cq(scores, alpha):
    n = len(scores); lev = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return np.quantile(scores, lev, method="higher")


class Planner:
    def __init__(self, g, cs, rounding=True):
        self.g, self.cs, self.cache, self.rounding, self.nsolve = g, cs, {}, rounding, 0

    def __call__(self, S, w):
        w = np.asarray(w, float); w = w / w.sum()
        if self.rounding:
            w = np.round(w, 1)
            if w.sum() == 0: w = np.ones(len(S))
        key = (tuple(S), tuple(np.round(w, 6)))
        if key not in self.cache:
            self.cache[key] = solve_shared(self.g, [self.cs[s] for s in S], w / w.sum(), T, A, DELAY, H)
            self.nsolve += 1
        return self.cache[key]


def evaluate(g, c_true, sched):
    b, late = soft_outcome(g, c_true, sched, DELAY, H)
    return b, int(len(late) > 0)


def conf_set(pr, q):
    K = len(pr); S = [k for k in range(K) if 1 - pr[k] <= q]
    return S or [int(np.argmax(pr))]


def mod_A(seed):
    g = Grid(7, seed=seed); out = {}
    oracle_cache = {}
    for K in [4, 8, 12]:
        ang = [k * 2 * np.pi / K for k in range(K)]
        cs = [g.scenario_times(a, DW) for a in ang]
        rng = np.random.default_rng(31_000 * seed + K)
        Xtr, ytr, _ = gen(rng, 2000, K, 0.6); Xca, yca, _ = gen(rng, 1000, K, 0.6); Xte, yte, thte = gen(rng, 300, K, 0.6)
        clf = LogisticRegression(max_iter=3000).fit(Xtr, ytr)
        Pca, Pte = clf.predict_proba(Xca), clf.predict_proba(Xte)
        sc = 1 - Pca[np.arange(len(yca)), yca]
        q = {a: cq(sc, a) for a in [0.05, 0.1]}
        plan = Planner(g, cs)
        pols = ["robust", "point", "conf_0.05", "conf_0.1"]
        res = {p: {"burn": [], "unsafe": [], "covered": [], "size": [], "burn_disc": [], "unsafe_disc": []} for p in pols + ["oracle_true"]}
        for i in range(300):
            pr, ys, th = Pte[i], int(yte[i]), thte[i]
            c_true = g.scenario_times(th, DW)
            for p in pols:
                if p == "robust": S, w = list(range(K)), np.ones(K)
                elif p == "point": S, w = [int(np.argmax(pr))], [1.0]
                else:
                    S = conf_set(pr, q[float(p[5:])]); w = pr[S] + 1e-9
                x = plan(S, w)
                b, u = evaluate(g, c_true, x); bd, ud = evaluate(g, cs[ys], x)
                r = res[p]; r["burn"].append(b); r["unsafe"].append(u); r["covered"].append(int(ys in S)); r["size"].append(len(S))
                r["burn_disc"].append(bd); r["unsafe_disc"].append(ud)
            key = round(float(th), 9)
            if key not in oracle_cache:
                oracle_cache[key] = solve_shared(g, [c_true], [1.0], T, A, DELAY, H)
            b, u = evaluate(g, c_true, oracle_cache[key])
            res["oracle_true"]["burn"].append(b); res["oracle_true"]["unsafe"].append(u)
        out[K] = {"acc": float(clf.score(Xte, yte)), "solves": plan.nsolve,
                  "summary": {p: {k: float(np.mean(v)) for k, v in r.items() if v} for p, r in res.items()}}
        print(seed, "K", K, "solves", plan.nsolve, {p: (round(v["burn"], 2), round(v["unsafe"], 3)) for p, v in out[K]["summary"].items()}, flush=True)
    return out


def marginal_costs(g, cs, plan):
    K = len(cs)
    xall = plan(list(range(K)), np.ones(K))
    cost = []
    for w in range(K):
        S = [k for k in range(K) if k != w]
        x = plan(S, np.ones(len(S)))
        cost.append(np.mean([soft_outcome(g, cs[k], xall, DELAY, H)[0] - soft_outcome(g, cs[k], x, DELAY, H)[0] for k in S]))
    return np.array(cost)


def mod_B(seed):
    """Decision-aware score s = (1 - p) * (1 + lam * c_w / mean(c)), c_w = burned nodes saved by dropping w."""
    g = Grid(7, seed=seed); K = 4
    cs = [g.scenario_times(k * np.pi / 2, DW) for k in range(K)]
    plan = Planner(g, cs)
    c = marginal_costs(g, cs, plan); cn = c / max(c.mean(), 1e-9)
    rng = np.random.default_rng(41_000 + seed)
    Xtr, ytr, _ = gen(rng, 2000, K, 0.6); Xva, yva, _ = gen(rng, 500, K, 0.6)
    Xca, yca, _ = gen(rng, 1000, K, 0.6); Xte, yte, _ = gen(rng, 300, K, 0.6)
    clf = LogisticRegression(max_iter=3000).fit(Xtr, ytr)
    Pva, Pca, Pte = clf.predict_proba(Xva), clf.predict_proba(Xca), clf.predict_proba(Xte)
    lams = [0.0, 0.5, 1.0, 2.0, 4.0]
    def run(P, Y, lam, qcal, n=None):
        burn, uns, size = [], [], []
        for i in range(len(Y) if n is None else n):
            pr = P[i]; s = (1 - pr) * (1 + lam * cn)
            S = [k for k in range(K) if s[k] <= qcal] or [int(np.argmax(pr))]
            b, u = evaluate(g, cs[int(Y[i])], plan(S, pr[S] + 1e-9))
            burn.append(b); uns.append(u); size.append(len(S))
        return float(np.mean(burn)), float(np.mean(uns)), float(np.mean(size))
    out = {"c": c.tolist(), "val": {}, "test": {}}
    for alpha in [0.05, 0.1]:
        for lam in lams:
            sca = (1 - Pca[np.arange(1000), yca]) * (1 + lam * cn[yca])
            qq = cq(sca, alpha)
            out["val"][f"{alpha}_{lam}"] = run(Pva, yva, lam, qq, n=300)
            out["test"][f"{alpha}_{lam}"] = run(Pte, yte, lam, qq)
        best = min(lams, key=lambda l: out["val"][f"{alpha}_{l}"][0])
        out[f"chosen_{alpha}"] = best
    print(seed, "B c", np.round(c, 2), {k: tuple(round(x, 3) for x in v) for k, v in out["test"].items()}, "chosen", out["chosen_0.05"], out["chosen_0.1"], flush=True)
    return out


def mod_C(seed):
    g = Grid(7, seed=seed); K = 4
    cs = [g.scenario_times(k * np.pi / 2, DW) for k in range(K)]
    plan = Planner(g, cs)
    rng = np.random.default_rng(51_000 + seed)
    Xtr, ytr, _ = gen(rng, 2000, K, 0.6)
    clf = LogisticRegression(max_iter=3000).fit(Xtr, ytr)
    out = {0.05: [], 0.1: []}
    for rep in range(20):
        Xca, yca, _ = gen(rng, 1000, K, 0.6); Xte, yte, _ = gen(rng, 300, K, 0.6)
        Pca, Pte = clf.predict_proba(Xca), clf.predict_proba(Xte)
        sc = 1 - Pca[np.arange(1000), yca]
        for a in [0.05, 0.1]:
            q = cq(sc, a); uns, burn = [], []
            for i in range(300):
                S = conf_set(Pte[i], q)
                b, u = evaluate(g, cs[int(yte[i])], plan(S, Pte[i][S] + 1e-9)); uns.append(u); burn.append(b)
            out[a].append((float(np.mean(uns)), float(np.mean(burn))))
    print(seed, "C", {a: (round(np.mean([x[0] for x in v]), 4), round(np.std([x[0] for x in v]), 4)) for a, v in out.items()}, "solves", plan.nsolve, flush=True)
    return {str(a): v for a, v in out.items()}


def mod_D(seed):
    g = Grid(7, seed=seed); K = 4
    cs = [g.scenario_times(k * np.pi / 2, DW) for k in range(K)]
    plan = Planner(g, cs)
    rng = np.random.default_rng(61_000 + seed)
    Xtr, ytr, _ = gen(rng, 2000, K, 0.6)
    Xc6, yc6, _ = gen(rng, 1000, K, 0.6); Xc9, yc9, _ = gen(rng, 1000, K, 0.9); Xte, yte, _ = gen(rng, 300, K, 0.9)
    clf = LogisticRegression(max_iter=3000).fit(Xtr, ytr)
    Pte = clf.predict_proba(Xte); out = {}
    for name, (Xc, yc) in {"stale": (Xc6, yc6), "recalibrated": (Xc9, yc9)}.items():
        Pc = clf.predict_proba(Xc); sc = 1 - Pc[np.arange(1000), yc]
        for a in [0.05, 0.1]:
            q = cq(sc, a); uns, burn, size = [], [], []
            for i in range(300):
                S = conf_set(Pte[i], q)
                b, u = evaluate(g, cs[int(yte[i])], plan(S, Pte[i][S] + 1e-9)); uns.append(u); burn.append(b); size.append(len(S))
            out[f"{name}_{a}"] = (float(np.mean(burn)), float(np.mean(uns)), float(np.mean(size)))
    rob = float(np.mean([evaluate(g, cs[int(y)], plan(list(range(K)), np.ones(K)))[0] for y in yte]))
    ora = float(np.mean([evaluate(g, cs[int(y)], plan([int(y)], [1.0]))[0] for y in yte]))
    out["robust"], out["oracle"] = rob, ora
    print(seed, "D", out, flush=True)
    return out


def mod_E(seed):
    g = Grid(7, seed=seed); K = 4
    cs = [g.scenario_times(k * np.pi / 2, DW) for k in range(K)]
    pr_round, pr_exact = Planner(g, cs, True), Planner(g, cs, False)
    rng = np.random.default_rng(71_000 + seed)
    Xtr, ytr, _ = gen(rng, 2000, K, 0.6); Xca, yca, _ = gen(rng, 1000, K, 0.6); Xte, yte, _ = gen(rng, 100, K, 0.6)
    clf = LogisticRegression(max_iter=3000).fit(Xtr, ytr)
    Pca, Pte = clf.predict_proba(Xca), clf.predict_proba(Xte)
    q = cq(1 - Pca[np.arange(1000), yca], 0.05); out = {"round": [], "exact": []}
    for i in range(100):
        S = conf_set(Pte[i], q); w = Pte[i][S] + 1e-9; y = int(yte[i])
        out["round"].append(evaluate(g, cs[y], pr_round(S, w))[0]); out["exact"].append(evaluate(g, cs[y], pr_exact(S, w))[0])
    r = {k: float(np.mean(v)) for k, v in out.items()}
    r["n_diff"] = int(sum(a != b for a, b in zip(out["round"], out["exact"])))
    print(seed, "E", r, flush=True)
    return r


if __name__ == "__main__":
    mod, outp = sys.argv[1], sys.argv[2]
    f = {"A": mod_A, "B": mod_B, "C": mod_C, "D": mod_D, "E": mod_E}[mod]
    res = {}
    for s in [int(x) for x in sys.argv[3:]]:
        t0 = time.time(); res[s] = f(s); print("seed", s, "%.0fs" % (time.time() - t0), flush=True)
        json.dump(res, open(outp, "w"))
