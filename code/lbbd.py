"""Scenario-wise logic-based Benders decomposition (iterative, HiGHS master) as an independent cross-check."""
import heapq, math, time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

def dijkstra_paths(g, c, z, Delta):
    N = g.N; out = [[] for _ in range(N)]
    for k, (u, v, _, _) in enumerate(g.arcs): out[u].append((v, c[k]))
    dist = np.full(N, np.inf); pred = [-1] * N; pq = []
    for i in g.ign: dist[i] = 0.0; heapq.heappush(pq, (0.0, i))
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]: continue
        for v, w in out[u]:
            nd = d + w + Delta * z[u]
            if nd < dist[v] - 1e-12: dist[v] = nd; pred[v] = u; heapq.heappush(pq, (nd, v))
    return dist, pred

def path_to(pred, n):
    P = [];  u = pred[n]
    while u != -1: P.append(u); u = pred[u]
    return P  # interior + ignition (nodes before n)

def lbbd(g, cs, probs, T, A, Delta, H, max_iter=2000, time_limit=600):
    N, S, nT = g.N, len(cs), len(T)
    nx = N * nT; ny = N * S; nv = nx + ny
    ix = lambda n, k: n * nT + k; iy = lambda n, s: nx + s * N + n
    clen = [{(u, v): c[k] for k, (u, v, _, _) in enumerate(g.arcs)} for c in cs]
    rows = []  # (dict col->coef, lo, hi)
    for k in range(nT): rows.append(({ix(n, k): 1.0 for n in range(N)}, -np.inf, A[k]))
    for n in range(N): rows.append(({ix(n, k): 1.0 for k in range(nT)}, -np.inf, 1.0))
    def base_len(s, n, P):
        seq = list(reversed(P)) + [n]; return sum(clen[s][(seq[j], seq[j + 1])] for j in range(len(seq) - 1))
    def add_burn_cut(s, n, P):
        L = base_len(s, n, P)
        if L >= H - 1e-9: return False
        K = math.ceil((H - L) / Delta - 1e-9); K = max(K, 1)
        cut = {iy(n, s): 1.0}
        for u in P:
            if u in g.ign: continue
            for k in range(nT): cut[ix(u, k)] = cut.get(ix(u, k), 0.0) + 1.0 / K
        rows.append((cut, 1.0, np.inf)); return True
    def add_time_cut(s, n, k, P):
        L = base_len(s, n, P); t = T[k]
        R = math.ceil((t - L) / Delta - 1e-9)
        if R <= 0: return False
        cut = {ix(n, k): -float(R)}
        for u in P:
            if u in g.ign: continue
            for kk in range(nT): cut[ix(u, kk)] = cut.get(ix(u, kk), 0.0) + 1.0
        rows.append((cut, 0.0, np.inf)); return True
    z0 = np.zeros(N)
    for s, c in enumerate(cs):
        dist, pred = dijkstra_paths(g, c, z0, Delta)
        for n in range(N):
            if dist[n] < H - 1e-9 and n not in g.ign: add_burn_cut(s, n, path_to(pred, n))
            elif n in g.ign: rows.append(({iy(n, s): 1.0}, 1.0, np.inf))
    cobj = np.zeros(nv)
    for s in range(S):
        for n in range(N): cobj[iy(n, s)] = probs[s]
    lb = np.zeros(nv); ub = np.ones(nv)
    for i in g.ign:
        for k in range(nT): ub[ix(i, k)] = 0
    t0 = time.time(); it = 0
    while it < max_iter and time.time() - t0 < time_limit:
        it += 1
        r_, c_, v_, lo, hi = [], [], [], [], []
        for r, (cut, l, h) in enumerate(rows):
            for j, val in cut.items(): r_.append(r); c_.append(j); v_.append(val)
            lo.append(l); hi.append(h)
        Am = coo_matrix((v_, (r_, c_)), shape=(len(rows), nv)).tocsr()
        res = milp(cobj, constraints=LinearConstraint(Am, lo, hi), integrality=np.ones(nv), bounds=Bounds(lb, ub),
                   options={"mip_rel_gap": 0})
        xv = np.round(res.x).astype(int)
        z = np.array([sum(xv[ix(n, k)] for k in range(nT)) for n in range(N)], float)
        added = 0
        for s, c in enumerate(cs):
            dist, pred = dijkstra_paths(g, c, z, Delta)
            for n in range(N):
                for k in range(nT):
                    if xv[ix(n, k)] == 1 and dist[n] < T[k] - 1e-9:
                        added += add_time_cut(s, n, k, path_to(pred, n))
                if dist[n] < H - 1e-9 and xv[iy(n, s)] == 0:
                    added += add_burn_cut(s, n, path_to(pred, n))
        if added == 0:
            sched = [(n, T[k]) for n in range(N) for k in range(nT) if xv[ix(n, k)] == 1]
            return res.fun, sched, it, time.time() - t0
    return None, None, it, time.time() - t0
