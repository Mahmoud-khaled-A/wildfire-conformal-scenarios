"""Prototype: shared-schedule wildfire suppression with timing robustness over a scenario set S.

Model = scenario-indexed arrival-potential MILP (eq. 5 of the draft), solved with HiGHS via scipy.
"""
import heapq, itertools
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix


class Grid:
    """n x n grid, 4-neighbour arcs in both directions, one ignition node."""

    def __init__(self, n=7, seed=0, base=(4.0, 8.0), ign=None):
        rng = np.random.default_rng(seed)
        self.n = n
        self.N = n * n
        self.coord = [(i % n, i // n) for i in range(self.N)]  # (x, y)
        arcs = []
        for v in range(self.N):
            x, y = self.coord[v]
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                X, Y = x + dx, y + dy
                if 0 <= X < n and 0 <= Y < n:
                    arcs.append((v, Y * n + X, dx, dy))
        self.arcs = arcs
        self.base = rng.uniform(*base, size=len(arcs))
        self.ign = [ (n // 2) * n + n // 2 ] if ign is None else ign

    def scenario_times(self, angle, delta):
        """Arc times under wind blowing toward `angle` (radians): faster along the wind."""
        u = np.array([np.cos(angle), np.sin(angle)])
        d = np.array([[a[2], a[3]] for a in self.arcs], float)
        return self.base * (1.0 - delta * (d @ u))


def arrival_times(grid, c, z, Delta):
    dist = np.full(grid.N, np.inf)
    out = [[] for _ in range(grid.N)]
    for k, (u, v, _, _) in enumerate(grid.arcs):
        out[u].append((v, c[k]))
    pq = []
    for i in grid.ign:
        dist[i] = 0.0
        heapq.heappush(pq, (0.0, i))
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in out[u]:
            nd = d + w + Delta * z[u]
            if nd < dist[v] - 1e-12:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def soft_outcome(grid, c, sched, Delta, H):
    """Realised outcome when a late placement is ineffective (and counts as a safety violation).
    Effective placements are decided in order of fire arrival (arrival at n does not depend on z_n)."""
    N = grid.N
    t_of = {n: t for (n, t) in sched}
    z = np.zeros(N)
    out = [[] for _ in range(N)]
    for k, (u, v, _, _) in enumerate(grid.arcs):
        out[u].append((v, c[k]))
    dist = np.full(N, np.inf)
    done = np.zeros(N, bool)
    pq = []
    for i in grid.ign:
        dist[i] = 0.0
        heapq.heappush(pq, (0.0, i))
    late = []
    while pq:
        d, u = heapq.heappop(pq)
        if done[u] or d > dist[u]:
            continue
        done[u] = True
        if u in t_of:
            if d >= t_of[u] - 1e-7:
                z[u] = 1
            else:
                late.append(u)
        for v, w in out[u]:
            nd = d + w + Delta * z[u]
            if nd < dist[v] - 1e-12:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    burned = int(np.sum(dist < H - 1e-7))
    return burned, late


def solve_shared(grid, cs, probs, T, a, Delta, H, time_limit=60, tie=1e-4):
    """min sum_w p_w B_w(x) s.t. x timely in every scenario of cs (list of arc-time vectors).
    Scenarios with probability 0 still impose timing (that is what a scenario *set* means)."""
    N, S, nT = grid.N, len(cs), len(T)
    nx = N * nT
    na = N * S
    ny = N * S
    nv = nx + na + ny
    ix = lambda n, k: n * nT + k
    ia = lambda n, s: nx + s * N + n
    iy = lambda n, s: nx + na + s * N + n
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0

    def add(entries, l, u):
        nonlocal r
        for j, v in entries:
            rows.append(r); cols.append(j); vals.append(v)
        lo.append(l); hi.append(u); r += 1

    for k in range(nT):
        add([(ix(n, k), 1.0) for n in range(N)], -np.inf, a[k])
    for n in range(N):
        add([(ix(n, k), 1.0) for k in range(nT)], -np.inf, 1.0)
    for s, c in enumerate(cs):
        for e, (u, v, _, _) in enumerate(grid.arcs):
            ent = [(ia(v, s), 1.0), (ia(u, s), -1.0)] + [(ix(u, k), -Delta) for k in range(nT)]
            add(ent, -np.inf, c[e])
        for n in range(N):
            for k, t in enumerate(T):
                add([(ix(n, k), t), (ia(n, s), -1.0)], -np.inf, 0.0)
            add([(iy(n, s), -H), (ia(n, s), -1.0)], -np.inf, -H)
    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    lb = np.zeros(nv); ub = np.ones(nv)
    ub[nx:nx + na] = H
    for i in grid.ign:
        for k in range(nT):
            ub[ix(i, k)] = 0
        for s in range(S):
            ub[ia(i, s)] = 0
    integ = np.ones(nv); integ[nx:nx + na] = 0
    cobj = np.zeros(nv)
    for s in range(S):
        for n in range(N):
            cobj[iy(n, s)] = probs[s]
    # tiny tie-break: prefer fewer burned nodes in zero-probability scenarios too
    cobj[nx + na:] += tie
    res = milp(cobj, constraints=LinearConstraint(A, lo, hi), integrality=integ,
               bounds=Bounds(lb, ub), options={"time_limit": time_limit, "mip_rel_gap": 0})
    if res.x is None:
        return None
    xv = np.round(res.x[:nx]).astype(int)
    sched = [(n, T[k]) for n in range(N) for k in range(nT) if xv[ix(n, k)] == 1]
    return sched


def check(grid, cs, sched, Delta, H):
    z = np.zeros(grid.N)
    for n, _ in sched:
        z[n] = 1
    Bs, ok = [], True
    for c in cs:
        A = arrival_times(grid, c, z, Delta)
        Bs.append(int(np.sum(A < H - 1e-7)))
        ok &= all(A[n] >= t - 1e-9 for n, t in sched)
    return Bs, ok


def solve_soft(grid, cs, probs, T, a, Delta, H, time_limit=120):
    """RP^soft: shared x satisfying (1) only; placement effective in scenario w only if timely there.
    e_{n,w,k} <= x_{n,k};  a_{n,w} >= t_k e_{n,w,k};  delays use effective placements."""
    N, S, nT = grid.N, len(cs), len(T)
    nx = N * nT; ne = N * S * nT; na = N * S; ny = N * S
    nv = nx + ne + na + ny
    ix = lambda n, k: n * nT + k
    ie = lambda n, s, k: nx + (s * N + n) * nT + k
    ia = lambda n, s: nx + ne + s * N + n
    iy = lambda n, s: nx + ne + na + s * N + n
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0

    def add(entries, l, u):
        nonlocal r
        for j, v in entries:
            rows.append(r); cols.append(j); vals.append(v)
        lo.append(l); hi.append(u); r += 1

    for k in range(nT):
        add([(ix(n, k), 1.0) for n in range(N)], -np.inf, a[k])
    for n in range(N):
        add([(ix(n, k), 1.0) for k in range(nT)], -np.inf, 1.0)
    for s, c in enumerate(cs):
        for n in range(N):
            for k, t in enumerate(T):
                add([(ie(n, s, k), 1.0), (ix(n, k), -1.0)], -np.inf, 0.0)
                add([(ie(n, s, k), t), (ia(n, s), -1.0)], -np.inf, 0.0)
            add([(iy(n, s), -H), (ia(n, s), -1.0)], -np.inf, -H)
        for e_, (u, v, _, _) in enumerate(grid.arcs):
            ent = [(ia(v, s), 1.0), (ia(u, s), -1.0)] + [(ie(u, s, k), -Delta) for k in range(nT)]
            add(ent, -np.inf, c[e_])
    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    lb = np.zeros(nv); ub = np.ones(nv); ub[nx + ne:nx + ne + na] = H
    for i in grid.ign:
        for k in range(nT):
            ub[ix(i, k)] = 0
        for s in range(S):
            ub[ia(i, s)] = 0
    integ = np.ones(nv); integ[nx + ne:nx + ne + na] = 0
    cobj = np.zeros(nv)
    for s in range(S):
        for n in range(N):
            cobj[iy(n, s)] = probs[s]
    res = milp(cobj, constraints=LinearConstraint(A, lo, hi), integrality=integ,
               bounds=Bounds(lb, ub), options={"time_limit": time_limit, "mip_rel_gap": 0})
    xv = np.round(res.x[:nx]).astype(int)
    return [(n, T[k]) for n in range(N) for k in range(nT) if xv[ix(n, k)] == 1], res.fun, res.status
