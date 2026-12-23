import time, json, sys
from harris import small
from wf import solve_shared, check
out=[]
reps=[int(r) for r in sys.argv[1:]] or [0]
for rep in reps:
  for i in range(24):
    size = "10" if i < 8 else ("20" if i < 16 else "30")
    g = small(size, i, rep)
    t0 = time.time()
    s = solve_shared(g, [g.base], [1.0], g.T, g.A, g.Delta, g.H, time_limit=600)
    B, ok = check(g, [g.base], s, g.Delta, g.H)
    out.append(dict(id=i, rep=rep, N=g.N, obj=B[0], ok=bool(ok), time=time.time()-t0))
    print(out[-1], flush=True)
json.dump(out, open(f"../results/validate_{'_'.join(map(str,reps))}.json", "w"))
