import json, time, sys
from harris import HGraph, ROOT
from wf import solve_shared, check
import numpy as np
from scipy.optimize import milp
out=[]
for v in ['a','b']:
    for i in range(8):
        g=HGraph(f"{ROOT}/large/{v}/L{i}_{v}.json")
        t0=time.time(); x=solve_shared(g,[g.base],[1.0],g.T,g.A,g.Delta,g.H,time_limit=600)
        tt=time.time()-t0
        B=check(g,[g.base],x,g.Delta,g.H)[0][0] if x is not None else None
        out.append(dict(inst=f"L{i}{v.upper()}",N=g.N,obj=B,time=tt)); print(out[-1],flush=True)
        json.dump(out,open('../results/large.json','w'))
