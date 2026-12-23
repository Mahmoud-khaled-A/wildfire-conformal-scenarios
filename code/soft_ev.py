import json, numpy as np
from wf import *
DELTA_WIND,DELAY,H,T,A,K=0.4,12.0,28.0,[10,15],[3,3],4
ANG=[k*np.pi/2 for k in range(K)]
out=[]
for seed in range(1,11):
    g=Grid(7,seed=seed); cs=[g.scenario_times(t,DELTA_WIND) for t in ANG]
    sch,f,st=solve_soft(g,cs,np.ones(K)/K,T,A,DELAY,H); assert st==0
    rs=[soft_outcome(g,c,sch,DELAY,H) for c in cs]
    rpsoft=np.mean([r[0] for r in rs]); unsafe_soft=np.mean([len(r[1])>0 for r in rs])
    cbar=np.mean(cs,axis=0)
    ev=solve_shared(g,[cbar],[1.0],T,A,DELAY,H)
    re=[soft_outcome(g,c,ev,DELAY,H) for c in cs]
    _,evfeas=check(g,cs,ev,DELAY,H)
    out.append(dict(seed=seed,RPsoft=rpsoft,soft_unsafe=unsafe_soft,EV=np.mean([r[0] for r in re]),EV_unsafe=np.mean([len(r[1])>0 for r in re]),EV_inX=bool(evfeas)))
    print(out[-1],flush=True)
json.dump(out,open('../results/soft_ev.json','w'),indent=1)
