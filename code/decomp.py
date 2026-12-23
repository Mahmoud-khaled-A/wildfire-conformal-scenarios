import numpy as np, json
from wf import *
DELTA_WIND,DELAY,H,T,A,K=0.4,12.0,28.0,[10,15],[3,3],4
ANG=[k*np.pi/2 for k in range(K)]
out=[]
for seed in range(1,11):
    g=Grid(7,seed=seed); cs=[g.scenario_times(t,DELTA_WIND) for t in ANG]
    rob=solve_shared(g,cs,np.ones(K)/K,T,A,DELAY,H); B,_=check(g,cs,rob,DELAY,H); RP=np.mean(B)
    wsx=[];ws=[]
    for s in range(K):
        w=np.zeros(K); w[s]=1
        x=solve_shared(g,cs,w,T,A,DELAY,H); wsx.append(check(g,cs,x,DELAY,H)[0][s])
        x=solve_shared(g,[cs[s]],[1.0],T,A,DELAY,H); ws.append(check(g,[cs[s]],x,DELAY,H)[0][0])
    WSX,WS=np.mean(wsx),np.mean(ws)
    out.append(dict(seed=seed,RP=RP,WSX=WSX,WS=WS,C=RP-WSX,F=WSX-WS)); print(out[-1],flush=True)
json.dump(out,open('../results/decomp.json','w'),indent=1)
m={k:np.mean([o[k] for o in out]) for k in ['RP','WSX','WS','C','F']}; print(m, "F share", m['F']/(m['C']+m['F']))
