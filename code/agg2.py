import json, numpy as np
R=json.load(open('../results/e2a.json'))+json.load(open('../results/e2b.json'))
R=sorted(R,key=lambda r:r['seed']); print("seeds",[r['seed'] for r in R])
T={}
for cname in R[0]['configs']:
    T[cname]={}
    accs=[r['configs'][cname]['acc'] for r in R]
    T[cname]['acc']=float(np.mean(accs))
    for p in R[0]['configs'][cname]['res']:
        b=[np.mean(r['configs'][cname]['res'][p]['burn']) for r in R]
        v=[np.mean(r['configs'][cname]['res'][p]['viol']) for r in R]
        s=[np.mean(r['configs'][cname]['res'][p]['size']) for r in R]
        # per-direction unsafe (pooled)
        per=[]
        for k in range(4):
            vv=[x for r in R for x,y in zip(r['configs'][cname]['res'][p]['viol'],r['configs'][cname]['y']) if y==k]
            per.append(float(np.mean(vv)))
        T[cname][p]=dict(burn=float(np.mean(b)),burn_sd=float(np.std(b,ddof=1)),viol=float(np.mean(v)),viol_max=float(np.max(v)),size=float(np.mean(s)),per_dir=per)
    print(cname,"acc %.3f"%T[cname]['acc'])
    for p,v in T[cname].items():
        if p=='acc': continue
        print("   %-11s burn %.2f (%.2f) viol %.3f max %.3f size %.2f perdir %s"%(p,v['burn'],v['burn_sd'],v['viol'],v['viol_max'],v['size'],np.round(v['per_dir'],3)))
json.dump(T,open('../results/agg2.json','w'),indent=1)
