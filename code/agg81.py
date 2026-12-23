import json, numpy as np
d=json.load(open('../results/e81.json')); print("seeds",[r['seed'] for r in d],"acc",np.mean([r['acc'] for r in d]))
rob=np.mean([np.mean(r['res']['robust']['burn']) for r in d]); ora=np.mean([np.mean(r['res']['oracle']['burn']) for r in d])
out={}
for p in d[0]['res']:
    b=np.mean([np.mean(r['res'][p]['burn']) for r in d]); v=np.mean([np.mean(r['res'][p]['viol']) for r in d]); s=np.mean([np.mean(r['res'][p]['size']) for r in d])
    out[p]=dict(burn=b,viol=v,size=s,rec=100*(rob-b)/(rob-ora)); print("%-10s burn %.2f viol %.3f size %.2f rec %.0f%%"%(p,b,v,s,out[p]['rec']))
t=[x[1] for r in d for x in r['times']]; t4=[x[1] for r in d for x in r['times'] if x[0]==4]
print("solve time mean %.1f max %.1f, 4-scenario mean %.1f"%(np.mean(t),np.max(t),np.mean(t4)))
json.dump(out,open('../results/agg81.json','w'),indent=1)
