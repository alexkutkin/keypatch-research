import json,time,collections
from pathlib import Path
import numpy as np
import lightgbm as lgb
import v4_train as t
import v4_lm as lm
import v4_guard_priority as g
import v3_swap as oldswap
P=Path('v4')
lm.load();oldswap.train();m=lgb.Booster(model_file=str(P/'model.txt'))
bp=json.loads((P/'policies_b.json').read_text())['balanced']['params'];mask=json.loads((P/'guard_priority_policy.json').read_text())['mask']
ds=t.read('syn_final')
def run(d):
 st=time.perf_counter();ev,base,flags,dt=g.prepare([d],m,bp,'latency');p=g.choose_pred(ev,base,flags,mask);r=g.metric(ev,p)
 return (time.perf_counter()-st)*1000,int(np.all(p==ev.gold)),len(d['raw']),r['fixed'],r['dirty']
short=[run(d) for d in ds[:200]]
long=[]
for i in range(0,800,10):
 v=ds[i:i+10];d=dict(id=f'long:{i}',raw='\n\n'.join(x['raw'] for x in v),gold='\n\n'.join(x['gold'] for x in v),kind='long')
 long.append(run(d))
def stats(v):
 return dict(n=len(v),p50=float(np.percentile([x[0] for x in v],50)),p95=float(np.percentile([x[0] for x in v],95)),p99=float(np.percentile([x[0] for x in v],99)),exact=sum(x[1] for x in v),chars_median=float(np.median([x[2] for x in v])),fixed=sum(x[3] for x in v),dirty=sum(x[4] for x in v))
r={'short':stats(short),'long':stats(long)}
(P/'latency_guard.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
