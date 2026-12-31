import json,numpy as np
from pathlib import Path
import lightgbm as lgb
from v2_resume import load
from v2_linear import features
V=Path(__file__).parent/'v2'
r=json.loads((V/'metrics.json').read_text())
models={n:lgb.Booster(model_file=str(V/f'{n}.txt')) for n in ['boosted','boosted_bert','full_bert']}
weights=np.array(r['methods']['noisy_channel_ensemble']['weights'],np.float32)
out={}
for s in ['oldtest','fresh']:
 X,y,g=load(s);F=np.column_stack([features(X),*[m.predict(X[:,:m.num_feature()]).astype(np.float32) for m in models.values()]])
 sc=F@weights
 stats={}
 for t in [1,2,3,5]:
  n=0;ok=0;focus_n=0;focus_ok=0
  for a,z,w,gold,k,vs in g:
   if w==gold:continue
   n+=1;focus_n+=k in ['layout','transpose']
   # top-k across alternatives excluding unchanged original. This does not decide which
   # tokens are actually erroneous, so only a retrieval/UX upper bound.
   order=np.argsort(-sc[a+1:z],kind='stable')[:t]
   yes=gold in [vs[i+1] for i in order]
   ok+=yes;focus_ok+=yes and k in ['layout','transpose']
  stats[t]={'correct_candidate':ok,'corrupt_tokens':n,'focus_correct':focus_ok,'focus_n':focus_n}
 out[s]=stats
print(out);(V/'topk.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
