# Reuse computed BERT features on unchanged candidate groups; only score new SAGE proposals.
import json,time,os,collections,sys
from pathlib import Path
D=Path(__file__).parent
from context_rank import props,Scorer,features
rows=[json.loads(l) for l in (D/'frozen_rows.jsonl').open()];preds={r['id']:r for r in map(json.loads,(D/'sage95_predictions.jsonl').open())};assert len(preds)>=len(rows)
base={};finished=set()
for l in (D/'oov_candidates.jsonl').open():
 q=json.loads(l)
 if q.get('done'):finished.add(q['id'])
 else:base[q['id'],q['i']]=q
assert len(finished)==len(rows),(len(finished),len(rows))
sc=Scorer();st=time.monotonic();n=0;new=0;cached=0
with (D/'ensemble_candidates.jsonl').open('w') as f:
 for i in range(0,len(rows),80):
  batch=rows[i:i+80];groups=list(props(batch,preds,'ensemble'));changed=[]
  for g in groups:
   old=base.get((g['id'],g['i']))
   if old and old['c']==g['c']:
    old['s']=g['s']; old['r']=g['r']
    for y,ft in zip(g['c'],old['features']):ft[-4:]=[int(g['r']==y),int(g['s']==y),int(bool(g['r'])),int(bool(g['s']))]
    f.write(json.dumps(old,ensure_ascii=False)+'\n');cached+=1
   else:changed.append(g)
  for g,z in zip(changed,sc.run(changed)):
   fs=[features(g,y,z[0],z[j+1]) for j,y in enumerate(g['c'])]
   q={k:g[k] for k in ('id','split','i','raw','x','gold','c','r','s')};q['features']=fs;f.write(json.dumps(q,ensure_ascii=False)+'\n');new+=1
  for r in batch:f.write(json.dumps({'id':r['id'],'done':True})+'\n')
  f.flush();n+=len(batch)
  if n%320==0 or n==len(rows):print('augment',n,'/',len(rows),'cached',cached,'new',new,'seconds',round(time.monotonic()-st,1),flush=True)
