"""Fixed source-preserving baseline independent of learned gates."""
import json,sys,collections,difflib
from metrics_v4 import ROOT,metrics,known,toks,kind,TYPES
d=ROOT/('gera-test' if sys.argv[1]=='gera' else 'v4')
rows={r['id']:r for r in map(json.loads,(d/'frozen_rows.jsonl').open())}
pred={r['id']:r for r in map(json.loads,(d/'sage95_predictions.jsonl').open())}
def patch(a,b):
 x,y=toks(a),toks(b);out={}
 for op,i,j,k,l in difflib.SequenceMatcher(None,x,y,autojunk=False).get_opcodes():
  if op=='replace' and j-i==l-k:
   for p,q in zip(range(i,j),range(k,l)):
    if kind(x[p],y[q]) in TYPES and x[p].replace('ё','е')!=y[q].replace('ё','е'):out[p]=y[q]
 return out
out={}
for model in ['sage','ruspell']:
 for guard in (True,False):
  g={}
  for rid,r in rows.items():
   a=toks(r['source'])
   for i,y in patch(r['source'],pred[rid][model]).items():
    if guard and (known(a[i]) or not known(y)):continue
    g[rid,i]=(dict(y=y),1.)
  out[model+('_guarded' if guard else '_raw_projected')]=metrics(rows,g,.5)
(ROOT/('baseline_'+sys.argv[1]+'.json')).write_text(json.dumps(out,ensure_ascii=False,indent=2));print(json.dumps(out,ensure_ascii=False))
