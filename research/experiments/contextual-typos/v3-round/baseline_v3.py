"""One-edit projections of unmodified Ruspell/SAGE outputs on v3.
For comparator only; reference used exclusively in metrics.
"""
import json,collections,difflib
from fit_v3 import ROOT,metrics,known
from v2.freeze import toks,kind,TYPES
d=ROOT/'v3';rows={r['id']:r for r in map(json.loads,(d/'frozen_rows.jsonl').open())};preds={r['id']:r for r in map(json.loads,(d/'sage95_predictions.jsonl').open())}
def proposals(s,p):
 a,b=toks(s),toks(p)
 for op,i,j,k,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
  if op=='replace' and j-i==l-k:
   for x,y in zip(range(i,j),range(k,l)):
    if kind(a[x],b[y]) in TYPES and a[x].replace('ё','е')!=b[y].replace('ё','е'):yield x,a[x],b[y]
out={}
for model in ('sage','ruspell'):
 for guard in (False,True):
  g={}
  for rid,r in rows.items():
   for i,x,y in proposals(r['source'],preds[rid][model]):
    if guard and (known(x) or not known(y)):continue
    g[rid,i]=({'y':y},1.)
  out[model+('_guarded' if guard else '_raw_projected')]=metrics(rows,g,.5)
print(json.dumps(out,ensure_ascii=False));(ROOT/'v3-baselines.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
