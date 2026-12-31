import json,collections,hashlib,sys
from pathlib import Path
D=Path(__file__).parent
from freeze import PAT,kind,toks,norm,alignment,hashkey
old=[json.loads(l) for l in (D.parent/'frozen_rows.jsonl').open()];old+=list(map(json.loads,(D.parent/'v2/frozen_rows.jsonl').open()));old+=list(map(json.loads,(D.parent/'v3/frozen_rows.jsonl').open()));old+=list(map(json.loads,(D.parent/'v4/frozen_rows.jsonl').open()));old_ids={r['id'] for r in old};oldkeys={norm(r['source']) for r in old}|{norm(r['correction']) for r in old}
# Exclude the earlier 320-example SAGE model test too.
for f in sorted((D/'corpora').glob('*_test.json')):
 rows=[json.loads(l) for l in f.open()];elig=[(i,r) for i,r in enumerate(rows) if 0<len(r['source'])<=400 and '\x1e' not in r['source']];elig.sort(key=lambda t:hashlib.sha256(f'{f.stem}:{t[0]}'.encode()).digest())
 for i,r in elig[:80]:old_ids.add(f'{f.stem}:{i}');oldkeys.update((norm(r['source']),norm(r['correction'])))
# Exclude the official SAGE train split entirely: pretrained SAGE likely saw it.
for f in (D/'corpora').glob('*_train.json'):
 for l in f.open():r=json.loads(l);oldkeys.update((norm(r['source']),norm(r['correction'])))
sets=collections.defaultdict(list);seen=set()
def add(r,domain,i):
 s,g=r['source'],r['correction'];x,y=norm(s),norm(g);rid=f'{domain}:{i}'
 if not x or not y or len(s)>400 or rid in old_ids or x in oldkeys or y in oldkeys or (x,y) in seen:return
 seen.add((x,y));fold=int.from_bytes(hashkey('revamp-v5:'+y)[:4],'big')%10
 split=domain
 sets[split,domain].append(r|{'id':rid,'split':split,'domain_group':domain})
for f in sorted((D/'corpora').glob('*_test.json')):
 for i,l in enumerate(f.open()):add(json.loads(l),f.stem,i)
for i,(a,b) in enumerate(json.load(open(D/'corpora/rnc-real.json'))):add({'source':' '.join(a),'correction':' '.join(b)},'RNC',i)
selected=collections.defaultdict(list)
for (split,domain),rows in sets.items():
 cap=800 if domain=='MultidomainGold_test' else 300
 rows.sort(key=lambda r:hashkey('revamp-v5-order:'+r['id']));selected[split].extend(rows[:cap]);print(split,domain,len(rows),'selected',min(cap,len(rows)),flush=True)
manifest={};out=[]
for split,rows in selected.items():
 classes=collections.Counter();n=0
 for r in rows:
  a=toks(r['source']);mp=alignment(r['source'],r['correction'])
  for i,y in mp.items():classes[kind(a[i],y)]+=1
  n+=len(a);out.append(r)
 manifest[split]={'ids':[r['id'] for r in rows],'words':n,'classes':classes};print(split,len(rows),'classes',dict(classes),flush=True)
(D/'frozen_rows.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out));(D/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
