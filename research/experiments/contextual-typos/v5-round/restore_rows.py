import json,pathlib,collections
from freeze import *
D=pathlib.Path('.')
raw={f.stem:[json.loads(l) for l in f.open()] for f in (D/'corpora').glob('*_*.json')}
raw['RNC']=[{'source':' '.join(a),'correction':' '.join(b)} for a,b in json.load(open('corpora/rnc-real.json'))]
def read(id):
 d,i=id.rsplit(':',1);return dict(raw[d][int(i)],id=id,domain_group=d)
for manifest,out in [('manifest-v1-ref.json','frozen_rows.jsonl'),('manifest-v2-ref.json','v2/frozen_rows.jsonl'),('manifest-v3-ref.json','v3/frozen_rows.jsonl'),('manifest-v4-ref.json','v4/frozen_rows.jsonl')]:
 obj=json.load(open(manifest));rows=[]
 for sp,m in obj.items():
  rr=[dict(read(i),split=sp) for i in m['ids']]
  assert sum(len(toks(r['source'])) for r in rr)==m['words']
  counts=collections.Counter(kind(toks(r['source'])[i],y) for r in rr for i,y in alignment(r['source'],r['correction']).items())
  assert dict(counts)==m['classes'],(sp,counts,m['classes'])
  rows+=rr
 pathlib.Path(out).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
 print(out,len(rows))
for sp in ('train','dev'):
 p=pathlib.Path(sp+'-full'); p.mkdir(exist_ok=True)
 rows=[r for r in map(json.loads,open('v2/frozen_rows.jsonl')) if r['split']==sp]
 (p/'frozen_rows.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
