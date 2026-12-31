"""Generate physical, one-edit *training* examples from clean reference text.
Never use any development/test source or reference as an augmentation parent.
Same candidate generator and source-only guard as evaluation.
"""
import json,random,collections,hashlib
from pathlib import Path
from v2.freeze import PAT,RU,kind,norm
import pymorphy3
ROOT=Path(__file__).parent
m=pymorphy3.MorphAnalyzer()
KEY={c:(r,j+(.25 if r==1 else .5 if r==2 else 0)) for r,row in enumerate(['йцукенгшщзхъ','фывапролджэ','ячсмитьбю']) for j,c in enumerate(row)}
def variants(w,op,rng):
 n=len(w)
 if op=='missing':return [w[:i]+w[i+1:] for i in range(n)]
 if op=='extra':return [w[:i]+w[i]+w[i:] for i in range(n)]
 if op=='swap':return [w[:i]+w[i+1]+w[i]+w[i+2:] for i in range(n-1) if w[i]!=w[i+1]]
 return [w[:i]+z+w[i+1:] for i,x in enumerate(w) for z,(r,c) in KEY.items() if z!=x and x in KEY and abs(KEY[x][0]-r)<=1 and abs(KEY[x][1]-c)<=1.2]
def main():
 rows=[r for r in map(json.loads,(ROOT/'v2/frozen_rows.jsonl').open()) if r['split']=='train'];rng=random.Random(3232)
 # Empirical production emphasis: balanced missing, doubled, transposed, near-key.
 # Synthetic examples supplement rather than replace all real training rows.
 out=[];seen=set()
 for r in rows:
  s=r['correction'];words=[q for q in PAT.finditer(s) if q.group().islower() and 4<=len(q.group())<=16 and RU.fullmatch(q.group()) and m.word_is_known(q.group())]
  rng.shuffle(words)
  for q in words[:2]:
   ops=['missing','extra','swap','substitution'];rng.shuffle(ops)
   for op in ops:
    v=variants(q.group(),op,rng);rng.shuffle(v)
    y=next((x for x in v if x!=q.group() and not m.word_is_known(x)),None)
    if y is None:continue
    a,b=q.span();x=s[:a]+y+s[b:];key=norm(x)
    if key in seen:continue
    seen.add(key);out.append({'id':f'aug:{r["id"]}:{a}','source':x,'correction':s,'split':'train','domain_group':r['domain_group'],'kind':op});break
 print('synthetic train',len(out),collections.Counter(r['kind'] for r in out))
 # Cap at 2000; choose across train rows independently of gold test results.
 out.sort(key=lambda r:hashlib.sha256(r['id'].encode()).digest());out=out[:2000]
 d=ROOT/'aug-train';d.mkdir(exist_ok=True);(d/'frozen_rows.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out));(d/'manifest.json').write_text(json.dumps({'ids':[r['id'] for r in out],'kinds':dict(collections.Counter(r['kind'] for r in out))},indent=2))
if __name__=='__main__':main()
