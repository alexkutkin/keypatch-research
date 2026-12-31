import json,random,collections,bz2,re
from pathlib import Path
from v4_data import previous_ids,stable,split,corrupt,add_controls,P,V
import bench as b
def main():
 used=previous_ids()
 for ids in json.loads((P/'ids.json').read_text()).values():used.update(q.removesuffix('-clean') for q in ids)
 oldhash=set()
 for l in ['rus','eng']:
  for line in bz2.open(V/f'{l}.tsv.bz2','rt',encoding='utf8'):
   v=line.rstrip('\n').split('\t',2)
   if len(v)==3 and v[0] in used:oldhash.add(stable(v[2].casefold()))
 chosen=[];rng=random.Random(510923);selhash=set()
 # No overlapping normalized test texts, even if duplicate sentence IDs have different records.
 for l in ['rus','eng']:
  a=[];n=0
  for line in bz2.open(V/f'{l}.tsv.bz2','rt',encoding='utf8'):
   v=line.rstrip('\n').split('\t',2)
   if len(v)!=3 or v[0] in used:continue
   id,_,t=v;ws=b.words(t)
   if split(t)!='test' or not 4<=len(ws)<=20 or len(t)>180 or b.lang(t)!=l[:2] or re.search(r'[^A-Za-zА-Яа-яЁё ,.!?;:\'’"«»–—()\-]',t):continue
   h=stable(t.casefold())
   if h in selhash or h in oldhash:continue
   n+=1
   if len(a)<1050:a.append((id,t));selhash.add(h)
   else:
    j=rng.randrange(n)
    if j<len(a):selhash.discard(stable(a[j][1].casefold()));a[j]=(id,t);selhash.add(h)
  chosen+=a
 rng.shuffle(chosen);rows=[]
 for i,(id,t) in enumerate(chosen):
  q=corrupt(id,t,rng,['swap','layout','both','layoutswap','run'][i%5])
  if q:rows.append(q)
 out=add_controls(rows);(P/'syn_final.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in out));print('final set',dict(collections.Counter(d['kind'] for d in out)),flush=True)
if __name__=='__main__':main()
