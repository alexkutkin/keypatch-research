"""Local third-party comparison; no source text leaves the isolated machine."""
import json,re,collections,time
from ruspell import RuSpell
from guard_release_fresh import cohort
import v4_train as t
rows=cohort()
assert [x['id'] for x in rows]==json.load(open('guard_release_fresh_ids.json'))
sets={'fresh_RU_synthetic':rows,'technical_val':t.read('tech_val')}
out={}
with RuSpell(min_version='0.5.7',strict_version=True) as sp:
 for name,rows in sets.items():
  texts=[r['raw'] for r in rows]
  out[name]={}
  for label,pred in [('layout',sp.fix_layout_batch(texts,workers=4)),('safe_no_segmentation',sp.fix_batch(texts,workers=4,disable_segmentation=True))]:
   s=collections.Counter(); by=collections.defaultdict(collections.Counter)
   for r,p in zip(rows,pred):
    a,b,c=r['raw'],r['gold'],p
    k=r['kind'];x,y,z=a.split(),b.split(),c.split()
    m=collections.Counter(docs=1,dirty_docs=int(a!=b),dirty_exact=int(a!=b and c==b),controls=int(a==b),control_damage=int(a==b and c!=a),dirty=sum(aa!=bb for aa,bb in zip(x,y)),misaligned=int(len(x)!=len(z)),whitespace_changed=int(re.findall(r'\s+',a)!=re.findall(r'\s+',c)))
    if len(x)==len(y)==len(z):
      m.update(fixed=sum(aa!=bb and cc==bb for aa,bb,cc in zip(x,y,z)),changes=sum(aa!=cc for aa,cc in zip(x,z)))
    s.update(m);by[k].update(m)
   out[name][label]={'total':dict(s),'by':{k:dict(v) for k,v in by.items()}}
print(json.dumps(out,ensure_ascii=False,indent=2))
