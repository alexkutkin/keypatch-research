import json,sys,collections,pickle,functools,math
from pathlib import Path
import numpy as np,pymorphy3
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from v2.freeze import kind,toks,alignment,TYPES,norm,PAT
from noisy_channel import Channel
ROOT=Path(__file__).parent
m=pymorphy3.MorphAnalyzer()
@functools.lru_cache(maxsize=400000)
def known(x):return m.word_is_known(x)
KEY={c:(r,j+(.25 if r==1 else .5 if r==2 else 0)) for r,row in enumerate(['йцукенгшщзхъ','фывапролджэ','ячсмитьбю']) for j,c in enumerate(row)}
def likely_physical(x,y):
 k=kind(x,y)
 if k in ('missing','extra','swap'):return True
 if k!='substitution':return False
 i=next(i for i,(a,b) in enumerate(zip(x,y)) if a!=b);p,q=KEY.get(x[i]),KEY.get(y[i])
 return p is not None and q is not None and abs(p[0]-q[0])<=1 and abs(p[1]-q[1])<=1.2
def group(rr,p,valid_only):
 out={}
 for r,v in zip(rr,p):
  if valid_only and not known(r['y']):continue
  k=r['id'],r['i']
  if k not in out or v>out[k][1]:out[k]=(r,float(v))
 return out
_cache={}
def gold_data(rows):
 key=id(rows)
 if key in _cache:return _cache[key]
 by=collections.defaultdict(collections.Counter);types=collections.defaultdict(collections.Counter);truth={};targets=collections.Counter()
 for rid,r in rows.items():
  dom=r['domain_group'];src=toks(r['source']);mp=alignment(r['source'],r['correction'])
  for i,x in enumerate(src):
   y=mp.get(i,'');kk=kind(x,y);o=kk in TYPES and not known(x);physical=o and likely_physical(x,y)
   truth[rid,i]=(x,y,kk,o,physical,dom)
   if kk in TYPES:
    by[dom]['all_total']+=1;types[dom,kk]['total']+=1;targets[rid]+=1
    if o:by[dom]['oov_total']+=1
    if physical:by[dom]['physical_total']+=1
   if kk=='same':by[dom]['clean_total']+=1
  if targets[rid]:by[dom]['dirty_rows']+=1
  if r['source']==r['correction']:by[dom]['clean_rows']+=1
 _cache[key]=(by,types,truth,targets)
 return _cache[key]
def metrics(rows,g,threshold):
 by0,types0,truth,targets=gold_data(rows)
 by={k:collections.Counter(v) for k,v in by0.items()};types={k:collections.Counter(v) for k,v in types0.items()}
 fixed=collections.Counter();wrong=collections.Counter();changed_rows=set()
 for (rid,i),(r,p) in g.items():
  if p<threshold:continue
  x,y,kk,o,physical,dom=truth[rid,i];v=r['y'];d=by[dom];d['changes']+=1;changed_rows.add(rid)
  if v==y and kk in TYPES:
   d['correct']+=1;d['all_fixed']+=1;types[dom,kk]['fixed']+=1;fixed[rid]+=1
   if o:d['oov_fixed']+=1
   if physical:d['physical_fixed']+=1
  else:
   d['wrong']+=1;wrong[rid]+=1
   if kk=='same':d['clean_damage']+=1
   if not y:d['unaligned_changed']+=1
 for rid in changed_rows:
  if rows[rid]['source']==rows[rid]['correction']:by[rows[rid]['domain_group']]['clean_rows_changed']+=1
 for rid,n in targets.items():
  if n and fixed[rid]==n and not wrong[rid]:by[rows[rid]['domain_group']]['all_fixed_rows']+=1
 def measure(d,cl):
  return dict(d)|{'precision':d['correct']/max(1,d['changes']),'recall':d['all_fixed']/max(1,d['all_total']),'oov_recall':d['oov_fixed']/max(1,d['oov_total']),'physical_recall':d['physical_fixed']/max(1,d['physical_total']),'clean_damage_rate':d['clean_damage']/max(1,d['clean_total']),'by_type':dict(cl)}
 overall=collections.Counter();overall_types=collections.defaultdict(collections.Counter)
 for v in by.values():overall.update(v)
 for (dom,kk),v in types.items():overall_types[kk].update(v)
 return measure(overall,overall_types)|{'by_domain':{s:measure(d,{kk:v for (dom,kk),v in types.items() if dom==s}) for s,d in by.items()}}
def models():
 return {'logistic_c01':lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=600)),
 'logistic_c1':lambda:make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=600)),
 'hgb':lambda:HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=25,l2_regularization=4,learning_rate=.07,random_state=2026)}
