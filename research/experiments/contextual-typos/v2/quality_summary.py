import json,collections,pickle,functools,sys,math
from pathlib import Path
D=Path(__file__).parent
from freeze import PAT,kind,toks,alignment,TYPES
import numpy as np,pymorphy3
m=pymorphy3.MorphAnalyzer()
@functools.lru_cache(maxsize=400000)
def known(x):return m.word_is_known(x)
KEY={c:(r,j+(.25 if r==1 else .5 if r==2 else 0)) for r,row in enumerate(['йцукенгшщзхъ','фывапролджэ','ячсмитьбю']) for j,c in enumerate(row)}
def likely_physical(x,y):
 k=kind(x,y)
 if k in ('missing','extra','swap'):return True
 if k!='substitution':return False
 i=next(i for i,(a,b) in enumerate(zip(x,y)) if a!=b);a,b=KEY.get(x[i]),KEY.get(y[i]);return a is not None and b is not None and abs(a[0]-b[0])<=1 and abs(a[1]-b[1])<=1.2

def summarize(rows,patches):
 out=collections.Counter();classes=collections.defaultdict(collections.Counter)
 for r in rows:
  a=toks(r['source']);mp=alignment(r['source'],r['correction']);p=patches.get(r['id'],{});target=good=bad=0
  for i,y in mp.items():
   x=a[i];v=p.get(i,x);k=kind(x,y);o=not known(x);physical=k in TYPES and o and likely_physical(x,y)
   if k in TYPES:
    out['mechanical_total']+=1;out['mechanical_fixed']+=v==y;classes[k]['total']+=1;classes[k]['fixed']+=v==y;target+=1;good+=v==y
    if o:out['oov_total']+=1;out['oov_fixed']+=v==y
    if physical:out['physical_oov_total']+=1;out['physical_oov_fixed']+=v==y
   if k=='same':out['clean_total']+=1;out['clean_damage']+=v!=x
   if v!=x:out['changed']+=1;out['correct']+=v==y and x!=y;out['wrong']+=v!=y;bad+=v!=y
  if target:out['dirty_rows']+=1;out['dirty_rows_all_mechanical_fixed_no_wrong']+=target==good and not bad
 out['precision']=out['correct']/max(1,out['changed']);out['recall']=out['mechanical_fixed']/max(1,out['mechanical_total']);out['oov_recall']=out['oov_fixed']/max(1,out['oov_total']);out['physical_oov_recall']=out['physical_oov_fixed']/max(1,out['physical_oov_total']);out['clean_damage_rate']=out['clean_damage']/max(1,out['clean_total']);return dict(out)|{'classes':classes}
if __name__=='__main__':
 rows=[r for r in map(json.loads,(D/'frozen_rows.jsonl').open()) if r['split'] not in ('train','dev')];ids={r['id'] for r in rows};out={}
 for stage in ['ensemble','evidence']:
  rs=[r for r in map(json.loads,(D/(stage+'_candidates.jsonl')).open()) if not r.get('done') and r['id'] in ids];model,gate,ch,ex=pickle.loads((D/(stage+'_ranker.pkl')).read_bytes());F=np.asarray([f for r in rs for f in r['features']],dtype=np.float32);p=model.predict_proba(F)[:,1];patches=collections.defaultdict(dict);off=0
  for r in rs:
   n=len(r['c']);probs=p[off:off+n];off+=n;order=np.argsort(probs);i=order[-1];best=r['c'][i];sec=probs[order[-2]] if n>1 else 0;delta=probs[i]-sec
   fp=list(r['features'][i])+[float(probs[i]),float(sec),float(delta),n,int(best==r['r']),int(best==r['s'])];gp=gate.predict_proba([fp])[0,1];v=probs[i] if ch['method']=='rank' else gp
   if v>=ch['threshold'] and delta>=ch['margin']:patches[r['id']][r['i']]=best
  out[stage]=summarize(rows,patches); print(stage,json.dumps(out[stage],ensure_ascii=False),flush=True)
 (D/'quality_summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
