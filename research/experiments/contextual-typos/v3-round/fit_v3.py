"""Fit only on v2 dev. Freeze policy before opening v3 gold for final metrics.
All emitted replacements are single-word one-edit patches; punctuation untouched.
Unaligned modified words are counted as wrong instead of silently disappearing.
"""
import json,sys,collections,pickle,functools,math
from pathlib import Path
import numpy as np,pymorphy3
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from v2.freeze import kind,toks,alignment,TYPES,norm,PAT
from v2.quality_summary import likely_physical
from noisy_channel import Channel
ROOT=Path(__file__).parent
m=pymorphy3.MorphAnalyzer()
@functools.lru_cache(maxsize=400000)
def known(x):return m.word_is_known(x)
channel=Channel()
rank=pickle.loads((ROOT/'v2/ensemble_ranker.pkl').read_bytes())[0];erank=pickle.loads((ROOT/'v2/evidence_ranker.pkl').read_bytes())[0]
def prob(record,model):return dict(zip(record['c'],map(float,model.predict_proba(np.asarray(record['features'],dtype=np.float32))[:,1])))
def load(stage,tags):
 D=ROOT/('v2' if stage=='dev' else 'manual-v3' if stage=='manual' else 'gera-test' if stage=='gera' else 'v3')
 rows={r['id']:r for r in map(json.loads,(D/'frozen_rows.jsonl').open()) if stage!='dev' or r['split']=='dev'}
 def read(name):return {(r['id'],r['i']):r for r in map(json.loads,(D/name).open()) if not r.get('done') and r['id'] in rows}
 base=read('ensemble_candidates.jsonl');e=read('evidence_candidates.jsonl');qdata=[read(t+'_v3_'+stage+'.jsonl') for t in tags if t not in ('sage17','morph','sage17gen')];large=read('sage17-'+stage+'.jsonl') if 'sage17' in tags else None
 for q in qdata:assert set(q)==set(base)&set(e),(len(q),len(base),len(e))
 gen={r['id']:r['patch'] for r in map(json.loads,(D/('sage17-gen-'+stage+'.jsonl')).open())} if 'sage17gen' in tags else None
 if gen is not None:assert set(gen)=={k[0] for k,r in base.items() if not known(r['x'])},(len(gen),len(base))
 if large is not None:assert set(large)=={k for k,r in base.items() if k in e and not known(r['x'])},(len(large),len(base),len(e))
 rr=[]
 for k,r in base.items():
  if k not in e:continue
  if 'morph' in tags:
   from morph_agreement import features as morph_features
   words=toks(rows[k[0]]['source']);prev=words[k[1]-1] if k[1]>0 else '';nxt=words[k[1]+1] if k[1]+1<len(words) else ''
  ev=e[k];p1=prob(r,rank);p2=prob(ev,erank)
  # Valid dictionary words are explicitly protected. Unknown word alternatives remain eligible
  # only when they are exact one-edit proposals. Include every shortlisted alternative.
  if known(r['x']):continue
  cand=set(sorted(p1,key=p1.get,reverse=True)[:5])|set(p2)
  for q in qdata:cand.update(q[k]['opts'][1:])
  if large is not None:cand.update(large[k]['items'])
  for y in sorted(cand):
   if y not in p1 or kind(r['x'],y) not in TYPES:continue
   f=r['features'][r['c'].index(y)];ef=ev['features'][ev['c'].index(y)][-12:] if y in p2 else [-30.,-30.,1.,0.]*2+[0.]*4
   features=list(f)+list(ef)+[p1[y],p2.get(y,0.),p1[y]-max((p for z,p in p1.items() if z!=y),default=0.),p2.get(y,0.)-max((p for z,p in p2.items() if z!=y),default=0.),len(p1),len(p2)]+channel.features(r['x'],y)
   for q in qdata:
    a=q[k];opts=a['opts'];i=opts.index(y) if y in opts else None;v=a['p'][i] if i is not None else 0.;lp=a['logp'][i] if i is not None else -25.;mx=max(p for j,p in enumerate(a['p']) if j!=i)
    features.extend([v,v-mx, max(-25.,min(25.,lp-a['logp'][0])),a['p'][0],int(i is not None and a['chosen']==i),int(a['chosen']==0),int(i is not None)])
   if 'morph' in tags:features.extend(morph_features(r['x'],y,prev,nxt))
   if gen is not None:
    zg=gen[k[0]].get(str(k[1]),'');features.extend([int(zg==y),int(bool(zg))])
   if large is not None:
    l=large[k]['items'];features.extend(l.get(y,[-30.,-30.,1.,0.]*2+[0.]*4)+[int(y in l)])
   rr.append(dict(id=k[0],i=k[1],x=r['x'],y=y,features=features,raw=r['raw'],gold=r['gold']))
 return rows,rr,base,e
def mat(rows,rr):return np.array([r['features'] for r in rr],dtype=np.float32),np.array([r['y']==r['gold'] and r['x']!=r['gold'] for r in rr]),np.array([norm(rows[r['id']]['correction']) for r in rr])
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
def fit(tags):
 rows,rr,_,_=load('dev',tags);F,Y,G=mat(rows,rr);print('dev rows',len(rows),'groups',len({(r['id'],r['i']) for r in rr}),'candidate rows',len(rr),'positive',Y.sum(),flush=True)
 policies=[]
 for name,maker in models().items():
  oof=np.empty(len(Y))
  for tr,va in GroupKFold(n_splits=5).split(F,Y,G):
   clf=maker();clf.fit(F[tr],Y[tr]);oof[va]=clf.predict_proba(F[va])[:,1]
  for valid in (True,False):
   grp=group(rr,oof,valid)
   for t in np.arange(.15,.991,.025):
    a=metrics(rows,grp,float(t));a.update(model=name,threshold=float(t),known_candidate_only=valid)
    policies.append(a)
 qualified=[p for p in policies if p['precision']>=.95 and p.get('correct',0)>=60 and p['clean_damage_rate']<=.002 and all(x['precision']>=.90 for x in p['by_domain'].values() if x.get('changes',0)>=15)]
 best=max(qualified,key=lambda p:(p.get('oov_fixed',0),p['precision'])) if qualified else max([p for p in policies if p.get('correct',0)>=60],key=lambda p:(p['precision'],p.get('oov_fixed',0)))
 clf=models()[best['model']]();clf.fit(F,Y)
 print('DEV GATE',bool(qualified),json.dumps(best,ensure_ascii=False),flush=True)
 label='-'.join(tags) or 'no_llm'
 result={'tags':tags,'dev_gate_met':bool(qualified),'dev':best,'qualified_count':len(qualified),'policies':[{k:v for k,v in p.items() if k not in ('by_domain','by_type')} for p in policies]}
 (ROOT/('v3-fit-'+label+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2));(ROOT/('v3-fit-'+label+'.pkl')).write_bytes(pickle.dumps((clf,best,tags)))
def evaluate(label):
 clf,best,tags=pickle.loads((ROOT/('v3-fit-'+label+'.pkl')).read_bytes())
 rows,rr,base,e=load('test',tags);F=np.array([r['features'] for r in rr],dtype=np.float32)
 a=metrics(rows,group(rr,clf.predict_proba(F)[:,1],best['known_candidate_only']),best['threshold'])
 print('TEST',json.dumps(a,ensure_ascii=False),flush=True)
 oracle=collections.Counter()
 for k,r in base.items():
  if kind(r['x'],r['gold']) in TYPES and not known(r['x']):
   oracle['oov_base_candidate_oracle']+=r['gold'] in r['c']
 for k in {(r['id'],r['i']) for r in rr if r['y']==r['gold'] and r['x']!=r['gold']}:oracle['oov_shortlist_oracle']+=1
 result=json.load(open(ROOT/('v3-fit-'+label+'.json')));result['test']=a;result['oracle']=dict(oracle)
 (ROOT/('v3-evaluated-'+label+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':
 if sys.argv[1]=='fit':fit(sys.argv[2:])
 else:evaluate(sys.argv[2])
