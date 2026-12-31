import json,sys,collections,math,time,pickle
from pathlib import Path
D=Path(__file__).parent
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from freeze import PAT,kind,toks,alignment,TYPES
import pymorphy3,functools
morph=pymorphy3.MorphAnalyzer()
@functools.lru_cache(maxsize=400000)
def known(x):return morph.word_is_known(x)
rows=[json.loads(l) for l in (D/'frozen_rows.jsonl').open()];counts=collections.defaultdict(collections.Counter)
for r in rows:
 a=toks(r['source']);mp=alignment(r['source'],r['correction'])
 for i,y in mp.items():
  k=kind(a[i],y);counts[r['split']][k]+=1
  if k in TYPES and not known(a[i]):counts[r['split']]['oov_'+k]+=1
stage=sys.argv[1] if len(sys.argv)>1 else 'oov'
raw=[json.loads(l) for l in (D/(stage+'_candidates.jsonl')).open()];records=[r for r in raw if not r.get('done')];assert len({r['id'] for r in raw if r.get('done')})==len(rows)
sets=collections.defaultdict(list)
for r in records:sets[r['split']].append(r)
# The prediction policy uses source/candidates only. Labels are only for fitting and evaluation.
def arrays(rr):
 f=[];y=[];offset=[0];groups=[]
 for r in rr:
  f.extend(r['features']);y.extend(int(r['x']!=r['gold'] and z==r['gold']) for z in r['c']);offset.append(len(f));groups.extend([r['id']]*len(r['c']))
 return np.asarray(f,dtype=np.float32),np.asarray(y,dtype=np.uint8),np.array(offset),np.array(groups)

def learner(seed=17):return HistGradientBoostingClassifier(max_iter=130,learning_rate=.075,max_leaf_nodes=19,min_samples_leaf=15,l2_regularization=2.,early_stopping=False,random_state=seed)
def rank(p,z,rr,Fall):
 out=[];features=[];ys=[]
 for r,a,b in zip(rr,z[:-1],z[1:]):
  q=p[a:b];order=np.argsort(q);idx=order[-1];best=r['c'][idx];sec=q[order[-2]] if len(q)>1 else 0
  out.append((r,best,float(q[idx]),float(q[idx]-sec)))
  ft=list(Fall[a+idx]);ft.extend([float(q[idx]),float(sec),float(q[idx]-sec),len(q),int(best==r['r']),int(best==r['s'])]);features.append(ft);ys.append(int(best==r['gold'] and r['x']!=r['gold']))
 return out,np.asarray(features,dtype=np.float32),np.asarray(ys,dtype=np.uint8)
F,Y,Z,G=arrays(sets['train']);print(stage,'train candidates',F.shape,'positives',int(Y.sum()),flush=True)
# Ranker's calibration must see out-of-fold predictions, not fitted training scores.
oof=np.empty(len(Y),dtype=np.float32)
for tr,va in GroupKFold(n_splits=4).split(F,Y,G):
 m=learner();m.fit(F[tr],Y[tr],sample_weight=np.where(Y[tr]>0,3.,1.));oof[va]=m.predict_proba(F[va])[:,1]
rr,Xgate,Ygate=rank(oof,Z,sets['train'],F)
# Gate learns which top-ranked edit is safe, fit on grouped OOF predictions.
gate=make_pipeline(StandardScaler(),LogisticRegression(C=.25,max_iter=500,class_weight=None));gate.fit(Xgate,Ygate)
model=learner();model.fit(F,Y,sample_weight=np.where(Y>0,3.,1.))
def prepare(rr):
 f,y,z,g=arrays(rr);pr=model.predict_proba(f)[:,1];ranked,xf,truth=rank(pr,z,rr,f);pp=gate.predict_proba(xf)[:,1]
 return [(r,b,p,g,float(c)) for (r,b,p,g),c in zip(ranked,pp)]
def metric(ranked,split,source,t,margin=0):
 c=counts[split];out=collections.Counter();by=collections.defaultdict(collections.Counter)
 for r,b,p,g,gatep in ranked:
  if source=='rank':score=p
  elif source=='gate':score=gatep
  elif source=='sage':score=1.0 if r['s']==b else 0.
  else:raise ValueError(source)
  if score<t or g<margin:continue
  k=kind(r['x'],r['gold']);out['changes']+=1;by[k]['changed']+=1
  if r['gold']==b and r['x']!=r['gold']:out['correct']+=1;by[k]['fixed']+=1;out['oov_fixed']+=not known(r['x']) and k in TYPES
  else:out['wrong']+=1;by[k]['wrong']+=1;out['clean_damage']+=k=='same'
 den=sum(c[k] for k in TYPES);oov=sum(c['oov_'+k] for k in TYPES);mech=sum(by[k]['fixed'] for k in TYPES)
 return dict(method=source,threshold=t,margin=margin,changes=out['changes'],correct=out['correct'],wrong=out['wrong'],precision=out['correct']/max(1,out['changes']),clean_damage=out['clean_damage'],clean_total=c['same'],mechanical_fixed=mech,mechanical_total=den,recall=mech/max(1,den),oov_fixed=out['oov_fixed'],oov_total=oov,oov_recall=out['oov_fixed']/max(1,oov),by=by)
dev=prepare(sets['dev']);pol=[]
domain_of={r['id']:r.get('domain_group','unknown') for r in rows}
def domain_precisions(ranked,method,threshold,margin):
 by=collections.defaultdict(collections.Counter)
 for r,b,p,g,gp in ranked:
  score=p if method=='rank' else gp
  if score<threshold or g<margin:continue
  q=by[domain_of[r['id']]];q['n']+=1;q['ok']+=b==r['gold'] and r['x']!=r['gold']
 return {d: [q['ok'],q['n']] for d,q in by.items()}

for src in ('rank','gate'):
 for t in np.linspace(.05,.99,96):
  for g in (0.,.05,.15,.3,.5):pol.append(metric(dev,'dev',src,float(t),g))
feasible=[]
for q in pol:
 if q['precision']<.97 or q['correct']<40 or q['clean_damage']>.002*q['clean_total']:continue
 dp=domain_precisions(dev,q['method'],q['threshold'],q['margin'])
 if any(n>=15 and ok/n<.90 for ok,n in dp.values()):continue
 q['dev_domains']=dp;feasible.append(q)
if feasible:chosen=max(feasible,key=lambda q:(q['mechanical_fixed'],-q['wrong']))
else:chosen=max([q for q in pol if q['correct']>=20],key=lambda q:(q['precision'],q['mechanical_fixed']))
print('DEV_GATE_MET',bool(feasible),'chosen',json.dumps(chosen,ensure_ascii=False),flush=True)
# Also report non-release policy at max F1, chosen exclusively on dev.
f1=lambda q:2*q['precision']*q['recall']/max(1e-10,q['precision']+q['recall'])
explore=max(pol,key=f1);print('dev exploratory F1',json.dumps(explore,ensure_ascii=False),flush=True)
result={'stage':stage,'gate_met_dev':bool(feasible),'dev':chosen,'dev_exploratory':explore,'test':{}}
for split,rr in sets.items():
 if split in ('train','dev'):continue
 a=prepare(rr);v=metric(a,split,chosen['method'],chosen['threshold'],chosen['margin']);alt=metric(a,split,explore['method'],explore['threshold'],explore['margin'])
 oracle=sum(r['gold']!=r['x'] and r['gold'] in r['c'] and kind(r['x'],r['gold']) in TYPES for r in rr)
 result['test'][split]={'safe':v,'exploratory':alt,'oracle':oracle};print(split,'safe',json.dumps(v,ensure_ascii=False),'oracle',oracle,flush=True)
(D/(stage+'_rank_results.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2));(D/(stage+'_ranker.pkl')).write_bytes(pickle.dumps((model,gate,chosen,explore)))
