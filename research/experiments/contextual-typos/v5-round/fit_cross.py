"""Cross encoder + grouped, source-only edit gate. Development-only policy selection.
Test labels enter only the locked evaluator. Unaligned changes count wrong.
"""
import json,sys,collections,pickle,math
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold
from metrics_v4 import ROOT,models,group,metrics,known,kind,TYPES,norm,likely_physical
from noisy_channel import Channel
channel=Channel()
rank=pickle.loads((ROOT/'oov_ranker.pkl').read_bytes())[0]
def load(stage,epoch,large=False):
 d=ROOT/('dev-full' if stage=='dev' else 'train-full' if stage=='train' else 'gera-test' if stage=='gera' else 'manual-v5' if stage=='manual' else 'v5')
 rows={r['id']:r for r in map(json.loads,(d/'frozen_rows.jsonl').open())}
 rec={(r['id'],r['i']):r for r in map(json.loads,(d/'ensemble_candidates.jsonl').open()) if not r.get('done')}
 cross=collections.defaultdict(dict)
 for r in map(json.loads,(ROOT/('cross_encoder_'+stage+'_epoch'+str(epoch)+'.jsonl')).open()):cross[r['id'],r['i']][r['candidate']]=r['p']
 gen={}
 if large:gen={r["id"]:r["patch"] for r in map(json.loads,(d/("sage17-gen-"+stage+".jsonl")).open())}
 rr=[]
 for k,r in rec.items():
  if known(r['x']) or k not in cross:continue
  p=dict(zip(r['c'],rank.predict_proba(np.asarray(r['features'],dtype=np.float32))[:,1]));c=cross[k]
  for y,v in c.items():
   if y not in p or kind(r['x'],y) not in TYPES:continue
   f=r['features'][r['c'].index(y)]
   feats=list(f)+[float(p[y]),float(p[y]-max((z for a,z in p.items() if a!=y),default=0)),float(v),float(v-max((z for a,z in c.items() if a!=y),default=0)),len(c),len(p)]+channel.features(r['x'],y)
   if large:
    z=gen.get(k[0],{}).get(str(k[1]),"");feats.extend([int(z==y),int(bool(z))])
   rr.append(dict(id=k[0],i=k[1],x=r['x'],y=y,raw=r['raw'],gold=r['gold'],features=feats,p=float(v),prior=float(p[y])))
 return rows,rr
def mat(rows,rr):return np.array([r['features'] for r in rr],dtype=np.float32),np.array([r['y']==r['gold'] and r['x']!=r['gold'] for r in rr]),np.array([norm(rows[r['id']]['correction']) for r in rr])
def collect(rows,rr,p,model,epoch,large=False):
 out=[]
 for valid in (True,False):
  for physical in (False,True):
   mask=[i for i,r in enumerate(rr) if not physical or likely_physical(r["x"],r["y"])]
   grp=group([rr[i] for i in mask],np.asarray(p)[mask],valid)
   for t in np.arange(.15,.991,.025):
    a=metrics(rows,grp,float(t));a.update(model=model,epoch=epoch,threshold=float(t),known_candidate_only=valid,large=large,physical_only=physical);out.append(a)
 return out
def fit():
 allpol=[];data={}
 for epoch,large in [(e,l) for e in range(4) if (ROOT/("cross_encoder_dev_epoch"+str(e)+".jsonl")).exists() for l in ([False,True] if (ROOT/"dev-full/sage17-dev-complete").exists() else [False])]:
  rows,rr=load("dev",epoch,large);F,Y,G=mat(rows,rr);data[epoch,large]=(rows,rr,F,Y,G)
  print('epoch',epoch,'rows',len(rows),'groups',len({(r['id'],r['i']) for r in rr}),'candidate rows',len(rr),'positive',Y.sum(),flush=True)
  for method in ('p','prior'):allpol+=collect(rows,rr,np.array([r[method] for r in rr]),method,epoch,large)
  for name,maker in models().items():
   for nc in (False,True):
    if nc and epoch!=0:continue
    X=np.delete(F,[35,36],axis=1) if nc else F
    oof=np.empty(len(Y))
    for tr,va in GroupKFold(n_splits=5).split(X,Y,G):
     model=maker();model.fit(X[tr],Y[tr]);oof[va]=model.predict_proba(X[va])[:,1]
    allpol+=collect(rows,rr,oof,name+('_nocross' if nc else ''),epoch,large)
 qualified=[p for p in allpol if p['precision']>=.95 and p.get('correct',0)>=60 and p['clean_damage_rate']<=.002 and all(x['precision']>=.90 for x in p['by_domain'].values() if x.get('changes',0)>=15)]
 best=max(qualified,key=lambda p:(p.get('oov_fixed',0),p['precision'])) if qualified else max([p for p in allpol if p.get('correct',0)>=60],key=lambda p:(p['precision'],p.get('oov_fixed',0)))
 # Also record best recall with precision>=.90, and maximum F1 exploratory.
 q90=[a for a in allpol if a['precision']>=.90 and a.get('correct',0)>=60]
 result={'gate_met_dev':bool(qualified),'selected':best,'qualified_count':len(qualified),'physical_best_95':max(qualified,key=lambda a:a["physical_recall"]) if qualified else None,'max_recall_90':max(q90,key=lambda a:a['oov_recall']) if q90 else None,'max_f1':max(allpol,key=lambda a:2*a['precision']*a['oov_recall']/max(1e-10,a['precision']+a['oov_recall']))}
 model=None
 name=best['model'].removesuffix('_nocross')
 if name in models():
  _,_,F,Y,_=data[best['epoch'],best['large']];model=models()[name]();model.fit(np.delete(F,[35,36],axis=1) if best['model'].endswith('_nocross') else F,Y)
 (ROOT/'cross_policy.pkl').write_bytes(pickle.dumps((model,best)))
 (ROOT/'cross_fit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 for label,pol in [('physical',result.get('physical_best_95')),('balanced',result.get('max_recall_90'))]:
  if not pol:continue
  name=pol['model'].removesuffix('_nocross');clf=None
  if name in models():
   _,_,F,Y,_=data[pol['epoch'],pol['large']];clf=models()[name]();clf.fit(np.delete(F,[35,36],axis=1) if pol['model'].endswith('_nocross') else F,Y)
  (ROOT/('cross_policy_'+label+'.pkl')).write_bytes(pickle.dumps((clf,pol)))
 print('SELECTED',json.dumps(result,ensure_ascii=False),flush=True)
def evaluate(stage,label='selected'):
 model,best=pickle.loads((ROOT/('cross_policy.pkl' if label=='selected' else 'cross_policy_'+label+'.pkl')).read_bytes());rows,rr=load(stage,best['epoch'],best['large'])
 F=np.array([r['features'] for r in rr],np.float32)
 if best['model'].endswith('_nocross'):F=np.delete(F,[35,36],axis=1)
 p=model.predict_proba(F)[:,1] if model is not None else np.array([r[best['model']] for r in rr])
 mask=[i for i,r in enumerate(rr) if not best.get("physical_only",False) or likely_physical(r["x"],r["y"])]
 grp=group([rr[i] for i in mask],np.asarray(p)[mask],best["known_candidate_only"])
 a=metrics(rows,grp,best['threshold'])
 if stage=='manual':
  from v2.freeze import PAT
  exact=0
  for rid,r in rows.items():
   src=r['source'];spans=list(PAT.finditer(src));patches=[]
   for (rrid,i),(q,p) in grp.items():
    if rrid==rid and p>=best['threshold']:
     y=q['y'].capitalize() if spans[i].group().istitle() else q['y'];patches.append((spans[i].start(),spans[i].end(),y))
   for x,z,y in sorted(patches,reverse=True):src=src[:x]+y+src[z:]
   exact+=src==r['correction']
  a['exact_manual_rows']=exact;a['manual_rows']=len(rows)
 (ROOT/('cross_evaluated_'+stage+('' if label=='selected' else '_'+label)+'.json')).write_text(json.dumps(a,ensure_ascii=False,indent=2));print('EVAL',stage,json.dumps(a,ensure_ascii=False),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='fit':fit()
 else:evaluate(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'selected')
