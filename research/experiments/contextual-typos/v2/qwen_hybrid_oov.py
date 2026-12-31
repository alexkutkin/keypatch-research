"""Combine constrained choice and independent evidence. Fit decision on dev only, grouped OOF calibration."""
import json,collections,pickle,functools,sys,math
from pathlib import Path
D=Path(__file__).parent
from freeze import PAT,kind,toks,alignment,TYPES
import numpy as np,pymorphy3
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
m=pymorphy3.MorphAnalyzer()
@functools.lru_cache(maxsize=400000)
def known(x):return m.word_is_known(x)
rows={r['id']:r for r in map(json.loads,(D/'frozen_rows.jsonl').open())}
qresults=json.load(open(D/'qwen_results.json'));selected=set(qresults['row_ids']);qs={ (q['id'],q['i']):q for q in map(json.loads,(D/'qwen_predictions.jsonl').open()) if q['id'] in selected}
base={ (r['id'],r['i']):r for r in map(json.loads,(D/'ensemble_candidates.jsonl').open()) if not r.get('done') and r['id'] in selected}
evidence={ (r['id'],r['i']):r for r in map(json.loads,(D/'evidence_candidates.jsonl').open()) if not r.get('done') and r['id'] in selected}
rank,gate,_,_=pickle.loads((D/'evidence_ranker.pkl').read_bytes());rank2,_,_,_=pickle.loads((D/'ensemble_ranker.pkl').read_bytes())

def pred_map(records,model):
 allrows=list(records.values());F=np.asarray([f for r in allrows for f in r['features']],dtype=np.float32);p=model.predict_proba(F)[:,1];off=0;out={}
 for r in allrows:
  n=len(r['c']);pr=p[off:off+n];off+=n;out[r['id'],r['i']]=dict(zip(r['c'],map(float,pr)))
 return out
p1=pred_map(evidence,rank);p2=pred_map(base,rank2)
records=[]
for k,q in qs.items():
 r=evidence[k];b=base[k];ps=p1[k];ps2=p2[k];best=max(ps,key=ps.get);max2=max(ps2,key=ps2.get);cand={best}
 if q['choice']!=0:cand.add(q['selected'])
 # Evaluate an independently ranked candidate and constrained LLM alternative; do not generate words here.
 for y in sorted(cand):
  idx=b['c'].index(y);f=b['features'][idx];ep=ps.get(y,0.);rp=ps2[y];rank_gap=ep-max([p for z,p in ps.items() if z!=y],default=0.)
  # Compact, human-interpretable model agreement features; no labels from test.
  feat=[ep,rp,rank_gap,int(best==y),int(max2==y),int(q['choice']!=0 and q['selected']==y),q['prob'] if q['selected']==y else 0.,max(-4,min(4,q['margin'])) if q['selected']==y else 0.,int(q['choice']==0),q['prob'] if q['choice']==0 else 0.,int(r['s']==y),int(r['r']==y),int(known(r['x'])),int(known(y)),f[3],f[12],f[13],f[28],f[26],int(len(y)!=len(r['x']))]
  records.append({'id':q['id'],'split':q['split'],'i':q['i'],'x':r['x'],'gold':r['gold'],'candidate':y,'f':feat})
sets=collections.defaultdict(list)
for r in records:sets[r['split']].append(r)
counts=collections.defaultdict(collections.Counter)
for id in selected:
 r=rows[id]
 for i,y in alignment(r['source'],r['correction']).items():
  x=toks(r['source'])[i];k=kind(x,y);counts[r['split']][k]+=1
  if k in TYPES and not known(x):counts[r['split']]['oov_'+k]+=1

def matrix(rr):return np.array([r['f'] for r in rr],dtype=np.float32),np.array([int(r['x']!=r['gold'] and r['candidate']==r['gold']) for r in rr]),np.array([r['id'] for r in rr])
def classifier():return make_pipeline(StandardScaler(),LogisticRegression(C=.12,max_iter=500))
F,Y,G=matrix(sets['dev']);oof=np.empty(len(Y));
for tr,va in GroupKFold(n_splits=4).split(F,Y,G):
 clf=classifier();clf.fit(F[tr],Y[tr]);oof[va]=clf.predict_proba(F[va])[:,1]
clf=classifier();clf.fit(F,Y)
def best_groups(rr,p):
 out={}
 for r,v in zip(rr,p):
  k=r['id'],r['i']
  if k not in out or v>out[k][1]:out[k]=(r,float(v))
 return out

def measure(group,split,t):
 d=collections.Counter();by=collections.defaultdict(collections.Counter)
 for r,p in group.values():
  if p<t or known(r['x']) or not known(r['candidate']):continue
  k=kind(r['x'],r['gold']); d['changes']+=1
  if r['candidate']==r['gold'] and r['x']!=r['gold']:d['correct']+=1;by[k]['fixed']+=1;d['oov_fixed']+=not known(r['x']) and k in TYPES
  else:d['wrong']+=1;by[k]['wrong']+=1;d['clean_damage']+=k=='same'
 c=counts[split]; mech=sum(by[k]['fixed'] for k in TYPES);den=sum(c[k] for k in TYPES);oov=sum(c['oov_'+k] for k in TYPES)
 return dict(threshold=t,changes=d['changes'],correct=d['correct'],wrong=d['wrong'],precision=d['correct']/max(1,d['changes']),clean_damage=d['clean_damage'],clean_total=c['same'],mechanical_fixed=mech,mechanical_total=den,recall=mech/max(1,den),oov_fixed=d['oov_fixed'],oov_total=oov,oov_recall=d['oov_fixed']/max(1,oov),by=by)
dev=best_groups(sets['dev'],oof);pol=[measure(dev,'dev',float(t)) for t in np.linspace(.05,.99,95)];ok=[q for q in pol if q['precision']>=.95 and q['correct']>=20 and q['clean_damage']<=.002*q['clean_total']]
q=max(ok,key=lambda q:(q['mechanical_fixed'],-q['wrong'])) if ok else max([q for q in pol if q['correct']>=10],key=lambda q:(q['precision'],q['mechanical_fixed']));print('OOF DEV',bool(ok),json.dumps(q,ensure_ascii=False),flush=True);result={'gate_met_dev':bool(ok),'dev':q,'test':{}}
for split,rr in sets.items():
 if split=='dev':continue
 f,_,_=matrix(rr);p=clf.predict_proba(f)[:,1];a=measure(best_groups(rr,p),split,q['threshold']);result['test'][split]=a;print(split,json.dumps(a,ensure_ascii=False),flush=True)
(D/'hybrid_qwen_oov_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));(D/'hybrid_oov_gate.pkl').write_bytes(pickle.dumps((clf,q)))
