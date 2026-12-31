"""Reproduce V4 physical policy with the recorded hyperparameters and check a
narrow Qwen binary verifier on primary abstentions; never tune on V5."""
import json,pickle,sys,collections,hashlib
import numpy as np
from fit_cross import ROOT,load,mat,group,metrics,models,likely_physical,known
from v2.freeze import PAT
from pathlib import Path
POLICY=json.load(open(ROOT/'cross_fit_ref.json'))['physical_best_95']
EPOCH=POLICY['epoch']
def primary(stage):
 rows,rr=load(stage,EPOCH,True)
 F=np.asarray([r['features'] for r in rr],np.float32)
 model=pickle.loads((ROOT/'physical_v5_reproduction.pkl').read_bytes())
 p=model.predict_proba(F)[:,1]
 mask=[i for i,r in enumerate(rr) if likely_physical(r['x'],r['y'])]
 grp=group([rr[i] for i in mask],p[mask],POLICY['known_candidate_only'])
 chosen={k:(r,1.) for k,(r,p) in grp.items() if p>=POLICY['threshold']}
 return rows,chosen
def eligibility(stage,rows,base):
 d=ROOT/('dev-full' if stage=='dev' else 'manual-v5' if stage=='manual' else 'v5')
 preds={ (r['id'],r['i']):r for r in map(json.loads,(d/('qwen4_duplicate_'+stage+'.jsonl')).open())}
 rec={ (r['id'],r['i']):r for r in map(json.loads,(d/'ensemble_candidates.jsonl').open()) if not r.get('done')}
 out={}
 for k,p in preds.items():
  if k in base:continue
  r=rec[k];y=p['candidate']
  # Independent source-only validation: candidate must be known, raw unknown
  # and there is exactly one dictionary candidate deleting a repeated consonant.
  c=[z for z,f in zip(r['c'],r['features']) if f[11] and f[3] and len(z)==len(r['x'])-1]
  assert not known(r['x']) and r['raw'].islower() and c==[y] and len(y)>=3
  ch=next((r['x'][i] for i in range(len(r['x'])) if r['x'][:i]+r['x'][i+1:]==y),'')
  assert ch and ch not in 'аеёиоуыэюя'
  out[k]=(dict(y=y),p['choice'],p['p'],r['features'][0][12])
 return out
def add(base,elig,threshold,rare_only=False):
 q=dict(base)
 for k,(r,choice,p,rawfreq) in elig.items():
  if rare_only and rawfreq>0:continue
  if threshold is None or choice==1 and p>=threshold:q[k]=(r,1.)
 return q
def exact_manual(rows,g):
 n=0
 for rid,r in rows.items():
  s=r['source'];spans=list(PAT.finditer(s));patch=[]
  for (rrid,i),(q,p) in g.items():
   if rrid!=rid:continue
   y=q['y'].capitalize() if spans[i].group().istitle() else q['y'];patch.append((spans[i].start(),spans[i].end(),y))
  for x,z,y in sorted(patch,reverse=True):s=s[:x]+y+s[z:]
  n+=s==r['correction']
 return n
def summary(stage,rows,base,elig,threshold,rare_only=False):
 q=add(base,elig,threshold,rare_only)
 a=metrics(rows,base,.5);b=metrics(rows,q,.5);r=metrics(rows,add(base,elig,None),.5)
 d={'stage':stage,'primary':a,'fallback':b,'rule_only_diagnostic':r,'threshold':threshold,'rare_only':rare_only,'eligible_abstentions':len(elig),'additional_changes':len(q)-len(base),'additional_correct':b.get('correct',0)-a.get('correct',0),'additional_wrong':b.get('wrong',0)-a.get('wrong',0)}
 if stage=='manual':d.update(base_exact=exact_manual(rows,base),fallback_exact=exact_manual(rows,q),rows=len(rows))
 return d
def fit():
 rows,rr=load('dev',EPOCH,True);F,Y,G=mat(rows,rr)
 m=models()[POLICY['model']]();m.fit(F,Y)
 (ROOT/'physical_v5_reproduction.pkl').write_bytes(pickle.dumps(m))
 (ROOT/'physical_v5_policy_tuple.pkl').write_bytes(pickle.dumps((m,POLICY)))
 rows,base=primary('dev');elig=eligibility('dev',rows,base)
 # Fixed prior threshold .7, declared before fresh test. More permissive
 # rule-only and high thresholds are dev diagnostics, not selected on test.
 options=[summary('dev',rows,base,elig,.7,r) for r in (False,True)]
 # Require zero extra dev errors and at least one incremental correct edit;
 # if no policy qualifies, retain anchored .7/rare guard as an experimental policy only.
 qualified=[a for a in options if a['additional_wrong']==0 and a['additional_correct']>0 and a['fallback']['precision']>=.95]
 selected=max(qualified,key=lambda a:(a['additional_correct'],a['rare_only'])) if qualified else options[1]
 result={'primary_recipe':POLICY,'dev_selected':selected,'dev_options':options,'fallback_gate_met_dev':bool(qualified)}
 (ROOT/'fallback_v5_dev.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 print('DEV_SELECTED',json.dumps(result,ensure_ascii=False),flush=True)
def evaluate(stage):
 conf=json.load(open(ROOT/'fallback_v5_dev.json'))
 t=conf['dev_selected']['threshold'];rows,base=primary(stage);elig=eligibility(stage,rows,base)
 d=summary(stage,rows,base,elig,t,conf['dev_selected']['rare_only'])
 (ROOT/('fallback_v5_'+stage+'.json')).write_text(json.dumps(d,ensure_ascii=False,indent=2));print('EVAL',stage,json.dumps(d,ensure_ascii=False),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='fit':fit()
 else:evaluate(sys.argv[1])
