"""Conservative recheck when primary abstains: independent constrained LLM.
Threshold/guard choices only on v2 dev OOF, freeze before any v3 test scoring.
"""
import json,pickle,sys,collections,numpy as np
from sklearn.model_selection import GroupKFold
from fit_v3 import ROOT,load,mat,group,metrics,models,known
from v2.freeze import kind,TYPES
def fallbacks(stage,base):
 D=ROOT/('v2' if stage=='dev' else 'manual-v3' if stage=='manual' else 'gera-test' if stage=='gera' else 'v3')
 q={(r['id'],r['i']):r for r in map(json.loads,(D/('qwen_v3_'+stage+'.jsonl')).open())}
 # Only require Qwen where a deterministic pre-filter can lead to fallback.
 out={}
 for k,r in base.items():
  if known(r['x']):continue
  eligible=any(known(y) and (y==r['s'] or (f[3] and len(y)==len(r['x'])-1)) for y,f in zip(r['c'],r['features']))
  if not eligible:continue
  if k not in q:raise ValueError(('missing required fallback',k))
  a=q[k];y=a['opts'][a['chosen']]
  if y not in r['c'] or not known(y):continue
  ft=r['features'][r['c'].index(y)];typ=kind(r['x'],y)
  dp=bool(ft[3] and typ=='extra')
  s=(y==r['s']);rsp=(y==r['r'])
  out[k]=({'id':k[0],'i':k[1],'x':r['x'],'y':y,'raw':r['raw']},a['p'][a['chosen']],typ,dp,s,rsp)
 return out
def duplicate(stage,base):
 D=ROOT/('v2' if stage=='dev' else 'manual-v3' if stage=='manual' else 'gera-test' if stage=='gera' else 'v3')
 out={}
 for q in map(json.loads,(D/('qwen4_duplicate_'+stage+'.jsonl')).open()):
  k=q['id'],q['i'];r=base[k];y=q['candidate'];out[k]=({'id':k[0],'i':k[1],'x':r['x'],'y':y,'raw':r['raw']},q['p'],q['choice'])
 return out
def combine(primary,t,fb,policy,dups):
 g={k:(r,1.) for k,(r,p) in primary.items() if p>=t}
 for k,(r,p,typ,dup,s,rsp) in fb.items():
  if k in g:continue
  if (dup and p>=policy['repeat_prob']) or (s and typ in ('missing','extra','swap') and p>=policy['s_prob']) or (s and rsp and typ=='substitution' and p>=policy['sub_prob']):
   g[k]=(r,1.)
 for k,(r,p,c) in dups.items():
  if k not in g and c==1 and p>=policy['duplicate_verifier']:g[k]=(r,1.)
 return g
def fit(tags):
 rows,rr,base,_=load('dev',tags);X,Y,G=mat(rows,rr);fb=fallbacks('dev',base);dups=duplicate('dev',base)
 # Fixed primary family: HGB as it performed best in earlier dev-only analysis.
 maker=models()['logistic_c01'];oof=np.empty(len(Y))
 for tr,va in GroupKFold(n_splits=5).split(X,Y,G):
  clf=maker();clf.fit(X[tr],Y[tr]);oof[va]=clf.predict_proba(X[va])[:,1]
 primary=group(rr,oof,True)
 policies=[]
 for t in np.arange(.45,.951,.025):
  for rp,sp,subp in [(.0,.0,1.1),(.4,.0,1.1),(.0,.5,1.1),(.5,.5,.75),(.0,.0,.75),(.0,.0,.5),(.0,.5,.9),(.0,1.1,1.1),(1.1,1.1,1.1)]:
   for dp in (.7,):
    policy={'repeat_prob':rp,'s_prob':sp,'sub_prob':subp,'duplicate_verifier':dp};grp=combine(primary,float(t),fb,policy,dups);a=metrics(rows,grp,.5);a.update(threshold=float(t),fallback=policy);policies.append(a)
 qual=[p for p in policies if p['precision']>=.95 and p.get('correct',0)>=60 and p['clean_damage_rate']<=.002 and all(x['precision']>=.9 for x in p['by_domain'].values() if x.get('changes',0)>=15)]
 best=max(qual,key=lambda p:(p.get('oov_fixed',0),p['precision'])) if qual else max([p for p in policies if p.get('correct',0)>=60],key=lambda p:(p['precision'],p.get('oov_fixed',0)))
 clf=maker();clf.fit(X,Y);label='-'.join(tags) or 'no_llm'
 print('CASCADE DEV',bool(qual),json.dumps(best,ensure_ascii=False),flush=True)
 (ROOT/('v3-cascade-duplicate70log-'+label+'.json')).write_text(json.dumps({'dev_gate_met':bool(qual),'dev':best,'tags':tags,'qualified_count':len(qual)},ensure_ascii=False,indent=2));(ROOT/('v3-cascade-duplicate70log-'+label+'.pkl')).write_bytes(pickle.dumps((clf,best,tags)))
def eval(label,stage):
 clf,best,tags=pickle.loads((ROOT/('v3-cascade-duplicate70log-'+label+'.pkl')).read_bytes());rows,rr,base,_=load(stage,tags);x=np.array([r['features'] for r in rr],dtype=np.float32);prim=group(rr,clf.predict_proba(x)[:,1],True);g=combine(prim,best['threshold'],fallbacks(stage,base),best['fallback'],duplicate(stage,base))
 if stage=='test':
  a=metrics(rows,g,.5);print('CASCADE TEST',json.dumps(a,ensure_ascii=False),flush=True);result=json.load(open(ROOT/('v3-cascade-duplicate70log-'+label+'.json')));result['test']=a;(ROOT/('v3-cascade-duplicate70log-evaluated-'+label+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2))
 else:
  from v2.freeze import PAT
  patches=collections.defaultdict(list)
  for (rid,i),(r,p) in g.items():
   m=list(PAT.finditer(rows[rid]['source']))[i];y=r['y'].capitalize() if r['raw'].istitle() else r['y'];patches[rid].append((m.start(),m.end(),y))
  for rid,r in rows.items():
   s=r['source'];out=s
   for a,b,y in sorted(patches[rid],reverse=True):out=out[:a]+y+out[b:]
   print(s,'=>',out)
if __name__=='__main__':
 if sys.argv[1]=='fit':fit(sys.argv[2:])
 else:eval(sys.argv[2],sys.argv[1])
