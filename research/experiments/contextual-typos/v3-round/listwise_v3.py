"""Listwise conditional-logit: one outcome per word, including explicit KEEP.
Fit and select on v2 dev grouped folds, never on v3.
"""
import numpy as np,json,sys,pickle,collections
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from fit_v3 import ROOT,load,mat,group,metrics,known
def pack(rr):
 g=collections.defaultdict(list)
 for i,r in enumerate(rr):g[r['id'],r['i']].append(i)
 return list(g.values())
def fitlist(X,Y,rr,C):
 sc=StandardScaler().fit(X);A=np.column_stack([sc.transform(X),np.ones(len(X))]);groups=pack(rr)
 # group arrays include implicit keep at logit zero; absent correct proposal labels keep
 Ix=np.full((len(groups),max(map(len,groups))),-1,dtype=int);target=np.full(len(groups),-1,dtype=int)
 for i,ix in enumerate(groups):
  Ix[i,:len(ix)]=ix
  pos=[k for k in ix if Y[k]]
  if pos:target[i]=pos[0]
 mask=Ix>=0;safe=np.maximum(Ix,0);G=A[safe]*mask[:,:,None]
 def fn(w):
  scores=np.einsum('gnd,d->gn',G,w);scores[~mask]=-1e9
  logits=np.column_stack([np.zeros(len(groups)),scores]);den=logsumexp(logits,axis=1)
  pos=target>=0;loss=den.sum()-A[target[pos]].dot(w).sum()+.5/C*(w[:-1]@w[:-1])
  prob=np.exp(scores-den[:,None])*mask
  grad=np.einsum('gn,gnd->d',prob,G)-A[target[pos]].sum(axis=0);grad[:-1]+=w[:-1]/C
  return loss,grad
 z=minimize(fn,np.zeros(A.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':200,'ftol':1e-8})
 return sc,z.x
def predict(model,X,rr):
 sc,w=model;A=np.column_stack([sc.transform(X),np.ones(len(X))]);out=np.zeros(len(X))
 for ix in pack(rr):
  v=A[ix]@w;out[ix]=np.exp(v-logsumexp(np.r_[0.,v]))
 return out
def fit(tags):
 rows,rr,_,_=load('dev',tags);X,Y,G=mat(rows,rr);pol=[]
 for C in (.05,.2,1.):
  oof=np.empty(len(Y))
  for tr,va in GroupKFold(n_splits=5).split(X,Y,G):
   model=fitlist(X[tr],Y[tr],[rr[i] for i in tr],C)
   oof[va]=predict(model,X[va],[rr[i] for i in va])
  for valid in (True,False):
   grp=group(rr,oof,valid)
   for t in np.arange(.15,.991,.025):
    a=metrics(rows,grp,float(t));a.update(C=C,threshold=float(t),known_candidate_only=valid);pol.append(a)
 qual=[p for p in pol if p['precision']>=.95 and p.get('correct',0)>=60 and p['clean_damage_rate']<=.002 and all(x['precision']>=.9 for x in p['by_domain'].values() if x.get('changes',0)>=15)]
 best=max(qual,key=lambda p:(p.get('oov_fixed',0),p['precision'])) if qual else max([p for p in pol if p.get('correct',0)>=60],key=lambda p:(p['precision'],p.get('oov_fixed',0)))
 model=fitlist(X,Y,rr,best['C']);label='-'.join(tags) or 'no_llm'
 print('LISTWISE DEV',bool(qual),json.dumps(best,ensure_ascii=False),flush=True)
 (ROOT/('v3-listwise-'+label+'.json')).write_text(json.dumps({'dev_gate_met':bool(qual),'dev':best,'tags':tags,'qualified_count':len(qual)},ensure_ascii=False,indent=2));(ROOT/('v3-listwise-'+label+'.pkl')).write_bytes(pickle.dumps((model,best,tags)))
def eval(label):
 model,best,tags=pickle.loads((ROOT/('v3-listwise-'+label+'.pkl')).read_bytes());rows,rr,_,_=load('test',tags);X=np.array([r['features'] for r in rr],dtype=np.float32);a=metrics(rows,group(rr,predict(model,X,rr),best['known_candidate_only']),best['threshold'])
 print('LISTWISE TEST',json.dumps(a,ensure_ascii=False),flush=True)
 result=json.load(open(ROOT/('v3-listwise-'+label+'.json')));result['test']=a;(ROOT/('v3-listwise-evaluated-'+label+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':
 if sys.argv[1]=='fit':fit(sys.argv[2:])
 else:eval(sys.argv[2])
