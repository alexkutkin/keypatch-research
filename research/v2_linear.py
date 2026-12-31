"""Fit noisy-channel style linear ranking weights on validation only.
Compare both best-recall and high-precision policies, using no test labels for selection."""
import numpy as np, json, time
from pathlib import Path
from scipy.optimize import differential_evolution
import lightgbm as lgb
import bench as b
import v2_bench as v
from v2_resume import load,metrics
V=Path(__file__).parent/'v2'
def features(X):
    # Explicit features, all computed on observed text and candidate.
    f=X[:,3];fc=X[:,4]
    orig=X[:,0];layout=X[:,1];ed=X[:,2]
    # Soft case preservation. At sentence start, favor titlecase only for changed words.
    case=X[:,54];start=X[:,57];title=X[:,51];rawtitle=X[:,47];after=X[:,58]
    # weighted log-counts from clean corpus; BERT average masked log probabilities
    # context raw score and word frequency. No access to gold.
    return np.column_stack([f,orig,layout,ed,X[:,37],X[:,43],X[:,61]*orig,X[:,60],X[:,9],X[:,22]+X[:,23]+X[:,24],X[:,-3],X[:,8],case,(start+after*.25)*title*(1-orig),rawtitle*(1-title),X[:,41],X[:,62]**.3*orig]).astype('float32')
def group_arrays(g):
    starts=np.array([a for a,z,*_ in g],int); ends=np.array([z for a,z,*_ in g],int)
    rawcorrect=np.array([w==gold for a,z,w,gold,k,vs in g])
    correct=np.zeros(ends[-1],bool)
    for a,z,w,gold,k,vs in g:
        if gold in vs:correct[a+vs.index(gold)]=1
    groupid=np.repeat(np.arange(len(g)),ends-starts)
    return starts,ends,rawcorrect,correct,groupid
def evaluate(scores,arr,margin=0):
    starts,ends,rc,corr,gi=arr
    mx=np.maximum.reduceat(scores,starts)
    # First occurrence of argmax; identity ordered first.
    at=np.where(scores==mx[gi],np.arange(len(scores)),len(scores))
    chosen=np.minimum.reduceat(at,starts)
    do=(chosen!=starts)&((mx-scores[starts])>=margin)
    correct=corr[chosen]
    fix=int((do&~rc&correct).sum());dam=int((do&rc).sum());change=int(do.sum())
    wrong=change-fix
    return fix/max(1,(~rc).sum()),fix/max(1,change),dam/max(1,rc.sum()),fix,dam,wrong
def main():
    data={s:load(s) for s in ['val','oldtest','fresh']}
    lens={s:json.loads((V/f'{s}_lengths.json').read_text()) for s in data}
    fx={s:features(X) for s,(X,y,g) in data.items()}
    ga={s:group_arrays(g) for s,(X,y,g) in data.items()}
    r=json.loads((V/'metrics.json').read_text())
    # If available, include full ranker as an ensemble signal. Scale it from observed scores.
    for n in ['boosted','boosted_bert','full_bert']:
        p=V/f'{n}.txt'
        if not p.exists():continue
        model=lgb.Booster(model_file=str(p))
        for s,(X,y,g) in data.items():
            f=model.predict(X[:,:model.num_feature()]).astype(np.float32)
            fx[s]=np.column_stack([fx[s],f])
    # Frequency weight fixed at 1 for identifiability. Restrict signs of channel penalties.
    bounds=[(.0,4.),(-3.,.1),(-4.,.1),(0.,3.),(0.,2.),(0.,2.),(0.,1.5),(0.,1.5),(0.,1.),(0.,1.4),(0.,1.5),(0.,2.),(0.,1.5),(-2.,0.),(-3.,0.),(0.,.5)]
    while len(bounds)<fx['val'].shape[1]-1:bounds.append((0.,2.))
    # Fit weight vector on validation. Strongly penalize damage and wrong edits.
    F=fx['val'];arr=ga['val']
    def obj(w):
        s=F@np.asarray([1.,*w],np.float32)
        rec,prec,dam,*_=evaluate(s,arr)
        # maximize recall with costs on precision and clean edits. All parameters use validation.
        return -(rec + .45*prec - 5*dam)
    t=time.perf_counter();opt=differential_evolution(obj,bounds,maxiter=17,popsize=7,tol=.001,seed=123,polish=False,updating='immediate',workers=1)
    w=np.array([1.,*opt.x],np.float32)
    print('optimized',time.perf_counter()-t,'score',-opt.fun,'weights',w.tolist(),flush=True)
    scores={s:f@w for s,f in fx.items()}
    X,y,g=data['val'];policies=v.tune(scores['val'],g,[range(n) for n in lens['val']],X)
    r['methods']['noisy_channel_ensemble']={'weights':w.tolist(),'train_time':time.perf_counter()-t,'policies':{}}
    for target,c in policies.items():
        po={'val':c['val'],'params':{k:x for k,x in c.items() if k!='val'}}
        r['methods']['noisy_channel_ensemble']['policies'][target]=po
        for s in ['oldtest','fresh']:
            X,y,g=data[s];p=v.predict(scores[s],g,c['margin'],c['gap'],c['guard_known'],X);po[s]=metrics(p,g,lens[s]);print(target,s,po[s],flush=True)
    (V/'metrics.json').write_text(json.dumps(r,ensure_ascii=False,indent=2));np.save(V/'linear_weights.npy',w)
if __name__=='__main__':main()
