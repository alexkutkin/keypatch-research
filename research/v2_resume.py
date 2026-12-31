"""Memory-efficient continuation after features are generated (no additional data/labels)."""
import json,time,sys
from pathlib import Path
import numpy as np
import lightgbm as lgb
import bench as b
import v2_bench as v
V=Path(__file__).parent/'v2'
def load(s):
    f=np.load(V/f'{s}_features.npz')
    return f['X'],f['y'],json.loads((V/f'{s}_groups.json').read_text())
def metrics(p,g,lens):
    return b.metrics(p,g,[range(n) for n in lens])
def main():
    X,y,g=load('train')
    # Preserve gold and original, choose up to 15 challenging negatives on a fixed heuristic.
    select=[];sz=[]
    for a,z,w,gold,k,vs in g:
        if z-a<=1 or gold not in vs:continue
        row=X[a:z]
        # Base score plus contextual feature, all independent of target label.
        q=row[:,3]-1.25*row[:,1]-1.3*row[:,2]+.3*row[:,-3]
        ix=np.argpartition(q,-min(15,len(q)))[-min(15,len(q)):]
        inds=sorted(set([0,vs.index(gold),*ix.tolist()]))
        select.extend(a+i for i in inds);sz.append(len(inds))
    Xi=X[select];yi=y[select];del X,y,g,select
    print('sampled',Xi.shape,len(sz),flush=True)
    data={s:load(s) for s in ['val','oldtest','fresh']}
    lens={s:json.loads((V/f'{s}_lengths.json').read_text()) for s in data}
    result={'dictionary_words':672113,'methods':{},'sources':{'corpus':'Tatoeba CC BY 2.0 FR','model':'cointegrated/rubert-tiny'}}
    for s,(X,y,g) in data.items():
        result.setdefault('oracle',{})[s]=sum(w!=gold and gold in vs for a,z,w,gold,k,vs in g)/sum(w!=gold for a,z,w,gold,k,vs in g)
    for name in ['boosted','boosted_bert']:
        dim=Xi.shape[1] if name=='boosted_bert' else Xi.shape[1]-3
        t=time.perf_counter()
        m=lgb.LGBMRanker(objective='lambdarank',n_estimators=180,learning_rate=.07,num_leaves=31,min_child_samples=40,n_jobs=4,random_state=v.SEED,verbosity=-1,deterministic=True,force_col_wise=True)
        m.fit(Xi[:,:dim],yi,group=sz)
        elapsed=time.perf_counter()-t;print(name,'trained',elapsed,flush=True)
        m.booster_.save_model(V/f'{name}.txt')
        sc={s:m.predict(X[:,:dim]) for s,(X,y,g) in data.items()}
        X,y,g=data['val'];policies=v.tune(sc['val'],g,[range(n) for n in lens['val']],X)
        result['methods'][name]={'train_time':elapsed,'policies':{}}
        for target,c in policies.items():
            po={'val':c['val'],'params':{k:x for k,x in c.items() if k!='val'}}
            result['methods'][name]['policies'][target]=po
            for s in ['oldtest','fresh']:
                X,y,g=data[s];p=v.predict(sc[s],g,c['margin'],c['gap'],c['guard_known'],X)
                mm=metrics(p,g,lens[s]);po[s]=mm
                # Every untouched clean paragraph must remain fully untouched.
                pos=0;clean_rows=0;changed_clean=0
                for n in lens[s]:
                    chunk=g[pos:pos+n]
                    if all(q[2]==q[3] for q in chunk):
                        clean_rows+=1
                        if any(p[pos+j]!=q[2] for j,q in enumerate(chunk)):changed_clean+=1
                    pos+=n
                mm.update({'clean_sentences':clean_rows,'changed_clean_sentences':changed_clean})
                print(name,target,s,mm,flush=True)
        (V/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print('done',flush=True)
if __name__=='__main__':main()
