"""Full candidate ranker variant: no negative sampling."""
import numpy as np, json,time
import lightgbm as lgb
from pathlib import Path
import bench as b
import v2_bench as v
from v2_resume import load,metrics
V=Path(__file__).parent/'v2'
def main():
    X,y,g=load('train')
    # Groups with only one choice can't teach the ranking task.
    mask=np.zeros(len(y),bool);size=[]
    for a,z,w,gold,k,vs in g:
        if z-a>1 and gold in vs:mask[a:z]=True;size.append(z-a)
    X=X[mask];y=y[mask];del g,mask
    print('full training',X.shape,len(size),flush=True)
    data={s:load(s) for s in ['val','oldtest','fresh']}
    lens={s:json.loads((V/f'{s}_lengths.json').read_text()) for s in data}
    r=json.loads((V/'metrics.json').read_text())
    for name in ['full_bert']:
        t=time.perf_counter()
        m=lgb.LGBMRanker(objective='lambdarank',n_estimators=200,learning_rate=.07,num_leaves=63,min_child_samples=40,n_jobs=6,random_state=v.SEED,verbosity=-1,deterministic=True,force_col_wise=True)
        m.fit(X,y,group=size);elapsed=time.perf_counter()-t
        print(name,'trained',elapsed,flush=True)
        m.booster_.save_model(V/f'{name}.txt')
        sc={s:m.predict(xx) for s,(xx,yy,g) in data.items()}
        xx,yy,g=data['val'];policies=v.tune(sc['val'],g,[range(n) for n in lens['val']],xx)
        r['methods'][name]={'train_time':elapsed,'policies':{}}
        for target,c in policies.items():
            po={'val':c['val'],'params':{k:x for k,x in c.items() if k!='val'}}
            r['methods'][name]['policies'][target]=po
            for s in ['oldtest','fresh']:
                xx,yy,g=data[s];p=v.predict(sc[s],g,c['margin'],c['gap'],c['guard_known'],xx);mm=metrics(p,g,lens[s]);po[s]=mm
                print(name,target,s,mm,flush=True)
        (V/'metrics.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
    print('done',flush=True)
if __name__=='__main__':main()
