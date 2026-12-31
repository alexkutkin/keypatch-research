"""Fit candidate classifier on training only. Persist all test results without modifying policy."""
import json,re,time,collections
from pathlib import Path
import numpy as np
import lightgbm as lgb
import v4_lm as lm
import v4_engine as e
import v3_fast_combined as v3max
import v3_fast_combined_safe as v3safe
import v3_swap as oldswap
P=Path('v4')
def read(name):return [json.loads(x) for x in (P/f'{name}.jsonl').open()]
def load_names(names):return [r for s in names for r in read(s)]
def chunks(t):return e.CHUNK.findall(t)
def getbase(text):
    a,_=v3max.correct(text);b,_=v3safe.correct(text)
    return chunks(a),chunks(b)
def build(rows,name):
    X=[];Y=[];groups=[];docs=[];weights=[]
    t=time.perf_counter()
    for di,d in enumerate(rows):
        if di%500==0:print(name,di,len(rows),'s',round(time.perf_counter()-t,1),flush=True)
        rs=chunks(d['raw']);gs=chunks(d['gold'])
        if len(rs)!=len(gs):raise RuntimeError('invalid fixed-length chunk alignment')
        max3,safe3=getbase(d['raw'])
        if len(max3)!=len(rs) or len(safe3)!=len(rs):raise RuntimeError('baseline changed whitespace')
        ms,gr=e.features(d['raw'],safe3);maps={i:rr for i,a,z,rr in gr}
        dd=[]
        for i,(r,g) in enumerate(zip(rs,gs)):
            rr=maps.get(i)
            if rr:
                st=len(X);vs=[q[0] for q in rr];target=g if g in vs else r
                for v,f,k in rr:
                    X.append(f);Y.append(v==target);weights.append((3.0 if r!=g else 1.)/len(rr))
                en=len(X);groups.append((st,en,di,i,r,g,safe3[i],max3[i],vs));dd.append(len(groups)-1)
            else:
                groups.append((-1,-1,di,i,r,g,safe3[i],max3[i],[r]));dd.append(len(groups)-1)
        docs.append(dict(id=d['id'],kind=d['kind'],groups=dd,clean=d['raw']==d['gold']))
    return np.asarray(X,np.float32),np.asarray(Y,np.int8),np.asarray(weights,np.float32),groups,docs
def choices(data,model):
    X,Y,W,g,ds=data;sc=model.predict(X,raw_score=True,num_threads=4) if len(X) else []
    result=[]
    for a,z,di,i,raw,gold,safe,mx,vs in g:
        if a<0:result.append((raw,gold,raw,-100.,-100.,-100.,safe,mx));continue
        ss=sc[a:z];j=int(np.argmax(ss[1:]))+1 if len(ss)>1 else 0
        alt=vs[j];other=max([ss[k] for k in range(1,len(ss)) if k!=j],default=-100.)
        result.append((raw,gold,alt,float(ss[j]-ss[0]),float(ss[j]-other),float(ss[j]),safe,mx))
    return result,ds
class Eval:
    def __init__(self,ch,ds):
        self.ch=ch;self.ds=ds
        self.raw=np.array([q[0] for q in ch],object);self.gold=np.array([q[1] for q in ch],object);self.alt=np.array([q[2] for q in ch],object)
        self.margin=np.array([q[3] for q in ch]);self.gap=np.array([q[4] for q in ch]);self.abs=np.array([q[5] for q in ch]);self.safe=np.array([q[6] for q in ch],object);self.mx=np.array([q[7] for q in ch],object)
        self.doc=np.repeat(np.arange(len(ds)),[len(d['groups']) for d in ds]);self.clean=np.array([d['clean'] for d in ds]);self.kind=np.array([d['kind'] for d in ds]);self.dirty=self.raw!=self.gold
        self.nd=int(self.dirty.sum())
    def evaluate(self,mode,th=0,gap=0,absolute=-20,agree=0,full=False):
        if mode=='safe3':p=self.safe
        elif mode=='max3':p=self.mx
        else:
            # Agreement with already conservative V3 allows smaller acceptance margin.
            t=np.where((self.alt==self.safe)&(self.alt!=self.raw),th-agree,th)
            p=np.where((self.margin>=t)&(self.gap>=gap)&(self.abs>=absolute),self.alt,self.raw)
        changed=p!=self.raw;correct=(p==self.gold)&changed&self.dirty
        bad=p!=self.gold
        exact=np.bincount(self.doc,weights=bad,minlength=len(self.ds))==0
        do_change=np.bincount(self.doc,weights=changed,minlength=len(self.ds))>0
        r=dict(dirty=self.nd,fixed=int(correct.sum()),changes=int(changed.sum()),false_clean_tokens=int((changed&~self.dirty).sum()),controls=int(self.clean.sum()),control_damage=int((self.clean&do_change).sum()),dirty_docs=int((~self.clean).sum()),dirty_exact=int((~self.clean&exact).sum()),total_docs=len(self.ds),exact=int(exact.sum()))
        r.update(recall=r['fixed']/max(1,r['dirty']),precision=r['fixed']/max(1,r['changes']),control_rate=r['control_damage']/max(1,r['controls']),exact_dirty=r['dirty_exact']/max(1,r['dirty_docs']))
        if full:
            r['by']={}
            for k in sorted(set(self.kind)):
                dd=self.kind==k;mask=dd[self.doc];d0=self.dirty&mask;c0=changed&mask;f0=correct&mask
                r['by'][k]=dict(docs=int(dd.sum()),exact=int((dd&exact).sum()),dirty=int(d0.sum()),fixed=int(f0.sum()),changes=int(c0.sum()),precision=int(f0.sum())/max(1,int(c0.sum())),recall=int(f0.sum())/max(1,int(d0.sum())))
        return r
def oracle(data):
    _,_,_,groups,ds=data
    d=[g for g in groups if g[4]!=g[5]]
    return {'dirty':len(d),'available':sum(g[5] in g[-1] for g in d),'unavailable_by_kind':dict(collections.Counter(ds[g[2]]['kind'] for g in d if g[5] not in g[-1]))}
def train_model(data):
    X,Y,W,g,ds=data
    print('fit',X.shape,'positive',Y.sum(),flush=True)
    model=lgb.train(dict(objective='binary',verbosity=-1,num_threads=5,learning_rate=.065,num_leaves=40,min_data_in_leaf=50,feature_fraction=.85,bagging_fraction=.9,bagging_freq=1,seed=71),lgb.Dataset(X,label=Y,weight=W),num_boost_round=230)
    model.save_model(str(P/'model.txt'));return model
def choose(ev,nat):
    constraints={'balanced':(.97,.01,.95,.02),'conservative':(.99,.005,.97,.01)}
    rows=[]
    for t in [-3,-2,-1,0,1,2,3,4,5,6,7]:
        for g in [0,.5,1.0,1.5]:
            for a in [-2,0,2,4,6]:
                for agree in [0,1,2]:
                    r=ev.evaluate('model',t,g,a,agree);n=nat.evaluate('model',t,g,a,agree);rows.append((t,g,a,agree,r,n))
    out={}
    for name,(pr,damage,npr,ndam) in constraints.items():
        feasible=[a for a in rows if a[4]['precision']>=pr and a[4]['control_rate']<=damage and a[5]['precision']>=npr and a[5]['control_rate']<=ndam]
        if feasible:best=max(feasible,key=lambda a:.65*a[4]['recall']+.35*a[5]['recall'])
        else:
            # Record explicitly that criterion failed. Maximize measured recall weighted
            # with precision/false-control cost; no hidden threshold based on test.
            best=max(rows,key=lambda a:.65*a[4]['recall']+.35*a[5]['recall']+0.5*a[4]['precision']+.5*a[5]['precision']-4*a[4]['control_rate']-4*a[5]['control_rate'])
        out[name]={'params':best[:4],'feasible':bool(feasible),'syn_val':best[4],'natural_val':best[5]}
    # Unconstrained recall is also reported as a tradeoff, not production default.
    best=max(rows,key=lambda a:.65*a[4]['recall']+.35*a[5]['recall'])
    out['max_recall']={'params':best[:4],'syn_val':best[4],'natural_val':best[5]}
    return out
def main():
    lm.load();oldswap.train()
    train=load_names(['syn_train','old_nat_train','mobile_train']);data=build(train,'train')
    model=train_model(data);del data,train
    val=build(read('syn_val'),'syn_val');nat=build(load_names(['old_nat_val','mobile_val']),'nat_val')
    ev=Eval(*choices(val,model));en=Eval(*choices(nat,model));pol=choose(ev,en)
    result={'policies':pol,'baseline':{'syn_val':{k:ev.evaluate(k,full=True) for k in ['safe3','max3']},'natural_val':{k:en.evaluate(k,full=True) for k in ['safe3','max3']}}}
    print('frozen policies',json.dumps(pol),flush=True);(P/'policies_frozen.json').write_text(json.dumps(pol,indent=2))
    (P/'metrics.json').write_text(json.dumps(result,indent=2));del val,nat,ev,en
    for name in ['syn_test','gh_test','mobile_test']:
        rows=read(name);data=build(rows,name);ce=Eval(*choices(data,model))
        result['baseline'][name]={k:ce.evaluate(k,full=True) for k in ['safe3','max3']};result['baseline'][name]['oracle']=oracle(data)
        for k,r in pol.items():r[name]=ce.evaluate('model',*r['params'],full=True)
        print(name,json.dumps({k:{'recall':r[name]['recall'],'precision':r[name]['precision'],'control_rate':r[name]['control_rate'],'exact_dirty':r[name]['exact_dirty']} for k,r in pol.items()}),flush=True)
        (P/'metrics.json').write_text(json.dumps(result,indent=2))
        del rows,data,ce
if __name__=='__main__':main()
