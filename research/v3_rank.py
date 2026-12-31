import os,sys,time,json,bz2,collections,math,hashlib
from pathlib import Path
import numpy as np
import lightgbm as lgb
import bench as b
import v2_bench as v
from v2_linear import features
from rapidfuzz.distance import OSA
from functools import lru_cache
P=Path('v3');V=Path('v2')
SPLITS=['train','val','ru_test','ru_domain','en_test']
def read(s):return [json.loads(l) for l in (P/f'{s}.jsonl').open()]
def chkey(x,y):
    typ,i=v.editspec(x,y);a=x.lower();c=y.lower()
    # gold->observed operation context, not keyboard row adjacency assumption.
    if typ=='replace':pair=(c[i],a[i])
    elif typ=='swap':pair=(c[i:i+2],a[i:i+2])
    elif typ=='extra':pair=('',a[i:i+1])
    elif typ=='missing':pair=(c[i:i+1],'')
    else:pair=('','')
    return b.lang(c),typ,*pair
C=collections.Counter();T=collections.Counter();E=collections.Counter()
def add(x,y):
    if OSA.distance(x.lower(),y.lower())!=1:return
    k=chkey(x,y);C[k]+=1;T[k[:2]]+=1;E[x.lower(),y.lower()]+=1
def channel():
    rows=read('train')
    # Separate channel-fit document IDs from ranker-fit examples. Wiki pairs independent.
    for d in rows:
        if d['error'] and int(hashlib.sha256(d['id'].encode()).hexdigest(),16)%3==0:add(*d['error'])
    cur=None
    for line in (P/'wikipedia.dat').read_text().splitlines():
        if line.startswith('$'):cur=line[1:].strip()
        elif cur and line.isalpha() and cur.isalpha():add(line,cur)
    # Document-based division, including counterpart, no gold-pair memorization in training ranker.
    print('channel',sum(C.values()),len(E),flush=True)
def channel_feature(x,y):
    if y==x:return [0,0,0,0]
    k=chkey(x,y)
    return [math.log1p(C[k]),math.log1p(T[k[:2]]),math.log1p(E[x.lower(),y.lower()]),math.log((C[k]+.5)/(T[k[:2]]+30))]
def setup():
    ids=set(json.loads((V/'corpus_ids.json').read_text())['train']);tx=[]
    for l in ['rus','eng']:
        for line in bz2.open(V/f'{l}.tsv.bz2','rt',encoding='utf8'):
            p=line.rstrip('\n').split('\t',2)
            if len(p)==3 and p[0] in ids:tx.append(p[2])
    tx += [json.loads(l)['clean'] for l in (b.OUT/'train.jsonl').open()]
    v.context_train(tx);v.SYM=v.setup()
    print('context',len(tx),'dictionary',len(v.SYM.words),flush=True)
    mods=[lgb.Booster(model_file=str(V/f'{n}.txt')) for n in ['boosted','boosted_bert','full_bert']]
    return mods,np.load(V/'linear_weights.npy')
def generate(s,ds,mods,w):
    out=[]
    for ix in range(0,len(ds),32):
        chunk=ds[ix:ix+32];rec=[v.record(d) for d in chunk];X,Y,g=v.flat_aug(rec)
        sc=[m.predict(X[:,:m.num_feature()],num_threads=2).astype('float32') for m in mods]
        base=np.column_stack([features(X),*sc])@w
        docs=[];pos=0
        for d in chunk:
            words=[]
            for a,z,raw,gold,k,vs in g[pos:pos+len(d['raw'])]:
                bs=base[a:z]; xs=X[a:z]
                ch=np.array([channel_feature(raw,y) for y in vs],np.float32)
                # Retain exact identity and highest ranked alternatives under old and empirical channel scores.
                inds=sorted(set([0,*np.argsort(bs)[-12:].tolist(),*np.argsort(bs+ch[:,0]+2*ch[:,2])[-8:].tolist()]))
                vss=[vs[i] for i in inds];best=int(np.argmax(bs));ss=bs[inds]
                top=float(bs.max());second=float(np.partition(bs,-2)[-2]) if len(bs)>1 else top
                ff=np.column_stack([xs[inds],ch[inds],ss,ss-bs[0],ss-top,np.full(len(inds),top-bs[0]),np.full(len(inds),top-second),*[p[a:z][inds] for p in sc]])
                words.append(dict(raw=raw,gold=gold,cands=vss,f=ff,base=vs[best],base_margin=top-bs[0],oracle=gold in vs))
            pos+=len(d['raw']); docs.append(dict(id=d['id'],words=words,clean=d['error'] is None,lang=d['lang'],input=d['input'],expected=d['clean']))
        out.extend(docs)
        if ix%128==0:print(s,ix,len(ds),flush=True)
    return out
def vectorize(docs):
    fs=[]; ys=[]; index=[]; start=0
    for d in docs:
        for q in d['words']:
            f=q['f']; fs.append(f);ys.extend(int(c==q['gold']) for c in q['cands']); index.append((start,start+len(f),q));start+=len(f)
    return np.concatenate(fs),np.array(ys),index
def train(docs):
    X,y,g=vectorize(docs)
    # Train candidate choice in the presence of KEEP, with clean examples. Downsample
    # trivially protected singleton groups; balance changed groups, not classes blindly.
    ids=[];wt=[]
    for a,z,q in g:
        if z-a<2:continue
        ids.extend(range(a,z)); wt.extend([ (7 if q['raw']!=q['gold'] else 1)/(z-a)]*(z-a))
    ids=np.array(ids);print('train ranker',X.shape,len(ids),flush=True)
    model=lgb.train(dict(objective='binary',verbosity=-1,num_threads=4,learning_rate=.07,num_leaves=24,min_data_in_leaf=35,seed=12,feature_fraction=.8),lgb.Dataset(X[ids],label=y[ids],weight=np.array(wt)),num_boost_round=160)
    model.save_model(str(P/'ranker.txt'))
    return model
def choices(docs,model):
    X,y,g=vectorize(docs);sc=model.predict(X,num_threads=3,raw_score=True);out=[];pos=0
    for d in docs:
        words=[]
        for q in d['words']:
            a,z,_=g[pos];pos+=1
            r=sc[a:z];i=int(np.argmax(r));j=int(np.argmax(r[1:]))+1 if len(r)>1 else 0
            words.append((q,i,j,float(r[j]-r[0]),float(r[j]-max([r[k] for k in range(len(r)) if k!=j],default=r[j]))))
        out.append((d,words))
    return out
def evalset(ch,mode,th=0,gap=0):
    m=collections.Counter();kind=collections.defaultdict(collections.Counter)
    for d,words in ch:
        changed=0;bad=0;dirty=0
        for q,i,j,margin,second in words:
            raw=q['raw'];gold=q['gold'];err=raw!=gold
            if mode=='v2': pred=q['base'] if q['base_margin']>=th else raw
            else:pred=q['cands'][j] if j and margin>=th and second>=gap else raw
            if err:
                m['dirty']+=1;dirty+=1;m['oracle']+=q['oracle'];m['shortlist_oracle']+=gold in q['cands']
                k=v.editspec(raw,gold)[0];kind[k]['n']+=1;kind[k]['fixed']+=pred==gold
                real='known' if v.in_vocab(raw) and v.fr(raw)>=2 else 'rare';kind[real]['n']+=1;kind[real]['fixed']+=pred==gold
            else:m['clean_tokens']+=1
            if pred!=raw:
                changed+=1;m['changed']+=1;m['fixed']+=err and pred==gold;m['false_clean']+=not err
            bad+=pred!=gold
        m['documents']+=1;m['exact']+=bad==0
        if d['clean']:m['controls']+=1;m['control_damage']+=changed>0
        else:m['dirty_docs']+=1;m['dirty_exact']+=bad==0
    m=dict(m);m.update(recall=m.get('fixed',0)/max(1,m.get('dirty',0)),precision=m.get('fixed',0)/max(1,m.get('changed',0)),control_rate=m.get('control_damage',0)/max(1,m.get('controls',0)),by={k:dict(n) for k,n in kind.items()})
    return m
def main():
    channel();mods,w=setup()
    # channel samples assigned via stable SHA rather than source index parity.
    ds=[d for d in read('train') if int(hashlib.sha256(d['id'].removesuffix('-clean').encode()).hexdigest(),16)%3!=0]
    trainset=generate('train',ds,mods,w);model=train(trainset);del trainset
    val=choices(generate('val',read('val'),mods,w),model)
    pp=[]
    for th in [0,.5,1,1.5,2,2.5,3,3.5,4,5,6,7,8]:
        for g in [0,.3,.7]:
            r=evalset(val,'v3',th,g);pp.append((th,g,r))
    policies={}
    for name,p in [('balanced',.90),('safe',.96),('96_97',.97)]:
        feasible=[a for a in pp if a[2]['precision']>=p and a[2]['control_rate']<=.025]
        pick=max(feasible,key=lambda a:a[2]['recall']) if feasible else max(pp,key=lambda a:(a[2]['recall']+.5*a[2]['precision']-3*a[2]['control_rate']))
        policies[name]={'threshold':pick[0],'gap':pick[1],'feasible':bool(feasible),'val':pick[2]}
    print('policy',json.dumps(policies),flush=True)
    result={'policies':policies,'v2':{'val':evalset(val,'v2',0)},'v2_safe':{'val':evalset(val,'v2',.4)}}
    (P/'rank_metrics.json').write_text(json.dumps(result,indent=2))
    for s in SPLITS[2:]:
        data=generate(s,read(s),mods,w);ch=choices(data,model)
        result['v2'][s]=evalset(ch,'v2',0);result['v2_safe'][s]=evalset(ch,'v2',.4)
        for k,r in policies.items():r[s]=evalset(ch,'v3',r['threshold'],r['gap'])
        print(s,'v2',result['v2'][s],'v3',policies['balanced'][s],flush=True)
        (P/'rank_metrics.json').write_text(json.dumps(result,indent=2))
        del ch,data
    # Whole-selection timing from raw strings, resident model. Same machinery, no model loading.
    ds=read('ru_test')[:30]+read('en_test')[:30];lat=[]
    for d in ds:
        ts=time.perf_counter();choices(generate('lat',[d],mods,w),model);lat.append((time.perf_counter()-ts)*1000)
    result['latency']={'n':len(lat),'p50':float(np.percentile(lat,50)),'p95':float(np.percentile(lat,95)),'p99':float(np.percentile(lat,99))}
    (P/'rank_metrics.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
