"""Follow-up: larger vocabulary, case-aware edit candidates, trainable contextual ranker.
Tatoeba source sentences CC BY 2.0 FR; IDs retained; not a natural typo benchmark."""
import os,sys,time,json,math,random,re,bz2,hashlib,collections
from pathlib import Path
from functools import lru_cache
import numpy as np
from symspellpy import SymSpell,Verbosity
from wordfreq import top_n_list,zipf_frequency
import pymorphy3
import lightgbm as lgb
import bench as b
import bert_bench as bert
V=Path(__file__).parent/'v2';V.mkdir(exist_ok=True)
SEED=20270101
LANGS=['ru','en']
def splitid(id):
    # Stable random-ish split, no shared sentence ID.
    n=int(hashlib.md5(id.encode()).hexdigest()[:8],16)%100
    return 'train' if n<85 else 'val' if n<92 else 'test'
def read_corpus():
    result={s:[] for s in ['train','val','test']}
    rnd=random.Random(SEED)
    for l in ['rus','eng']:
        sz={'train':14000,'val':700,'test':800}
        reservoirs={k:[] for k in sz};n=collections.Counter()
        for line in bz2.open(V/f'{l}.tsv.bz2','rt',encoding='utf8'):
            p=line.rstrip('\n').split('\t',2)
            if len(p)<3:continue
            id,_,text=p; ws=b.words(text)
            if not (6<=len(ws)<=17) or len(text)>160:continue
            # Exclude URL-like punctuation, numbers, HTML, and characters outside common scripts.
            if re.search(r'[^A-Za-zА-Яа-яЁё ,.!?;:\'’"«»–—()\-]',text):continue
            if len(set(ws))<4:continue
            if len([w for w in ws if b.lang(w)==l[:2]])<.8*len(ws):continue
            s=splitid(id);n[s]+=1
            r=reservoirs[s]
            item=(id,text)
            if len(r)<sz[s]:r.append(item)
            else:
                j=rnd.randrange(n[s])
                if j<len(r):r[j]=item
        for s,rs in reservoirs.items():result[s].extend(rs)
        print(l,{s:len(rs) for s,rs in reservoirs.items()},flush=True)
    # Dedupe normalized clean strings across training/validation/test.
    seen=set()
    for s in result:
        rr=[]
        for id,txt in result[s]:
            key=txt.casefold()
            if key not in seen:rr.append((id,txt));seen.add(key)
        result[s]=rr;rnd.shuffle(result[s])
    return result
def distort(id,text,seed):
    rng=random.Random(seed)
    ms=list(b.TOKEN.finditer(text));gold=[m.group() for m in ms]
    raw=gold.copy();types=['clean']*len(gold)
    typ=rng.choices(['clean','transpose','delete','insert','replace','layout','layout_typo'],[36,14,10,9,10,15,6])[0]
    if typ!='clean':
        n=2 if rng.random()<.2 else 1
        ix=list(range(len(raw)));rng.shuffle(ix)
        for i in ix:
            w=raw[i]
            if len(w)<4 or b.protected(w) or not w.isalpha():continue
            v=b.corrupt(w,typ,rng)
            if v and v!=w and b.TOKEN.fullmatch(v):
                raw[i]=v;types[i]=typ;n-=1
                if n==0:break
    chunks=[];p=0
    for m,w in zip(ms,raw):chunks.extend([text[p:m.start()],w]);p=m.end()
    chunks.append(text[p:])
    return {'id':id,'clean':text,'input':''.join(chunks),'gold':gold,'raw':raw,'kind':types}
UN=collections.Counter();BI=collections.Counter();TRI=collections.Counter()
def context_train(texts):
    for text in texts:
        ws=['<s>']+[w.lower() for w in b.words(text)]+['</s>']
        UN.update(ws);BI.update(zip(ws,ws[1:]));TRI.update(zip(ws,ws[1:],ws[2:]))
@lru_cache(maxsize=500000)
def fr(w):
    l=b.lang(w);return zipf_frequency(w.lower(),l) if l in LANGS else 0
MORPH=pymorphy3.MorphAnalyzer()
@lru_cache(maxsize=500000)
def morph_known(w):
    return b.lang(w)=='ru' and MORPH.word_is_known(w.lower())
SYM=None
def setup():
    s=SymSpell(max_dictionary_edit_distance=1,prefix_length=7)
    for l in LANGS:
        for w in top_n_list(l,400000):
            if w.isalpha() and b.lang(w)==l and len(w)>1:s.create_dictionary_entry(w,max(1,int(10**fr(w))))
    for w in b.TRAIN_NAMES:
        if w.isalpha():s.create_dictionary_entry(w.lower(),10000)
    return s
def in_vocab(w):return w.lower() in SYM.words or morph_known(w)
def cshape(w):
    return sum(ch.isupper() for ch in w),int(w.istitle()),int(w.islower()),int(w.isupper())
def protect(w):
    if w in b.TRAIN_NAMES or not w.isalpha() or b.lang(w)=='mix' or len(w)<2 or w.isupper():return True
    ups=[i for i,c in enumerate(w) if c.isupper()]
    # Weird case with exactly one internal cap is eligible for narrowly scoped corrections.
    # Other internal-cap identifiers are protected.
    return bool(ups and not w.istitle() and not(len(ups)==1 and ups[0]==1 and w[0].islower()))
def editspec(raw,v):
    # Recognize the actual one-character channel, preserving case when possible.
    if raw==v:return 'exact',0
    a=raw.lower();c=v.lower()
    if a==c:return 'case',0
    if len(a)==len(c):
        ix=[i for i,(x,y) in enumerate(zip(a,c)) if x!=y]
        if len(ix)==2 and ix[1]==ix[0]+1 and a[ix[0]]==c[ix[1]] and a[ix[1]]==c[ix[0]]:return 'swap',ix[0]
        if len(ix)==1:return 'replace',ix[0]
    if len(a)+1==len(c):
        for i in range(len(c)):
            if c[:i]+c[i+1:]==a:return 'missing',i
    if len(a)-1==len(c):
        for i in range(len(a)):
            if a[:i]+a[i+1:]==c:return 'extra',i
    return 'other',0
@lru_cache(maxsize=300000)
def cand(w,start,after_punc):
    if protect(w):return [(w,0,0)]
    result={w:(0,0)}
    for layout,base in [(0,w),(1,b.flip(w))]:
        l=b.lang(base)
        if l not in LANGS or not base.isalpha():continue
        # Exact layout allowed even for rare/missing dictionary words; model selects.
        if layout:result.setdefault(base,(1,0))
        vset={}
        for sug in SYM.lookup(base.lower(),Verbosity.ALL,max_edit_distance=1)[:45]:
            if b.lang(sug.term)==l:vset[sug.term]=sug.distance
        # Include explicit transpositions and deletions regardless of frequency rank, with morphology.
        for i in range(len(base)):
            v=base[:i]+base[i+1:]
            if len(v)>1 and in_vocab(v):vset.setdefault(v.lower(),1)
            if i+1<len(base):
                v=base[:i]+base[i+1]+base[i]+base[i+2:]
                if in_vocab(v):vset.setdefault(v.lower(),1)
        if l=='ru' and fr(base)<2.5:
            # Try all one-letter replacements/insertions if base is not a common word,
            # retaining only forms the Russian morphological lexicon knows.
            a=base.lower();alpha=b.RU
            for i in range(len(a)+1):
                for c in alpha:
                    if i<len(a):
                        v=a[:i]+c+a[i+1:]
                        if v!=a and morph_known(v):vset.setdefault(v,1)
                    v=a[:i]+c+a[i:]
                    if morph_known(v):vset.setdefault(v,1)
        # Keep case exactly if a physical operation preserves it, and allow restored titlecase at starts.
        for v,ed in vset.items():
            if v==base.lower() and not layout:continue # no pure capitalization changes
            opts={v}
            if w.istitle() or any(ch.isupper() for ch in base) or start or after_punc:opts.add(v.capitalize())
            if base.istitle():opts.add(v.capitalize())
            # if swap/deletion preserves casing, include exact reconstructed string
            typ,i=editspec(base,v)
            if typ=='swap':opts.add(base[:i]+base[i+1]+base[i]+base[i+2:])
            elif typ=='extra':opts.add(base[:i]+base[i+1:])
            if not layout:
                opts={u for u in opts if u.lower()!=w.lower()}
            for u in opts:
                if u.isalpha() and b.lang(u)==l:result.setdefault(u,(layout,ed))
    return [(v,*k) for v,k in result.items()]
def context(left,v,right,left2,right2):
    l=left.lower();x=v.lower();r=right.lower()
    x2=left2.lower();r2=right2.lower()
    return [math.log1p(UN[x]),math.log1p(BI[(l,x)]),math.log1p(BI[(x,r)]),
    math.log1p(TRI[(x2,l,x)]),math.log1p(TRI[(l,x,r)]),math.log1p(TRI[(x,r,r2)]),
    math.log1p(BI[(l,x)])-.5*math.log1p(UN[x]),math.log1p(BI[(x,r)])-.5*math.log1p(UN[x])]
def record(d):
    x=d['raw'];gold=d['gold'];out=[]
    ms=list(b.TOKEN.finditer(d['input']))
    for i,w in enumerate(x):
        left=x[i-1] if i>0 else '<s>';right=x[i+1] if i+1<len(x) else '</s>'
        ll=x[i-2] if i>1 else '<s>';rr=x[i+2] if i+2<len(x) else '</s>'
        prev=d['input'][ms[i-1].end():ms[i].start()] if i>0 and i<len(ms) else ''
        start=i==0 or bool(re.search(r'[.!?]',prev))
        after_punc=bool(re.search(r'[:,;—–]',prev))
        l=b.lang(w);fc=fr(w)
        cs=cand(w,start,after_punc)
        rawctx=context(left,w,right,ll,rr)
        rows=[]
        for v,lay,ed in cs:
            lv=b.lang(v);fv=fr(v)
            ctx=context(left,v,right,ll,rr)
            base=b.flip(w) if lay else w
            typ,pos=editspec(base,v)
            agree=sum(b.lang(z)==lv for z in [ll,left,right,rr] if z not in ['<s>','</s>'])
            same_case=int(w.istitle()==v.istitle() and w.islower()==v.islower())
            keyadj=0
            if typ=='replace' and pos<len(base) and pos<len(v):
                alpha=b.RU if lv=='ru' else b.EN
                p1=alpha.find(base[pos].lower());p2=alpha.find(v[pos].lower())
                keyadj=int(p1>=0 and p2>=0 and abs(p1-p2)==1)
            # Original word is explicitly in every candidate group. Scores are not generated text.
            vals=[int(v==w),lay,ed,fv,fc,fv-fc,len(w),len(v)-len(w),agree, sum(ctx[1:3]),sum(rawctx[1:3]),sum(ctx[1:3])-sum(rawctx[1:3]),int(lv=='ru'),int(l=='ru'),int(w.istitle()),int(in_vocab(v)),int(in_vocab(w)),int(w.lower() in UN),int(v.lower() in UN),
                  *ctx,*rawctx,*[int(typ==t) for t in ['exact','case','swap','replace','missing','extra','other']],pos,keyadj, int(pos==0),int(pos==len(base)-1),*cshape(w),*cshape(v),same_case,int(base.istitle()),int(base.islower()),int(start),int(after_punc),int(protect(w)),int(morph_known(v)),int(morph_known(w)),int(len(cs)),fr(base)]
            rows.append((v,vals))
        out.append((w,gold[i],d['kind'][i],rows))
    return out

def flat_aug(rec, use_bert=True):
    X,y,g=b.flat(rec)
    if use_bert:
        v=bert.calc_bert(rec)
        # Add contextual score and relation to identity and highest alternative.
        features=np.zeros((len(X),3),dtype=np.float32)
        features[:,0]=v
        for a,z,*_ in g:
            features[a:z,1]=v[a:z]-v[a]
            features[a:z,2]=v[a:z]-v[a:z].max()
        X=np.hstack([X,features])
    return X,y,g

def prepare_rank(X,y,g):
    # Remove groups with only identity or missing gold from the ranker loss.
    idx=[];sizes=[]
    for a,z,w,gold,k,vs in g:
        if z-a>1 and gold in vs:
            idx.extend(range(a,z));sizes.append(z-a)
    return X[idx],y[idx],sizes
def ml_scores(model,X):
    return model.predict(X)
def predict(sc,g,margin,gap,guard=False,X=None):
    out=[]
    for a,z,w,gold,k,vs in g:
        ss=sc[a:z];i=int(np.argmax(ss))
        if i==0 or ss[i]-ss[0]<margin or (len(ss)>1 and ss[i]-np.partition(ss,-2)[-2]<gap) or (guard and X[a,4]>=3.3):
            out.append(w)
        else:out.append(vs[i])
    return out
def tune(sc,g,rec,X):
    # Score scaling differs for rankers. Test multiple abstention policies on validation only.
    nd=sum(x[2]!=x[3] for x in g);nc=len(g)-nd
    # Vectorization avoids Python scanning groups for each threshold.
    win=[];m=[];gap=[];known=[];raw_correct=[];win_correct=[]
    for a,z,w,gold,k,vs in g:
        ss=sc[a:z];i=int(np.argmax(ss));win.append(i!=0);m.append(ss[i]-ss[0]);gap.append(ss[i]-np.partition(ss,-2)[-2] if len(ss)>1 else 0);known.append(X[a,4]>=3.3);raw_correct.append(w==gold);win_correct.append(vs[i]==gold)
    win=np.array(win);m=np.array(m);gap=np.array(gap);known=np.array(known);rc=np.array(raw_correct);wc=np.array(win_correct)
    policies={}
    for target,prec in [('max',0),('balanced',.90),('safe',.96)]:
        best=None
        for guard in [False,True]:
            for t in np.linspace(0,5,51):
                for q in [0,.1,.2,.3,.5,.75,1,1.5,2]:
                    do=win&(m>=t)&(gap>=q)&(~known if guard else True)
                    fixed=int((do&~rc&wc).sum());dam=int((do&rc).sum());p=fixed/max(1,do.sum())
                    recall=fixed/max(1,nd);damage=dam/max(1,nc)
                    cap=.001 if target=='safe' else .005 if target=='balanced' else 1.
                    ok=(p>=prec and damage<=cap)
                    # max: maximize exact correction, report safety separately.
                    key=(ok,recall if ok else -damage,p)
                    if best is None or key>best[0]:best=(key,float(t),q,guard)
        _,t,q,guard=best
        policies[target]={'margin':t,'gap':q,'guard_known':guard,'val':b.metrics(predict(sc,g,t,q,guard,X),g,rec)}
    return policies

def main():
    global SYM
    t=time.perf_counter();SYM=setup();print('dictionary',len(SYM.words),'time',time.perf_counter()-t,flush=True)
    corpus=read_corpus()
    # Existing synthetic training and validation; previous 800 test held entirely out of training/val.
    old={s:[json.loads(l) for l in (b.OUT/f'{s}.jsonl').read_text().splitlines()] for s in ['train','val','test']}
    # Train contextual counts on separate clean corpus; test/validation excluded.
    context_train([q[1] for q in corpus['train']]+[d['clean'] for d in old['train']])
    train=old['train']+[distort(id,txt,SEED+i) for i,(id,txt) in enumerate(corpus['train'][:6500])]
    val=old['val']+[distort(id,txt,SEED+30000+i) for i,(id,txt) in enumerate(corpus['val'][:850])]
    testfresh=[distort(id,txt,SEED+40000+i) for i,(id,txt) in enumerate(corpus['test'][:1200])]
    # Save Tatoeba sample IDs for reproducibility; archive need not redistribute corpus.
    (V/'corpus_ids.json').write_text(json.dumps({s:[id for id,txt in corpus[s]] for s in corpus},ensure_ascii=False))
    # Inputs include disjoint train/val/test data; preserve original test for apples-to-apples comparison.
    data={'train':train,'val':val,'oldtest':old['test'],'fresh':testfresh}
    rec={};flats={}
    for s,ds in data.items():
        t=time.perf_counter();rec[s]=[record(d) for d in ds];print(s,'candidate groups',sum(len(d) for d in rec[s]),'time',round(time.perf_counter()-t,2),flush=True)
        # BERT masked contextual features for every candidate, batched and cached.
        flats[s]=flat_aug(rec[s]);X,y,g=flats[s]
        dirty=sum(w!=gold for a,z,w,gold,k,vs in g)
        oracle=sum(w!=gold and gold in vs for a,z,w,gold,k,vs in g)/max(1,dirty)
        print(s,'rows',X.shape,'oracle',oracle,'dirty',dirty,flush=True)
        # Save intermediate feature arrays (not in final archive unless specifically useful).
        np.savez_compressed(V/f'{s}_features.npz',X=X,y=y)
        (V/f'{s}_groups.json').write_text(json.dumps(g,ensure_ascii=False))
        (V/f'{s}_lengths.json').write_text(json.dumps([len(d) for d in rec[s]]))
    # Optional checkpoint exit added after the initial memory-limited run.
    if '--features-only' in sys.argv:
        print('features checkpoint complete',flush=True)
        return
    Xt,yt,gt=flats['train'];Xi,yi,gi=prepare_rank(Xt,yt,gt)
    print('training',Xi.shape,len(gi),flush=True)
    result={'dictionary_words':len(SYM.words),'size':{s:len(ds) for s,ds in data.items()},'methods':{},'sources':{'corpus':'Tatoeba CC BY 2.0 FR','model':'cointegrated/rubert-tiny'}}
    # Train boosted groupwise ranker on features; compare with same ranker without BERT features.
    for name in ['boosted','boosted_bert']:
        dim=Xi.shape[1] if name=='boosted_bert' else Xi.shape[1]-3
        t=time.perf_counter()
        model=lgb.LGBMRanker(objective='lambdarank',n_estimators=180,learning_rate=.07,num_leaves=31,min_child_samples=40,n_jobs=4,random_state=SEED,verbosity=-1,deterministic=True,force_col_wise=True)
        model.fit(Xi[:,:dim],yi,group=gi)
        elapsed=time.perf_counter()-t;print(name,'trained',elapsed,flush=True)
        model.booster_.save_model(V/f'{name}.txt')
        sc={s:ml_scores(model,X[:,:dim]) for s,(X,y,g) in flats.items() if s!='train'}
        X,y,g=flats['val'];policies=tune(sc['val'],g,rec['val'],X)
        result['methods'][name]={'train_time':elapsed,'policies':{}}
        for target,conf in policies.items():
            result['methods'][name]['policies'][target]={'val':conf['val'],'params':{k:v for k,v in conf.items() if k!='val'}}
            for s in ['oldtest','fresh']:
                X,y,g=flats[s];p=predict(sc[s],g,conf['margin'],conf['gap'],conf['guard_known'],X)
                mm=b.metrics(p,g,rec[s]);result['methods'][name]['policies'][target][s]=mm
                print(name,target,s,mm,flush=True)
        # Keep results incrementally in case long experiment is interrupted.
        (V/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    for s in ['oldtest','fresh']:
        g=flats[s][2]
        result.setdefault('oracle',{})[s]=sum(w!=gold and gold in vs for a,z,w,gold,k,vs in g)/sum(w!=gold for a,z,w,gold,k,vs in g)
    (V/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print('done',flush=True)
if __name__=='__main__':main()
