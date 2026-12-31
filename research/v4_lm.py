"""Corpus count language model, trained only on normalized-Tatoeba train partition.
Packed keys (21 bit word IDs) avoid Python string tuple blowup. Save sorted arrays
and vocabulary; lookup does not depend on test candidate lists.
"""
import json,bz2,math,collections,time
from pathlib import Path
from functools import lru_cache
import numpy as np
from wordfreq import top_n_list,zipf_frequency
import bench as b
from v4_data import split
P=Path('v4');V=Path('v2');MASK=(1<<21)-1
VOC={};UNI=None;BC=None;TC=None;CHAR={}
def save_count(name,d):
    k=np.fromiter(d.keys(),dtype=np.uint64,count=len(d));v=np.fromiter(d.values(),dtype=np.uint32,count=len(d));ix=np.argsort(k);np.save(P/f'{name}_keys.npy',k[ix]);np.save(P/f'{name}_vals.npy',v[ix])
def train():
    vocab={'<unk>':0,'<s>':1,'</s>':2};un=collections.Counter();bi=collections.Counter();tri=collections.Counter()
    # Do not train on exact clean contexts from real held-out sources either.
    excluded=set()
    for name in ['gh_test','mobile_test']:
        p=P/f'{name}.jsonl'
        if p.exists():
            for l in p.open():excluded.add(json.loads(l)['gold'].casefold().strip())
    def wid(w):
        i=vocab.get(w)
        if i is None:i=len(vocab);vocab[w]=i
        return i
    meta={}
    for l in ['rus','eng']:
        n=0
        for line in bz2.open(V/f'{l}.tsv.bz2','rt',encoding='utf8'):
            p=line.rstrip('\n').split('\t',2)
            if len(p)!=3:continue
            t=p[2]
            if split(t)!='train' or t.casefold().strip() in excluded:continue
            ws=b.words(t)
            if not 3<=len(ws)<=40 or len(t)>300 or b.lang(t)!=l[:2]:continue
            if any(not x.isalpha() for x in ws):continue
            w=[1,*[wid(x.lower()) for x in ws],2]
            if len(vocab)>MASK:raise RuntimeError('vocabulary overflow')
            un.update(w);bi.update((a<<21)|c for a,c in zip(w,w[1:]));tri.update((a<<42)|(c<<21)|d for a,c,d in zip(w,w[1:],w[2:]));n+=1
        meta[l]=n;print('corpus',l,n,'voc',len(vocab),'bi',len(bi),'tri',len(tri),flush=True)
    (P/'vocab.json').write_text(json.dumps(vocab,ensure_ascii=False))
    arr=np.zeros(len(vocab),np.uint32)
    for k,n in un.items():arr[k]=n
    np.save(P/'unigram.npy',arr);save_count('bigram',bi);save_count('trigram',tri)
    (P/'lm_meta.json').write_text(json.dumps(dict(documents=meta,vocabulary=len(vocab),bigrams=len(bi),trigrams=len(tri)),indent=2))
    print('saved corpus',flush=True)
def load():
    global VOC,UNI,BC,TC
    VOC=json.loads((P/'vocab.json').read_text());UNI=np.load(P/'unigram.npy',mmap_mode='r')
    BC=(np.load(P/'bigram_keys.npy',mmap_mode='r'),np.load(P/'bigram_vals.npy',mmap_mode='r'))
    TC=(np.load(P/'trigram_keys.npy',mmap_mode='r'),np.load(P/'trigram_vals.npy',mmap_mode='r'))
    # Character conditional distributions from independent wordfreq vocabulary,
    # use unweighted lexical types, smaller caps on rare/nonwords.
    for l in ['ru','en']:
        counts=[collections.Counter() for _ in range(4)]
        for w in top_n_list(l,140000):
            if not w.isalpha() or b.lang(w)!=l:continue
            w='^^^'+w.lower()+'$'
            for i in range(3,len(w)):
                for n in range(1,5):counts[n-1][w[i-n+1:i+1]]+=1
        CHAR[l]=counts
@lru_cache(maxsize=500000)
def id(w):return VOC.get(w.lower(),0)
@lru_cache(maxsize=500000)
def u(w):return int(UNI[id(w)])
def search(pair,key):
    ix=int(np.searchsorted(pair[0],np.uint64(key)))
    return int(pair[1][ix]) if ix<len(pair[0]) and pair[0][ix]==key else 0
@lru_cache(maxsize=600000)
def bi(a,c):
    x,y=id(a),id(c)
    return search(BC,(x<<21)|y) if x and y else 0
@lru_cache(maxsize=600000)
def tri(a,c,d):
    x,y,z=id(a),id(c),id(d)
    return search(TC,(x<<42)|(y<<21)|z) if x and y and z else 0
@lru_cache(maxsize=300000)
def char(w):
    l=b.lang(w)
    if l not in CHAR:return -12.
    if not w.isalpha():return -10.
    q='^^^'+w.lower()+'$';cs=CHAR[l];total=0
    for i in range(3,len(q)):
        # interpolate count model with unigram; backoff rather than zero probability
        p=(cs[0][q[i]]+.1)/(sum(cs[0].values())+10)
        for n in [2,3,4]:
            den=cs[n-2][q[i-n+1:i]]
            num=cs[n-1][q[i-n+1:i+1]]
            if den:p=(num+5*p)/(den+5)
        total+=math.log(max(p,1e-12))
    return total/(len(q)-3)
def ctx(w,L,R,LL,RR):
    # log-counts and conditional contextual fit. Candidate rarity is separate.
    v=[math.log1p(u(w)),math.log1p(bi(L,w)),math.log1p(bi(w,R)),math.log1p(tri(LL,L,w)),math.log1p(tri(L,w,R)),math.log1p(tri(w,R,RR))]
    return v+[v[1]-.5*v[0],v[2]-.5*v[0],v[3]+v[4]+v[5]]
if __name__=='__main__':train()
