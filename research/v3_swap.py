"""Specialized adjacent-transposition engine: no generic correction candidates."""
import re,bz2,random,json,math,time,collections
from pathlib import Path
from functools import lru_cache
import numpy as np
from wordfreq import zipf_frequency
import pymorphy3
import bench as b
from v3_layout import PROT
P=Path('v3');V=Path('v2');M=pymorphy3.MorphAnalyzer()
BI=collections.Counter();UN=collections.Counter()
@lru_cache(maxsize=200000)
def fr(w):
    l=b.lang(w);return zipf_frequency(w.lower(),l) if l in ('en','ru') and w.isalpha() else 0
@lru_cache(maxsize=100000)
def known(w):return b.lang(w)=='ru' and M.word_is_known(w.lower())
def train():
    ids=set(json.loads((V/'corpus_ids.json').read_text())['train'])
    for l in ['rus','eng']:
        for line in bz2.open(V/f'{l}.tsv.bz2','rt',encoding='utf8'):
            p=line.rstrip('\n').split('\t',2)
            if len(p)==3 and p[0] in ids:
                ws=['<s>']+[w.lower() for w in b.words(p[2])]+['</s>'];UN.update(ws);BI.update(zip(ws,ws[1:]))
def patch_candidates(t):
    ms=list(b.TOKEN.finditer(t));ws=[m.group() for m in ms];pr=[(m.start(),m.end()) for m in PROT.finditer(t)]
    out=[]
    for i,(m,w) in enumerate(zip(ms,ws)):
        if len(w)<3 or not w.isalpha() or w.isupper() or b.protected(w) or any(m.start()<z and m.end()>a for a,z in pr):continue
        rawf=fr(w);rawk=known(w);l=ws[i-1].lower() if i else '<s>';r=ws[i+1].lower() if i+1<len(ws) else '</s>'
        def ctx(word):
            word=word.lower();return math.log1p(BI[l,word])+math.log1p(BI[word,r])
        rawctx=ctx(w);cs=[]
        for j in range(len(w)-1):
            if w[j].lower()==w[j+1].lower():continue
            u=w[:j]+w[j+1]+w[j]+w[j+2:]
            # No case rewrite. First-letter swap may restore title casing, keeping one cap.
            if u[1:2].isupper() and w.istitle():u=u.capitalize()
            f=fr(u);k=known(u)
            if f<1 and not k:continue
            score=max(f,2.1 if k else 0)-max(rawf,2.0 if rawk else 0)+.7*(ctx(u)-rawctx)
            cs.append((score,u,f,k))
        if cs:
            cs.sort(reverse=True);top=cs[0];gap=top[0]-cs[1][0] if len(cs)>1 else 99
            out.append((m.start(),m.end(),top[1],top[0],gap,rawf,rawk))
    return out
def samples():
    ids=set()
    for a in json.loads((V/'corpus_ids.json').read_text()).values():ids.update(a)
    if (P/'integrated_metrics.json').exists():ids.update(json.loads((P/'integrated_metrics.json').read_text())['ids'])
    rng=random.Random(65279);pool=[]
    for l in ['rus','eng']:
        arr=[];n=0
        for line in bz2.open(V/f'{l}.tsv.bz2','rt',encoding='utf8'):
            p=line.rstrip('\n').split('\t',2)
            if len(p)!=3 or p[0] in ids:continue
            t=p[2]
            if not 5<=len(b.words(t))<=20 or len(t)>160 or b.lang(t)!=l[:2] or re.search(r'[^A-Za-zА-Яа-яЁё ,.!?;:\'’"«»–—()\-]',t):continue
            n+=1
            if len(arr)<650:arr.append((p[0],t))
            else:
                j=rng.randrange(n)
                if j<len(arr):arr[j]=(p[0],t)
        pool+=arr
    rng.shuffle(pool);parts={'val':[],'test':[]}
    for i,(id,t) in enumerate(pool):
        ms=[m for m in b.TOKEN.finditer(t) if len(m.group())>=4 and m.group().islower() and m.group().isalpha() and not b.protected(m.group()) and len(set(m.group()))>1]
        if not ms:continue
        m=rng.choice(ms);s=m.group();j=rng.choice([j for j in range(len(s)-1) if s[j]!=s[j+1]]);raw=s[:j]+s[j+1]+s[j]+s[j+2:]
        a,z=m.span();src=t[:a]+raw+t[z:];k='val' if i%4==0 else 'test'
        parts[k].extend([(id,src,t),(id+'-clean',t,t)])
    return parts
def evaluate(ds,th,gap,guard):
    rr=collections.Counter()
    for id,raw,gold,cs in ds:
        patches=[(a,z,t) for a,z,t,s,g,f,k in cs if s>=th and g>=gap and (not guard or f<2.5 and not k)]
        out=raw
        for a,z,t in reversed(patches):out=out[:a]+t+out[z:]
        clean=raw==gold;rr['controls' if clean else 'dirty']+=1;rr['changes']+=len(patches)
        # With one swapped word, a full exact recovery necessarily makes exactly one edit.
        if clean:rr['control_damage']+=out!=raw
        else:rr['fixed']+=out==gold
    r=dict(rr);r.update(recall=r.get('fixed',0)/max(1,r.get('dirty',0)),precision_lower=r.get('fixed',0)/max(1,r.get('changes',0)),control_rate=r.get('control_damage',0)/max(1,r.get('controls',0)))
    return r
def main():
    train();parts=samples();data={}
    for s,ds in parts.items():
        t0=time.perf_counter();data[s]=[(*d,patch_candidates(d[1])) for d in ds];print(s,len(ds),'s',time.perf_counter()-t0,flush=True)
    results=[]
    for th in [0,.5,1,1.5,2,2.5,3]:
        for g in [0,.25,.5,1]:
            for guard in [False,True]:
                m=evaluate(data['val'],th,g,guard);results.append((th,g,guard,m))
    feasible=[a for a in results if a[3]['precision_lower']>=.96 and a[3]['control_rate']<=.01]
    best=max(feasible,key=lambda r:r[3]['recall']) if feasible else max(results,key=lambda r:r[3]['recall']+.5*r[3]['precision_lower']-3*r[3]['control_rate'])
    actual=[]
    for s in ['ru_test','ru_domain','en_test']:
        for line in (P/f'{s}.jsonl').open():
            d=json.loads(line)
            if d['error'] and len(d['error'][0])==len(d['error'][1]):
                x,y=d['error'];i=[i for i,(a,z) in enumerate(zip(x.lower(),y.lower())) if a!=z]
                if len(i)==2 and i[1]==i[0]+1 and x[i[0]].lower()==y[i[1]].lower() and x[i[1]].lower()==y[i[0]].lower():actual.append((d['id'],d['input'],d['clean'],patch_candidates(d['input'])))
    r={'params':best[:3],'feasible':bool(feasible),'val':best[3],'test':evaluate(data['test'],*best[:3]),'observed_swap':evaluate(actual,*best[:3]),'ids':{s:[d[0] for d in ds] for s,ds in data.items()}}
    (P/'swap_metrics.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='ids'},flush=True)
if __name__=='__main__':main()
