"""Constrained candidate lattice; learns select/KEEP with larger corpus and char evidence."""
import re,math,time,json,collections
from pathlib import Path
from functools import lru_cache
import numpy as np
from wordfreq import zipf_frequency
import pymorphy3
import bench as b
import v3_layout as lay
import v4_lm as lm
P=Path('v4')
M=pymorphy3.MorphAnalyzer()
CHUNK=re.compile(r'\S+')
# Protect code fragments and fixed technical words; no generic OOV correction.
PROT=lay.PROT
EXTRA=re.compile(r'\b[A-Za-z]+(?:[A-Z][a-z]+)+\b|\b[A-Za-z]+\d+[\w.]*\b|\b[\w]+::[\w]+\b|\b[\w]+\([\w, ]*\)|(?:0x[0-9a-fA-F]+)|\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b')
PUNC='.,;:\'"`!?[]{}()<>«»–—'
def lexical(t):return t.strip(PUNC)
@lru_cache(maxsize=500000)
def fr(w):
    l=b.lang(w);return zipf_frequency(w.lower(),l) if w.isalpha() and l in ('ru','en') else 0.
@lru_cache(maxsize=300000)
def mk(w):return int(w.isalpha() and b.lang(w)=='ru' and M.word_is_known(w.lower()))
@lru_cache(maxsize=500000)
def lex(w):
    l=b.lang(w);return [fr(w),mk(w),math.log1p(lm.u(w)),lm.char(w),int(l=='ru'),int(l=='en'),int(w.isalpha()),int(w.istitle()),int(w.isupper()),int(w.islower())]
def swap_words(w):
    for i in range(len(w)-1):
        if w[i].lower()!=w[i+1].lower():
            yield w[:i]+w[i+1]+w[i]+w[i+2:]
def candidate_rank(w):
    f,k,u,c,*_=lex(w)
    return max(f,2.2 if k else 0)+.25*u+.45*c
def candidate_ok(w):
    return w.isalpha() and (fr(w)>=1 or mk(w) or lm.u(w)>0)
@lru_cache(maxsize=250000)
def candidates(chunk,blocked=False):
    base=lexical(chunk);keep=(chunk,base,'keep',0,0)
    if blocked or not chunk or not any(c.isalpha() for c in chunk) or re.search(r'[0-9_/@\\]',chunk):return [keep]
    if base in b.TRAIN_NAMES or (len(base)>1 and base.isupper()) or b.lang(chunk)=='mix':return [keep]
    # Protect Camel/Pascal case, but allow a swapped leading capital hypothesis.
    if any(c.isupper() for c in base[2:]) or (base[:1].islower() and base[1:2].isupper() and len(base)>3 and fr(base)>1):return [keep]
    chosen={chunk:keep}
    words=[]
    # Enumerate 0..2 literal punctuation at either edge. The candidate represents
    # whole whitespace chunk with those characters copied exactly.
    for a in range(min(2,len(chunk)-1)+1):
        for e in range(min(2,len(chunk)-a-1)+1):
            end=len(chunk)-e;s=chunk[a:end]
            if any(c.isalpha() for c in chunk[:a]+chunk[end:]):continue
            if not any(c.isalpha() for c in s):continue
            if b.lang(s) not in ('en','ru'):continue
            if s.isalpha() and len(s)>=2 and not b.protected(s):
                sw=list(swap_words(s));valid=[w for w in sw if candidate_ok(w)]
                if not valid:valid=sorted(sw,key=candidate_rank,reverse=True)[:2]
                for w in valid:
                    if w.isalpha():words.append((chunk[:a]+w+chunk[end:],w,'swap',a,e))
            f=lay.flip(s)
            if f.isalpha() and b.lang(f)!=b.lang(s):
                words.append((chunk[:a]+f+chunk[end:],f,'layout',a,e))
                # Both errors on same word; restrict to lexical candidates or top
                # plausible unknown hypotheses, not arbitrary free text.
                sw=list(swap_words(f));valid=[w for w in sw if candidate_ok(w)]
                if not valid and not candidate_ok(f):valid=sorted(sw,key=candidate_rank,reverse=True)[:1]
                for w in valid:words.append((chunk[:a]+w+chunk[end:],w,'layoutswap',a,e))
    # Prefer the simpler operation for duplicates (e.g. punctuation segmentation).
    order={'swap':0,'layout':0,'layoutswap':1}
    for v,w,k,a,e in sorted(words,key=lambda x:(order[x[2]],-candidate_rank(x[1]),x[3]+x[4])):
        if v!=chunk:chosen.setdefault(v,(v,w,k,a,e))
    # Cap rare hypotheses to avoid explosions, retain baseline if present elsewhere.
    opts=list(chosen.values())[1:]
    opts=sorted(opts,key=lambda x:candidate_rank(x[1])-.5*(x[2]=='layoutswap'),reverse=True)[:23]
    return [keep,*opts]
def span_records(text):
    ms=list(CHUNK.finditer(text));ps=[(m.start(),m.end()) for r in [PROT,EXTRA] for m in r.finditer(text)]
    chunks=[m.group() for m in ms]
    opts=[candidates(m.group(),any(m.start()<z and m.end()>a for a,z in ps)) for m in ms]
    # First-pass anchors: use plausible mapping in context even if not yet applying it.
    anchors=[];strong=[]
    for os in opts:
        r=os[0][1];best=max(os,key=lambda o:candidate_rank(o[1])-(1.4 if o[2]=='layoutswap' else .7 if o[2]!='keep' else 0))
        gain=candidate_rank(best[1])-candidate_rank(r)
        if best[2]!='keep' and gain>2 and (fr(r)<2 or not r.isalpha()):anchors.append(best[1]);strong.append((best[2],gain,b.lang(best[1])))
        else:anchors.append(r);strong.append(('keep',0,b.lang(r)))
    return ms,opts,anchors,strong
def features(text,baseline=None):
    ms,opts,anchors,strong=span_records(text);raws=[o[0][1] for o in opts];out=[]
    for i,(m,cs) in enumerate(zip(ms,opts)):
        if len(cs)<2:continue
        r=cs[0][1];rf=lex(r);n=len(cs)
        def nbors(ws):
            return [ws[j] if 0<=j<len(ws) else '<s>' if j<0 else '</s>' for j in [i-1,i+1,i-2,i+2]]
        rawnb=nbors(raws);anb=nbors(anchors)
        cr=lm.ctx(r,*rawnb);ca=lm.ctx(r,*anb)
        top=max(candidate_rank(q[1]) for q in cs)
        rr=[]
        for full,w,k,a,e in cs:
            f=lex(w);l=b.lang(w);vx=lm.ctx(w,*rawnb);vy=lm.ctx(w,*anb)
            agrees=sum(b.lang(x)==l for x in rawnb);aa=sum(b.lang(x)==l for x in anb)
            run=sum(t!='keep' and sl==l and t.startswith('layout') for t,g,sl in strong[max(0,i-2):i]+strong[i+1:i+3])
            # Evidence from neighbors, not label. Frequency/morphology can be atypical for technical text.
            vec=[int(k==v) for v in ['keep','swap','layout','layoutswap']]+[
                len(r),len(w),len(m.group()),a,e,int(any(c in PUNC for c in m.group())),n,
                int(i==0),int(i==len(ms)-1),agrees,aa,run,
                int(full==m.group()),int(baseline is not None and full==baseline[i]),
                candidate_rank(w),candidate_rank(w)-candidate_rank(r),candidate_rank(w)-top,
                *f,*rf,*[x-y for x,y in zip(f,rf)],*vx,*vy,*[x-y for x,y in zip(vx,cr)],*[x-y for x,y in zip(vy,ca)]]
            rr.append((full,np.asarray(vec,np.float32),k))
        out.append((i,m.start(),m.end(),rr))
    return ms,out
