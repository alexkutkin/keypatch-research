import re,random,json,time
from pathlib import Path
from functools import lru_cache
from collections import Counter
import numpy as np
from wordfreq import zipf_frequency
import bench as b
import pymorphy3
MORPH=pymorphy3.MorphAnalyzer()
P=Path('v3')
PROT=re.compile(r"\x60[^\x60]*\x60|https?://[^\s]+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?:[A-Za-z]:[\\/]|/)[^\s]+|\b[\w-]+\.(?:ts|tsx|js|json|py|exe|dll|ru|com|md|txt)\b|\b(?:git|npm|pnpm|yarn|pip|uv|docker)\b[^\n;]*|--[\w-]+",re.I)
E2R=dict(zip(b.EN,b.RU));R2E=dict(zip(b.RU,b.EN))
for a,c in zip(b.EN,b.RU):
    if a.isalpha():E2R[a.upper()]=c.upper();R2E[c.upper()]=a.upper()
for a,c in zip('{}:"<>~','ХЪЖЭБЮЁ'):
    E2R[a]=c;R2E[c]=a
def flip(w):
    m=E2R if b.lang(w)=='en' else R2E
    return ''.join(m.get(c,c) for c in w)
CHUNK=re.compile(r'[^\s]+')
@lru_cache(maxsize=100000)
def fr(w):
    l=b.lang(w)
    return zipf_frequency(w.lower(),l) if l in ('en','ru') and w.isalpha() else 0
def layout(text,delta=2.2,minf=2.6):
    protect=[(m.start(),m.end()) for m in PROT.finditer(text)]
    chunks=list(CHUNK.finditer(text));best=[]
    for i,m in enumerate(chunks):
        raw=m.group();cand=[]
        if any(m.start()<e and m.end()>a for a,e in protect) or re.search(r'[0-9_/@\\]',raw):best.append(None);continue
        for a in range(min(2,len(raw))+1):
            for e in range(min(2,len(raw)-a)+1):
                s=raw[a:len(raw)-e if e else len(raw)]
                if any(c.isalpha() for c in raw[:a]+(raw[-e:] if e else '')):continue
                if len(s)<2 or not any(c.isalpha() for c in s) or s.isupper() or any(c.isupper() for c in s[1:]):continue
                if b.lang(s) not in ('en','ru'):continue
                v=flip(s)
                if not v.isalpha() or b.lang(v)==b.lang(s):continue
                f=fr(v);f0=fr(s)
                if b.lang(v)=='ru' and MORPH.word_is_known(v.lower()):f=max(f,2.4)
                stripped=s.strip('.,;:\'"!?[]{}()<>')
                if stripped and stripped.isalpha():f0=max(f0,fr(stripped))
                if f<minf:continue
                agree=0
                for j in range(max(0,i-2),min(len(chunks),i+3)):
                    if j==i:continue
                    z=chunks[j].group().strip('.,;:!?()[]{}"\'')
                    if fr(z)>=2 and b.lang(z)==b.lang(v):agree+=1
                score=f-f0+.27*agree-.10*(a+e)
                if s[-1] in '.,;:\'"' and fr(flip(s[:-1]))>=2.6:score-=.8 if i+1<len(chunks) else 1.5
                cand.append((score,m.start()+a,m.end()-e,v,s,f,f0,agree))
        best.append(max(cand,default=None))
    patch=[]
    for i,c in enumerate(best):
        if not c:continue
        score,a,e,v,s,f,f0,agree=c
        adjacent=any(t and (t[0]>=delta+.6 and len(t[4])>=4 and b.lang(t[3])==b.lang(v)) for t in best[max(0,i-2):i]+best[i+1:i+3])
        if score>=delta and (len(s)>=4 or agree>=1 or adjacent) and (f0<1.8 or (adjacent or agree>=2) and score>=delta+1):
            patch.append((a,e,v))
    out=text
    for a,e,v in reversed(patch):out=out[:a]+v+out[e:]
    return out,patch
def build(split):
    rng=random.Random(741 if split=='val' else 819)
    files=['val'] if split=='val' else ['ru_test','en_test','ru_domain']
    pool=[json.loads(l) for s in files for l in (P/f'{s}.jsonl').open()];pool=[d for d in pool if d['error'] is None]
    if split=='extra':
        from v3_data import load_ru,load_en,make
        used={d['id'].removesuffix('-clean').rsplit(':',2)[0] for d in pool}
        seen={d['clean'].casefold() for d in pool}
        new=[]
        for loader in [load_ru('MultidomainGold_test'),load_ru('RUSpellRU_test')]:
            for id,src,gold,pr in loader:
                if id in used or gold.casefold() in seen or not 4<=len(b.words(gold))<=40 or len(gold)>330:continue
                if b.lang(gold)!='ru':continue
                seen.add(gold.casefold());new.append(dict(id=id,clean=gold,lang='ru'))
        refs=(P/'jfleg_test.ref0').read_text().splitlines()
        for i,gold in enumerate(refs):
            if f'jfleg_test:{i}' in used or gold.casefold() in seen:continue
            if not 4<=len(b.words(gold))<=40 or len(gold)>330:continue
            seen.add(gold.casefold());new.append(dict(id=f'jfleg_test:{i}',clean=gold,lang='en'))
        pool=new
    rng.shuffle(pool);pool=pool[:160 if split=='val' else 600]
    rows=[]
    for i,d in enumerate(pool):
        tt=d['clean'];ms=[m for m in b.TOKEN.finditer(tt) if m.group().isalpha() and len(m.group())>=3 and not m.group().isupper() and b.lang(m.group())==d['lang']]
        if not ms:continue
        m=rng.choice(ms);raw=tt[:m.start()]+flip(m.group())+tt[m.end():];patch=[(m.start(),m.start()+len(flip(m.group())),m.group())]
        if i%3==0:
            prefix=['ASMR / React API: ','Проверь GraphQL и Next.js: ',chr(96)+'const result = x + 1'+chr(96)+'\n'][(i//3)%3]
            raw=prefix+raw;tt=prefix+tt;patch=[(x+len(prefix),y+len(prefix),z) for x,y,z in patch]
        if i%5==0:
            tail=['\nhttps://example.com/q?a=2','\nC:\\src\\test.ts','\ngit status'][(i//3)%3]
            raw+=tail;tt+=tail
        if raw==tt:continue
        rows.extend([dict(id=d['id'],raw=raw,gold=tt,patch=patch,collision=not flip(m.group()).isalpha()),dict(id=d['id']+'-ctrl',raw=tt,gold=tt,patch=[],collision=False)])
    return rows
def evalset(rows,delta,minf):
    m=Counter();times=[]
    for d in rows:
        t=time.perf_counter();out,p=layout(d['raw'],delta,minf);times.append((time.perf_counter()-t)*1000)
        clean=d['raw']==d['gold'];m['clean' if clean else 'dirty']+=1;m['changes']+=len(p)
        if clean:m['clean_damage']+=out!=d['raw']
        else:m['fixed']+=out==d['gold'];m['collision']+=d['collision'];m['collision_fixed']+=d['collision'] and out==d['gold']
        m['correct_patches']+=len(set(p)&set(map(tuple,d['patch'])))
    m=dict(m);m.update(recall=m.get('fixed',0)/max(1,m.get('dirty',0)),precision=m.get('correct_patches',0)/max(1,m.get('changes',0)),control_rate=m.get('clean_damage',0)/max(1,m.get('clean',0)),latency_ms=dict(p50=float(np.percentile(times,50)),p95=float(np.percentile(times,95)),p99=float(np.percentile(times,99))))
    return m
def main():
    val=build('val');test=build('extra')
    variants=[]
    for d in [1.4,1.8,2.2,2.6,3,3.4]:
        for f in [2,2.4,2.8,3.2]:
            r=evalset(val,d,f);variants.append((d,f,r))
    feasible=[q for q in variants if q[2]['precision']>=.96 and q[2]['control_rate']<=.01]
    d,f,r=max(feasible or variants,key=lambda q:q[2]['recall'] if feasible else q[2]['recall']+.5*q[2]['precision']-3*q[2]['control_rate'])
    import v3_layout_initial as initial
    newfunc=globals()['layout'];globals()['layout']=initial.layout
    old=evalset(test,1.4,2)
    globals()['layout']=newfunc
    res=dict(previous_rule=old,params=[d,f],feasible=bool(feasible),val=r,test=evalset(test,d,f),test_ids=[x['id'] for x in test]);(P/'layout2_metrics.json').write_text(json.dumps(res,indent=2))
    print({k:v for k,v in res.items() if k!='test_ids'})
    examples=['Я хочу gthtgbcfnm React API.','Это hf,jnftn.','Давай gjcvjnhbv, что произошло.','Please check еру response.','ASMR / npm install zod --save\nhttps://example.com/abc','Я думаю, это смешной мем.','Please read the README before opening the PR.']
    for x in examples:print(repr(x),repr(layout(x,d,f)[0]))
if __name__=='__main__':main()
