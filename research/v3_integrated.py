"""Experimental full-selection pipeline. No OS hooks, no clipboard. Deterministic edit patches."""
import json,re,time,bz2,random,hashlib
from pathlib import Path
import numpy as np
import lightgbm as lgb
import bench as b
import v3_rank as rank
import v3_layout as lay
import v2_bench as v
P=Path('v3')
def sample():
    used=set()
    for ids in json.loads(Path('v2/corpus_ids.json').read_text()).values():used.update(ids)
    rng=random.Random(3017);pool=[]
    for ll in ['rus','eng']:
        arr=[];n=0
        for line in bz2.open(Path('v2')/f'{ll}.tsv.bz2','rt',encoding='utf8'):
            p=line.rstrip('\n').split('\t',2)
            if len(p)!=3 or p[0] in used:continue
            t=p[2];ws=b.words(t)
            if not 6<=len(ws)<=20 or len(t)>160 or b.lang(t)!=ll[:2]:continue
            if re.search(r'[^A-Za-zА-Яа-яЁё ,.!?;:\'’"«»–—()\-]',t):continue
            n+=1
            if len(arr)<200:arr.append((p[0],t))
            else:
                j=rng.randrange(n)
                if j<200:arr[j]=(p[0],t)
        pool+=arr
    rng.shuffle(pool);out=[]
    for idx,(id,text) in enumerate(pool):
        # two independent source texts, not a template known to the model. Include tech/code.
        kind=['swap','layout','both','clean'][idx%4]
        ws=list(b.TOKEN.finditer(text));valid=[m for m in ws if len(m.group())>=4 and m.group().isalpha() and not m.group().isupper() and len(set(m.group().lower()))>1]
        if len(valid)<2:continue
        selected=rng.sample(valid,2 if kind=='both' else 1);p=[]
        for i,m in enumerate(selected):
            old=m.group();k='swap' if kind=='swap' or kind=='both' and i==0 else 'layout' if kind!='clean' else 'clean'
            if k=='swap':
                possible=[i for i in range(len(old)-1) if old[i].lower()!=old[i+1].lower()]
                i=rng.choice(possible);new=old[:i]+old[i+1]+old[i]+old[i+2:]
            elif k=='layout':new=lay.flip(old)
            else:new=old
            if old!=new:p.append((m.start(),m.end(),new))
        raw=text
        for a,z,t in sorted(p,reverse=True):raw=raw[:a]+t+raw[z:]
        prefix=['ASMR / GraphQL / React API\n','Проверить Node.js 20.11;\n',chr(96)+'const zod = parse(input)'+chr(96)+'\n',''][idx%4]
        suffix=['\nhttps://example.com/q?a=2','\ngit status --short','\nC:\\src\\test.ts','\nREADME: PostgreSQL'][idx%4]
        out.append(dict(id=id,raw=prefix+raw+suffix,gold=prefix+text+suffix,kind=kind,dirty=len(p)))
    return out
def render(text,chunk,words,mode):
    ms=list(b.TOKEN.finditer(text));ps=[]
    prot=[(m.start(),m.end()) for m in lay.PROT.finditer(text)]
    # Preserve offset spans covered by layout stage, unknown technical token shapes, and original punctuation.
    for m,(q,i,j,margin,second) in zip(ms,words):
        raw=q['raw']
        if any(m.start()<z and m.end()>a for a,z in prot) or b.protected(raw):continue
        if mode=='safe_swap':
            # Narrow specialization to user's main error: only adjacent letter swaps.
            cand=q['base'];change=v.editspec(raw,cand)[0]=='swap' and q['base_margin']>=0
        else:
            cand=q['cands'][j];change=j and margin>=4
        if change:ps.append((m.start(),m.end(),cand))
    out=text
    for a,z,t in reversed(ps):out=out[:a]+t+out[z:]
    return out
def main():
    rank.channel();mods,w=rank.setup();model=lgb.Booster(model_file=str(P/'ranker.txt'))
    ds=sample();lp=[lay.layout(d['raw'],1.4,2)[0] for d in ds]
    dummy=[dict(id=d['id'],input=t,clean=t,raw=b.words(t),gold=b.words(t),kind=['clean']*len(b.words(t)),lang=b.lang(t),error=None) for d,t in zip(ds,lp)]
    ch=rank.choices(rank.generate('integrated',dummy,mods,w),model)
    from collections import Counter,defaultdict
    res={}
    for mode in ['v3_full','safe_swap']:
        m=defaultdict(Counter)
        for d,t,(q,ws) in zip(ds,lp,ch):
            out=render(t,q,ws,mode);k=d['kind'];m[k]['n']+=1;m[k]['exact']+=out==d['gold'];m[k]['changed']+=out!=d['raw'];m[k]['layout_only_exact']+=t==d['gold']
        res[mode]={k:dict(n) for k,n in m.items()}
    (P/'integrated_metrics.json').write_text(json.dumps({'metrics':res,'ids':[d['id'] for d in ds]},indent=2));print(res,flush=True)
if __name__=='__main__':main()
