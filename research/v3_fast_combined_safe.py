import json,re,time,bz2,random,hashlib
from pathlib import Path
import numpy as np
import bench as b
import v3_layout as lay
P=Path('v3')
def sample():
    used=set()
    for ids in json.loads(Path('v2/corpus_ids.json').read_text()).values():used.update(ids)
    used.update(json.loads((P/'integrated_metrics.json').read_text())['ids']);
    for arr in json.loads((P/'swap_metrics.json').read_text())['ids'].values():used.update(x.removesuffix('-clean') for x in arr)
    rng=random.Random(93217);pool=[]
    for ll in ['rus','eng']:
        arr=[];n=0
        for line in bz2.open(Path('v2')/f'{ll}.tsv.bz2','rt',encoding='utf8'):
            p=line.rstrip('\n').split('\t',2)
            if len(p)!=3 or p[0] in used:continue
            t=p[2];ws=b.words(t)
            if not 6<=len(ws)<=20 or len(t)>160 or b.lang(t)!=ll[:2]:continue
            if re.search(r'[^A-Za-zА-Яа-яЁё ,.!?;:\'’"«»–—()\-]',t):continue
            n+=1
            if len(arr)<400:arr.append((p[0],t))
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
import v3_swap as swap
from collections import Counter,defaultdict
def correct(text):
    t,p=lay.layout(text,1.4,2)
    # Layout mapping is character-for-character; keep its patches from second pass.
    assert len(t)==len(text)
    q=[(a,z,w) for a,z,w,s,g,f,k in swap.patch_candidates(t) if s>=0 and g>=0 and f<2.5 and not k and not any(a<e and z>b for b,e,_ in p)]
    for a,z,w in reversed(q):t=t[:a]+w+t[z:]
    return t,p+q
def main():
    swap.train()
    ds=sample();m=defaultdict(Counter);times=[]
    for d in ds:
        ts=time.perf_counter();out,ps=correct(d['raw']);times.append((time.perf_counter()-ts)*1000)
        k=d['kind'];m[k]['n']+=1;m[k]['exact']+=out==d['gold'];m[k]['changed']+=out!=d['raw'];m[k]['patches']+=len(ps)
    longer=[]
    for i in range(0,len(ds)-9,10):
        raw='\n\n'.join(d['raw'] for d in ds[i:i+10]);gold='\n\n'.join(d['gold'] for d in ds[i:i+10]);st=time.perf_counter();out,ps=correct(raw);longer.append(((time.perf_counter()-st)*1000,len(raw),out==gold))
    def percent(ts):return dict(n=len(ts),p50=float(np.percentile(ts,50)),p95=float(np.percentile(ts,95)),p99=float(np.percentile(ts,99)))
    r={'metrics':{k:dict(n) for k,n in m.items()},'latency_ms':percent(times),'long_latency_ms':percent([x[0] for x in longer]),'long_chars_median':float(np.median([x[1] for x in longer])),'long_exact':sum(x[2] for x in longer),'ids':[d['id'] for d in ds]}
    (P/'fast_combined_safe_metrics.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='ids'},flush=True)
if __name__=='__main__':main()
