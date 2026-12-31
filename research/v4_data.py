import os,re,json,bz2,random,hashlib,collections
from pathlib import Path
import bench as b
import v3_layout as lay
import v3_data as vd
from v3_natural_swap import is_swap
P=Path('v4')
V=Path('v2');V3=Path('v3')
def stable(s):return int.from_bytes(hashlib.blake2b(s.encode(),digest_size=8).digest(),'little')
def split(text):
    n=stable(text.casefold().strip())%100
    return 'train' if n<75 else 'val' if n<87 else 'test'
def previous_ids():
    ids=set()
    for a in json.loads((V/'corpus_ids.json').read_text()).values():ids.update(a)
    for name in ['integrated_metrics.json','fast_combined_metrics.json']:
        ids.update(json.loads((V3/name).read_text())['ids'])
    for a in json.loads((V3/'swap_metrics.json').read_text())['ids'].values():ids.update(x.removesuffix('-clean') for x in a)
    return ids
def pool():
    used=previous_ids();r=random.Random(397108);rows=collections.defaultdict(list);counts=collections.Counter()
    limits={'train':2200,'val':550,'test':1050};seen=set()
    for ll in ['rus','eng']:
        for line in bz2.open(V/f'{ll}.tsv.bz2','rt',encoding='utf8'):
            p=line.rstrip('\n').split('\t',2)
            if len(p)!=3 or p[0] in used:continue
            id,_,t=p;ws=b.words(t)
            if not 4<=len(ws)<=20 or len(t)>180 or b.lang(t)!=ll[:2]:continue
            if re.search(r'[^A-Za-zА-Яа-яЁё ,.!?;:\'’"«»–—()\-]',t):continue
            k=split(t);key=(ll,k);h=stable(t.casefold())
            if h in seen:continue
            # Only store selected hashes (bounded).
            n=counts[key]=counts[key]+1;a=rows[key];limit=limits[k]
            if len(a)<limit:a.append((id,t));seen.add(h)
            else:
                j=r.randrange(n)
                if j<limit:
                    seen.discard(stable(a[j][1].casefold()));a[j]=(id,t);seen.add(h)
    out={}
    for k in limits:
        a=rows['rus',k]+rows['eng',k];r.shuffle(a);out[k]=a
    return out
def swaps(w,r):
    ii=[i for i in range(len(w)-1) if w[i].lower()!=w[i+1].lower()]
    if not ii:return None
    i=r.choice(ii);return w[:i]+w[i+1]+w[i]+w[i+2:]
def corrupt(id,t,r,kind):
    ms=list(b.TOKEN.finditer(t))
    layout=[i for i,m in enumerate(ms) if m.group().isalpha() and len(m.group())>=1 and not (len(m.group())>1 and m.group().isupper()) and b.lang(m.group()) in ('ru','en')]
    swap=[i for i in layout if len(ms[i].group())>=2 and len(set(ms[i].group().lower()))>1 and not b.protected(ms[i].group())]
    if not layout or not swap:return
    q=[]
    if kind=='swap':
        i=r.choice(swap);q=[(i,swaps(ms[i].group(),r))]
    elif kind=='layout':
        i=r.choice(layout);q=[(i,lay.flip(ms[i].group()))]
    elif kind=='both':
        i=r.choice(swap);j=r.choice([j for j in layout if j!=i] or [i])
        if i==j:return
        q=[(i,swaps(ms[i].group(),r)),(j,lay.flip(ms[j].group()))]
    elif kind=='layoutswap':
        i=r.choice(swap);w=swaps(ms[i].group(),r);q=[(i,lay.flip(w))]
    elif kind=='run':
        runs=[(i,i+1) for i in layout if i+1 in layout and t[ms[i].end():ms[i+1].start()].isspace()]
        if not runs:return
        i,j=r.choice(runs);jj=[i,j]
        if j+1 in layout and r.random()<.5 and t[ms[j].end():ms[j+1].start()].isspace():jj.append(j+1)
        q=[(i,lay.flip(ms[i].group())) for i in jj]
    raw=t
    for i,w in sorted(q,reverse=True):
        m=ms[i];raw=raw[:m.start()]+w+raw[m.end():]
    if raw==t:return
    # Mix genuine other-language text/technical tokens without artificially protecting corruption.
    prefixes=['','ASMR / GraphQL / React API\n','Проверить Node.js 20.11;\n',chr(96)+'const zod = parse(input)'+chr(96)+'\n','Напиши мне: ','Please check: ']
    suffixes=['','\nhttps://example.com/q?a=2','\ngit status --short','\nC:\\src\\test.ts','\nREADME: PostgreSQL','']
    pr=r.choice(prefixes);su=r.choice(suffixes)
    return dict(id=id,raw=pr+raw+su,gold=pr+t+su,kind=kind)
def natural_ru():
    old=set(json.loads((V/'external_ids.json').read_text())['ru'])
    seen=set();rows=[]
    with (P/'github_ru.json').open() as f:
        for i,line in enumerate(f):
            if i in old:continue
            try:r=json.loads(line)
            except ValueError:continue
            # identical normalization not used elsewhere; one swap example per document.
            gold=r['correction'];raw=r['source'];h=stable(gold.casefold())
            if h in seen:continue
            ds=[d for d in vd.make(f'gh_ru:{i}',raw,gold,None) if is_swap(*d['error'])]
            if not ds:continue
            d=ds[0];seen.add(h);rows.append(dict(id=d['id'],raw=d['input'],gold=d['clean'],kind='natural_swap'))
    return rows
def natural_en():
    path=P/'typing_en.jsonl'
    if not path.exists():return {}
    # Use original target and observed typed words; only actual adjacent swap where
    # original and reviewed gold agree; exclude removed rows and alternative targets.
    by=collections.defaultdict(list);seen=set()
    with path.open() as f:
        for line in f:
            r=json.loads(line)
            if r.get('status')=='removed':continue
            a=r.get('typed_words');g=r.get('gold_words');old=r.get('gold_words_original')
            if not a or not g or len(a)!=len(g) or len(g)!=len(old):continue
            sid=str(r['sentence_id']);k=split('MOBILE:'+sid)
            sep=r.get('seps')
            if not sep or len(sep)!=len(g)+1:continue
            # Reconstruct reviewed clean selection, preserving the target separators;
            # actual swap copied in isolation to avoid unrelated memory errors.
            gold=''.join(x+y for x,y in zip(sep,g))+sep[-1]
            for i,(x,y,z) in enumerate(zip(a,g,old)):
                if not x.isalpha() or not y.isalpha() or y!=z or not is_swap(x,y):continue
                if x.casefold() in {v.casefold() for v in (r.get('gold_alts') or [[]]*len(g))[i] or []}:continue
                key=(sid,i,x,y)
                if key in seen:continue
                seen.add(key);w=g.copy();w[i]=x;raw=''.join(x0+y0 for x0,y0 in zip(sep,w))+sep[-1]
                by[k].append(dict(id=f'mobile:{r["pair_id"]}:{i}',raw=raw,gold=gold,kind='natural_swap'))
    rng=random.Random(22)
    for k,v in by.items():
        rng.shuffle(v);by[k]=v[:{'train':1600,'val':500,'test':1000}[k]]
    return by
def add_controls(rows):
    # All rows have same-length source and reference; exact per chunk comparison.
    return [x for r in rows if len(r['raw'])==len(r['gold']) for x in [r,dict(id=r['id']+'-clean',raw=r['gold'],gold=r['gold'],kind='clean')]]
def main():
    pools=pool();r=random.Random(71839);data={}
    for k,ds in pools.items():
        out=[]
        for i,(id,t) in enumerate(ds):
            z=corrupt(id,t,r,['swap','layout','both','layoutswap','run'][i%5])
            if z:out.append(z)
        data['syn_'+k]=add_controls(out)
    # old V3 train/val natural examples for model and threshold only
    for k in ['train','val']:
        rr=[]
        for line in (V3/f'{k}.jsonl').open():
            d=json.loads(line)
            if d['error'] and is_swap(*d['error']):rr.append(dict(id=d['id'],raw=d['input'],gold=d['clean'],kind='natural_swap'))
        data['old_nat_'+k]=add_controls(rr)
    data['gh_test']=add_controls(natural_ru())
    for k,v in natural_en().items():data['mobile_'+k]=add_controls(v)
    for name,rows in data.items():
        (P/(name+'.jsonl')).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
    counts={n:dict(collections.Counter(d['kind'] for d in v)) for n,v in data.items()};print(counts,flush=True)
    (P/'dataset_counts.json').write_text(json.dumps(counts,indent=2))
    (P/'ids.json').write_text(json.dumps({n:[d['id'] for d in ds] for n,ds in data.items()},indent=2))
if __name__=='__main__':main()
