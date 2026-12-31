import re,json,hashlib,random,collections,difflib
from pathlib import Path
from rapidfuzz.distance import OSA
import bench as b
from wordfreq import zipf_frequency
P=Path('v3')
def hashkey(s):return hashlib.sha256(s.encode()).hexdigest()
def pairs(raw,gold):
    r=list(b.TOKEN.finditer(raw));g=list(b.TOKEN.finditer(gold))
    matcher=difflib.SequenceMatcher(None,[m.group().lower() for m in r],[m.group().lower() for m in g],autojunk=False)
    for op,a,z,c,d in matcher.get_opcodes():
        if op!='replace' or z-a!=d-c:continue
        for i,j in zip(range(a,z),range(c,d)):
            x,y=r[i].group(),g[j].group()
            if len(x)<3 or len(y)<3 or not x.isalpha() or not y.isalpha() or b.lang(x)!=b.lang(y) or b.lang(y) not in ('ru','en'):continue
            if x.lower().replace('ё','е')==y.lower().replace('ё','е') or OSA.distance(x.lower(),y.lower())!=1:continue
            if x.isupper() or y.isupper():continue
            yield x,y,i,j,g[j].start(),g[j].end()
def make(id,raw,gold,preferred=None):
    if not 3<=len(b.words(gold))<=40 or len(gold)>330:return []
    out=[]
    for x,y,i,j,s,e in pairs(raw,gold):
        if preferred is not None and (x,y,i) not in preferred:continue
        inp=gold[:s]+x+gold[e:];ws=b.words(inp);gs=b.words(gold)
        if len(ws)!=len(gs) or sum(a!=b for a,b in zip(ws,gs))!=1:continue
        types=['clean']*len(ws);types[j]='natural'
        out.append(dict(id=f'{id}:{i}:{j}',input=inp,clean=gold,raw=ws,gold=gs,kind=types,lang=b.lang(y),error=[x,y],position=j))
    return out
def load_ru(name):
    for i,line in enumerate((P/(name+'.json')).open()):
        try:r=json.loads(line);yield f'{name}:{i}',r['source'],r['correction'],None
        except (ValueError,KeyError):continue
def load_en(split):
    files=[(P/f'jfleg_{split}.{name}').read_text().splitlines() for name in ['src','ref0','ref1','ref2','ref3']]
    old=json.loads(Path('v2/external_ids.json').read_text())['en']
    print('previous EN IDs sample',str(old[:3])[:200])
    for i,(src,*refs) in enumerate(zip(*files)):
        if split=='test' and i in old:continue
        support=collections.Counter()
        for ref in refs:support.update(set((x,y,j) for x,y,j,*_ in pairs(src,ref)))
        preferred={k for k,n in support.items() if n>=2}
        if preferred:
            best=max(refs,key=lambda ref:sum((x,y,j) in preferred for x,y,j,*_ in pairs(src,ref)))
            yield f'jfleg_{split}:{i}',src,best,preferred
def control(d):
    w=d['gold'];return dict(id=d['id']+'-clean',input=d['clean'],clean=d['clean'],raw=w,gold=w,kind=['clean']*len(w),lang=d['lang'],error=None)
def main():
    seen=set();splits=collections.defaultdict(list);counts={}
    for name,loader in [('ru_train',load_ru('RUSpellRU_train')),('en_train',load_en('dev')),('ru_test',load_ru('RUSpellRU_test')),('ru_domain',load_ru('MultidomainGold_test')),('en_test',load_en('test'))]:
        rows=[]
        for id,src,gold,pr in loader:
            key=hashkey(gold.casefold())
            if key in seen:continue
            ds=make(id,src,gold,pr)
            if not ds:continue
            seen.add(key);rows.append(ds[0])
        random.Random(5431).shuffle(rows);counts[name]=len(rows)
        if name.endswith('_train'):
            n=min(len(rows),700 if name.startswith('ru') else 350);rows=rows[:n]
            for i,d in enumerate(rows):splits['val' if i%4==0 else 'train'].append(d)
        else:splits[name]=rows[:450]
    for name,rows in splits.items():
        # Include every counterpart in evaluation; use same paired protocol for learning.
        out=[d0 for d in rows for d0 in [d,control(d)]]
        random.Random(782).shuffle(out)
        (P/(name+'.jsonl')).write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in out))
    print('eligible',counts,'selected',{k:len(v) for k,v in splits.items()})
    (P/'dataset_counts.json').write_text(json.dumps({'eligible':counts,'selected':{k:len(v) for k,v in splits.items()}},indent=2))
if __name__=='__main__':main()
