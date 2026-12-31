import json
from pathlib import Path
from collections import Counter
import v3_swap as s
from v3_data import load_ru,load_en,make
P=Path('v3')
def is_swap(x,y):
    if len(x)!=len(y):return False
    a=x.lower();b=y.lower();ix=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]
    return len(ix)==2 and ix[1]==ix[0]+1 and a[ix[0]]==b[ix[1]] and a[ix[1]]==b[ix[0]]
def main():
    s.train();seen=set();used=set()
    for name in ['train','val','ru_test','ru_domain','en_test']:
        for line in (P/f'{name}.jsonl').open():
            d=json.loads(line);seen.add(d['clean'].casefold());used.add(d['id'].removesuffix('-clean').rsplit(':',2)[0])
    rows=[];count=Counter()
    for name,loader in [('ru_test',load_ru('RUSpellRU_test')),('ru_domain',load_ru('MultidomainGold_test')),('en_test',load_en('test'))]:
        for id,src,gold,pr in loader:
            if id in used or gold.casefold() in seen:continue
            ds=[d for d in make(id,src,gold,pr) if is_swap(*d['error'])]
            if not ds:continue
            d=ds[0];seen.add(gold.casefold());count[name]+=1;rows.extend([(d['id'],d['input'],d['clean'],s.patch_candidates(d['input'])),(d['id']+'-clean',d['clean'],d['clean'],s.patch_candidates(d['clean']))])
    r=dict(metrics=s.evaluate(rows,0,0,False),by=dict(count),ids=[d[0] for d in rows]);(P/'natural_swap_extra_metrics.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='ids'},flush=True)
if __name__=='__main__':main()
