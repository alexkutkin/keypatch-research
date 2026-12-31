"""Frozen complementary tests before reading model's test metrics."""
import json,random,collections
from pathlib import Path
from v4_data import P,split,stable
from v3_data import make
from v3_natural_swap import is_swap
def main():
    old=set(json.loads(Path('v2/external_ids.json').read_text())['ru'])
    gh_used={d['id'].removesuffix('-clean').split(':')[1] for l in (P/'gh_test.jsonl').open() for d in [json.loads(l)]}
    gh=[]
    for i,line in enumerate((P/'github_ru.json').open()):
        if i in old or str(i) in gh_used:continue
        d=json.loads(line);t=d['correction']
        if not 15<=len(t)<=500:continue
        gh.append(dict(id=f'gh_clean:{i}',raw=t,gold=t,kind='clean'))
    random.Random(199).shuffle(gh);gh=gh[:400]
    mobile=[];seen=set()
    for l in (P/'typing_en.jsonl').open():
        d=json.loads(l)
        if split('MOBILE:'+str(d['sentence_id']))!='test' or d.get('status')=='removed':continue
        typed=d['typed_words'];gold=d['gold_words'];original=d['gold_words_original'];seps=d['seps']
        if not (len(typed)==len(gold)==len(original)==len(seps)-1):continue
        pairs=[(x,y,z) for x,y,z in zip(typed,gold,original) if x!=y]
        if not pairs or not all(y==z and x.isalpha() and y.isalpha() and is_swap(x,y) for x,y,z in pairs):continue
        raw=''.join(a+b for a,b in zip(seps,typed))+seps[-1];target=''.join(a+b for a,b in zip(seps,gold))+seps[-1]
        if raw!=d['typed_text'] or len(raw)!=len(target) or (raw,target) in seen:continue
        seen.add((raw,target));mobile.extend([dict(id=f'mobile_full:{d["pair_id"]}',raw=raw,gold=target,kind='natural_full'),dict(id=f'mobile_full:{d["pair_id"]}-clean',raw=target,gold=target,kind='clean')])
    med=[];seen=set()
    if (P/'med_ru.json').exists():
        for i,line in enumerate((P/'med_ru.json').open()):
            d=json.loads(line);gold=d['correction'];raw=d['source']
            if gold.casefold() in seen:continue
            ds=[z for z in make(f'med:{i}',raw,gold,None) if is_swap(*z['error'])]
            if not ds:continue
            z=ds[0];seen.add(gold.casefold())
            med.extend([dict(id=z['id'],raw=z['input'],gold=z['clean'],kind='natural_swap'),dict(id=z['id']+'-clean',raw=z['clean'],gold=z['clean'],kind='clean')])
    for name,rows in [('gh_clean',gh),('mobile_full_test',mobile),('med_test',med)]:
        (P/f'{name}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
        print(name,len(rows),flush=True)
if __name__=='__main__':main()
