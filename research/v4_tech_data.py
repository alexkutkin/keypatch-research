import json,random,collections
from pathlib import Path
P=Path('v4')
old=set(json.loads(Path('v2/external_ids.json').read_text())['ru'])
used=set()
for k in ['gh_test','gh_clean']:
 for l in (P/f'{k}.jsonl').open():
  d=json.loads(l);used.add(int(d['id'].removesuffix('-clean').split(':')[1]))
seen=set();rows=[]
for i,l in enumerate((P/'github_ru.json').open()):
 if i in old or i in used:continue
 d=json.loads(l);t=d['correction']
 if not 15<=len(t)<=500 or t.casefold() in seen:continue
 seen.add(t.casefold());rows.append(dict(id=f'gh_other:{i}',raw=t,gold=t,kind='clean'))
random.Random(5931).shuffle(rows);n=min(len(rows)//2,220)
for name,ds in [('tech_val',rows[:n]),('tech_final',rows[n:n+250])]:
 (P/f'{name}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in ds));print(name,len(ds))
