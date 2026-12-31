import json,collections,re,sys,functools,math
from pathlib import Path
D=Path(__file__).parent
from freeze import PAT,kind,toks,alignment,TYPES
import pymorphy3,wordfreq
m=pymorphy3.MorphAnalyzer();wf=wordfreq.get_frequency_dict('ru','large')
@functools.lru_cache(maxsize=200000)
def known(x):return m.word_is_known(x)
def zipf(w):return math.log10(wf[w])+9 if w in wf and wf[w]>0 else 0.
DUP=re.compile(r'([бвгджзйклмнпрстфхцчшщ])\1')
def propose(w):
 if len(w)<4 or len(w)>30 or not w.islower() or not re.fullmatch('[а-яё]+',w) or known(w) or zipf(w)>0:return None
 matches=list(DUP.finditer(w));opts=[]
 for mt in matches:
  a,b=mt.span()
  if (a and w[a-1]==w[a]) or (b<len(w) and w[b]==w[a]):continue
  y=w[:a]+w[a+1:]
  if known(y) and zipf(y)>=1.:opts.append(y)
 return opts[0] if len(set(opts))==1 else None
if __name__=='__main__':
 rows=list(map(json.loads,(D/'frozen_rows.jsonl').open()));by=collections.defaultdict(collections.Counter)
 for r in rows:
  mp=alignment(r['source'],r['correction']);ms=list(PAT.finditer(r['source']));split=r['split']
  for i,t in enumerate(ms):
   x=t.group();y=mp.get(i);p=propose(x)
   if p is None or y is None:continue
   by[split]['changed']+=1;by[split]['correct']+=p==y and p!=x;by[split]['clean_damage']+=x==y
 for k,v in by.items():print(k,dict(v),'precision',v['correct']/v['changed'])
 (D/'repeat_rule_results.json').write_text(json.dumps(by,ensure_ascii=False,indent=2))
