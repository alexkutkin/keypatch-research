from pathlib import Path
import os,bz2,json,pickle,collections,re,sys
import numpy as np
from train_native import load
from rank_experiment import make_choices,Metrics
base=Path(os.environ['KEYPATCH_EXPERIMENT_DIR']); corpus=Path(os.environ['KEYPATCH_RESEARCH_DIR'])
train=load(corpus/'v4',['syn_train','old_nat_train','mobile_train']);val=load(corpus/'v4',['syn_val','old_nat_val','mobile_val','tech_val'])
tr,va=pickle.loads((base/'rank-results.pkl').read_bytes())
ids={r['id'].removesuffix('-clean') for r in val if r['dataset']=='syn_val'}
lang={}
for ll in ['rus','eng']:
 for l in bz2.open(corpus/'v2'/f'{ll}.tsv.bz2','rt',encoding='utf-8'):
  id=l.split('\t',1)[0]
  if id in ids:lang[id]=ll[:2]
assert set(lang)==ids,(len(lang),len(ids))
d=Path(os.environ['KEYPATCH_NATIVE_DIR'])/'data'
lex={l.split('\t')[0]:int(l.split('\t')[1]) for l in (d/'lexicon.tsv').read_text().splitlines() if '\t' in l}
terms={l.strip().lower() for l in (d/'terms.txt').read_text().splitlines() if not l.startswith('#')}
modeltext=(d/'model.tsv').read_text().splitlines();th,gp,bias=map(float,modeltext[0].split('\t'));coef=np.asarray([float(x) for x in modeltext[1].split('\t')])
choices=make_choices(va,coef,bias)
truth=[];by=collections.defaultdict(list)
for g in va:
 for q in g:
  by[q[0]].append(q)
  i,s,e,raw,gold,c,f=q
  if raw!=gold and c==gold:truth.append((i,s,e,sum(a!=b for a,b in zip(raw,gold)),0,1.0,1000));break
# Evaluate per exact corpus language and corruption category.
rows=[dict(r) for r in val]
for r in rows:
 if r['dataset']=='syn_val':r['dataset']='syn_'+lang[r['id'].removesuffix('-clean')]+'_'+r['kind']
m=Metrics(choices,rows); o=Metrics(truth,rows)
kinds=sorted(set(r['dataset'] for r in rows if r['dataset'].startswith('syn_')))
out={k:{'linear':m.eval(th,gp,[k]),'oracle':o.eval(.5,0,[k])} for k in kinds}
print(json.dumps({k:[v['linear']['fixed'],v['oracle']['fixed'],v['oracle']['dirty']] for k,v in out.items()},ensure_ascii=False))
# Classify missing exact corrections on intended Russian whitespace chunks.
# Build gold-aligned patch reconstruction from oracle. Any reason is a conservative
# heuristic, not a confirmed exact code path unless separately reproduced.
patches=collections.defaultdict(list)
for i,s,e,*_ in truth: patches[i].append((s,e,val[i]['gold'][s:e]))
miss=collections.Counter(); examples=collections.defaultdict(list)
wordpat=re.compile(r'[A-Za-zА-Яа-яЁё]+')
for i,r in enumerate(rows):
 if not r['dataset'].startswith('syn_ru_') or r['kind']=='clean':continue
 raw,gold=r['raw'],r['gold']; repaired=raw
 for s,e,t in sorted(patches[i],reverse=True): repaired=repaired[:s]+t+repaired[e:]
 for w in re.finditer(r'\S+',raw):
  s,e=w.span();a,b=w.group(),gold[s:e]
  if a==b or repaired[s:e]==b:continue
  # The intended gold word in the chunk; this experiment is on constrained edits.
  ws=list(wordpat.finditer(b))
  g=max([w.group() for w in ws],key=len,default='')
  # If gold word has leading or trailing punct in raw at the corresponding positions,
  # native scan starts/ends at letters; if lexical evidence missing etc.
  if not g:reason='no gold alphabetic word'
  else:
   gw=max(ws,key=lambda q:len(q.group()));a_word=a[gw.start():gw.end()]
   letter=lambda x: bool(re.fullmatch(r'[A-Za-zА-Яа-яЁё]',x))
   if len(g)<2:reason='single-character gold'
   elif not letter(a_word[0]) or not letter(a_word[-1]):reason='layout punctuation at word edge'
   elif g.lower() in terms:reason='target protected term'
   elif g.lower() not in lex:reason='gold missing from shipped lexicon'
   elif a.lower() in terms or a_word.lower() in terms:reason='source protected term'
   elif any(g.lower().endswith(x) for x in ['.ts','.ru']):reason='other'
   else:reason='other guard/span/mapping'
  miss[(r['kind'],reason)]+=1
  if len(examples[reason])<3:examples[reason].append((a,b))
print('missing',sum(miss.values()),collections.Counter({k:sum(v for (kind,rr),v in miss.items() if rr==k) for k in examples}))

(base/'candidate-diagnosis.json').write_text(json.dumps({'exact_lang':out,'missing_by_reason':{str(k):v for k,v in miss.items()}},ensure_ascii=False,indent=2))
