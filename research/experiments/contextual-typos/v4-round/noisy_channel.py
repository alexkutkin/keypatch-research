"""Smoothed edit-channel evidence from separately annotated train rows.
Based on Brill & Moore (ACL 2000) and Sorokin (2017); not a direct reproduction.
The gold text is used only while fitting corpus statistics, never during inference.
"""
from pathlib import Path
import collections,math,json,functools
from v2.freeze import kind,toks,alignment,TYPES,RU
ROOT=Path(__file__).parent
def edit_events(x,y):
 # model observed x given intended y; generate all one-edit alignments,
 # and expand event with neighboring characters on both sides.
 k=kind(x,y)
 if k not in TYPES:return []
 events=[]
 if k=='missing':
  for i in range(len(y)):
   if y[:i]+y[i+1:]==x:events.append((i,1,0))
 elif k=='extra':
  for i in range(len(x)):
   if x[:i]+x[i+1:]==y:events.append((i,0,1))
 elif k=='swap':
  i=next(i for i,(a,b) in enumerate(zip(x,y)) if a!=b);events.append((i,2,2))
 else:
  i=next(i for i,(a,b) in enumerate(zip(x,y)) if a!=b);events.append((i,1,1))
 out=[]
 for i,ny,nx in events:
  z='^'+y+'$';q='^'+x+'$';j=i+1
  forms=[]
  for l,r in [(0,0),(1,0),(0,1),(1,1),(2,2)]:
   a=max(0,j-l);b=min(len(z),j+ny+r);c=min(len(q),j+nx+r)
   forms.append((z[a:b],q[a:c],k))
  out.append(forms)
 return out
class Channel:
 def __init__(self,include_v2_train=True):
  self.count=collections.Counter();self.denom=collections.Counter();self.pair=collections.Counter();self.cleanwords=collections.Counter();self.kindcount=collections.Counter()
  seen=set()
  def add(s,g):
   if (s,g) in seen:return
   seen.add((s,g))
   b=toks(g);a=toks(s);mp=alignment(s,g)
   for w in b:
    if RU.fullmatch(w):
     self.cleanwords[w]+=1;z='^'+w+'$';self.denom['']+=len(w)+1
     for ln in range(1,7):
      for i in range(len(z)-ln+1):self.denom[z[i:i+ln]]+=1
   for i,y in mp.items():
    x=a[i];k=kind(x,y)
    if k not in TYPES:continue
    ev=edit_events(x,y)
    if not ev:continue
    self.pair[x,y]+=1;self.kindcount[k]+=1
    for forms in ev:
     for e in forms:self.count[e]+=1/len(ev)
  for file in sorted((ROOT/'corpora').glob('*_train.json')):
   for r in map(json.loads,file.open()):add(r['source'],r['correction'])
  # v2 training examples are disjoint from v2 dev and v3.
  for r in map(json.loads,(ROOT/'v2/frozen_rows.jsonl').open()):
   if include_v2_train and r['split']=='train':add(r['source'],r['correction'])
 @functools.lru_cache(maxsize=100000)
 def features(self,x,y):
  forms=edit_events(x,y);out=[]
  if not forms:return [0.]*14
  for i in range(5):
   cs=[self.count[f[i]] for f in forms]
   # denominator is n-gram occurrence count; empty event uses rough exposure.
   ps=[min(1.,(self.count[f[i]]+.1)/(self.denom[f[i][0]]+10)) for f in forms]
   out.extend([math.log1p(max(cs)),math.log(max(ps))])
  return out+[math.log1p(self.pair[x,y]),math.log1p(self.cleanwords[y]),math.log1p(self.cleanwords[x]),math.log1p(self.kindcount[kind(x,y)])]
