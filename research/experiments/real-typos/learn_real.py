import sys,os,re,json,collections,difflib,hashlib,math,time,functools
from pathlib import Path
import wordfreq,numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from eval_real import D,pattern,ru,kind,tokens,run,assess
A='абвгдеёжзийклмнопрстуфхцчшщъыьэюя'
WF=wordfreq.get_frequency_dict('ru','large')
UNI={a:int(b) for a,b in (x.rstrip('\n').split('\t') for x in (D/'data/lexicon.tsv').open())}
BI={ (a,b):int(c) for a,b,c in (x.rstrip('\n').split('\t') for x in (D/'data/bigrams.tsv').open())}
TERMS=set(x.strip().casefold() for x in (D/'data/terms.txt').open() if x.strip() and not x.startswith('#'))
train=[];test={}
for f in sorted((D/'corpora').glob('*_train.json')):train.extend(json.loads(l) for l in f.open())
for f in sorted((D/'corpora').glob('*_test.json')):test[f.stem]=[json.loads(l) for l in f.open()]
# Split by normalized reference, exclude exact normalized source/reference overlap against tests.
key=lambda s:' '.join(tokens(s))
testkeys={key(r['correction']) for rows in test.values() for r in rows}|{key(r['source']) for rows in test.values() for r in rows}
seen=set();tr=[];dev=[]
for r in train:
 k=key(r['correction']);q=key(r['source'])
 if not k or k in testkeys or q in testkeys or (k,q) in seen:continue
 seen.add((k,q));h=int(hashlib.sha256(k.encode()).hexdigest()[:8],16)
 (dev if h%5==0 else tr).append(r)
TC=collections.Counter();TB=collections.Counter()
for r in tr:
 w=tokens(r['correction']);TC.update(w);TB.update(zip(w,w[1:]))
VOC=set(WF)|set(UNI)|set(TC)
print('train/dev',len(tr),len(dev),'vocab',len(VOC),flush=True)
def log(x):return math.log1p(x)
def wzip(w):return math.log10(WF[w])+9 if w in WF and WF[w]>0 else 0.
def frequency(w):return max(wzip(w),1.2*math.log10(1+UNI.get(w,0)),1.0*math.log10(1+TC.get(w,0)))
@functools.lru_cache(maxsize=60000)
def candidates(x):
 if len(x)<3 or len(x)>32 or x in TERMS or not ru.fullmatch(x):return ()
 # Strong frequent words aren't candidates: preserve valid language rather than fix grammar.
 if frequency(x)>=5.0 or UNI.get(x,0)>=2000:return ()
 q={}
 def add(w,op,i,repeat=0,near=0):
  if w!=x and w in VOC and ru.fullmatch(w) and (len(w)>=2) and w.replace('ё','е')!=x.replace('ё','е'):
   v=(w,op,i,repeat,near)
   if w not in q or repeat>q[w][3]:q[w]=v
 rows=['йцукенгшщзхъ','фывапролджэ','ячсмитьбю']
 pos={c:(r,j+(.25 if r==1 else .5 if r==2 else 0)) for r,row in enumerate(rows) for j,c in enumerate(row)}
 for i,ch in enumerate(x):
  add(x[:i]+x[i+1:],1,i,int((i>0 and x[i-1]==ch) or (i+1<len(x) and x[i+1]==ch)))
  if i+1<len(x):add(x[:i]+x[i+1]+ch+x[i+2:],3,i)
  for c in A:
   if c!=ch:
    p=pos.get(ch); z=pos.get(c);near=int(p is not None and z is not None and abs(p[0]-z[0])<=1 and abs(p[1]-z[1])<=1.2)
    add(x[:i]+c+x[i+1:],2,i,0,near)
 for i in range(len(x)+1):
  for c in A:add(x[:i]+c+x[i:],0,i,int((i>0 and x[i-1]==c) or (i<len(x) and x[i]==c)))
 # Retain deletion and transpositions regardless of rarity; all other ops capped.
 ret=[]
 for op in range(4):
  z=[v for v in q.values() if v[1]==op];z.sort(key=lambda v:(-frequency(v[0]),v[0]));ret+=z[:(32 if op in (1,3) else 12)]
 return tuple(ret)
def bi(a,b):return log(BI.get((a,b),0)),log(TB.get((a,b),0))
def features(x,ctx,c,title):
 y,op,i,rep,near=c;p,n=ctx
 up,ut=bi(p,x);un,unt=bi(x,n);vp,vt=bi(p,y);vn,vnt=bi(y,n)
 return [len(x),len(y),i/max(1,len(x)),int(i==0),int(i>=len(x)-1),rep,near,title,*[int(op==j) for j in range(4)],wzip(x),wzip(y),wzip(y)-wzip(x),log(UNI.get(x,0)),log(UNI.get(y,0)),log(TC.get(x,0)),log(TC.get(y,0)),vp,vn,vt,vnt,vp-up,vn-un,vt-ut,vnt-unt,frequency(y)-frequency(x),frequency(y),frequency(x)]
def events(rows):
 for row,r in enumerate(rows):
  orig=[m.group() for m in pattern.finditer(r['source'])];ss=[w.casefold() for w in orig];gg=tokens(r['correction'])
  if len(ss)!=len(gg):continue
  for op,a,b,c,d in difflib.SequenceMatcher(None,ss,gg,autojunk=False).get_opcodes():
   if b-a!=d-c or op not in ('equal','replace'):continue
   for i,j in zip(range(a,b),range(c,d)):
    x,y=ss[i],gg[j]
    if not ru.fullmatch(x) or not ru.fullmatch(y):continue
    # Do not change acronyms or titlecase tokens: names and abbreviated vocatives matter.
    if orig[i]!=orig[i].lower():continue
    ctx=(ss[i-1] if i>0 else '',ss[i+1] if i+1<len(ss) else '')
    yield row,i,x,y,ctx,0

def matrix(rows,training=False):
 F=[];Y=[];groups=[];oracle=collections.Counter();total=collections.Counter()
 for row,i,x,y,ctx,title in events(rows):
  k=kind(x,y);total[k]+=1
  # Train only on lower-case words; deterministic subsample of clean context for cost.
  if training and x==y and (row*77+i*31)%3!=0:continue
  cs=candidates(x)
  if not cs:continue
  if x!=y and any(c[0]==y for c in cs):oracle[k]+=1
  start=len(F)
  for c in cs:F.append(features(x,ctx,c,title));Y.append(int(x!=y and c[0]==y))
  groups.append((row,i,x,y,cs,start,len(F)))
 return np.asarray(F,dtype=np.float32),np.asarray(Y,dtype=np.uint8),groups,dict(total),dict(oracle)
print('generate train',flush=True);F,Y,g,tot,orc=matrix(tr,True);print(F.shape,'positive',Y.sum(),tot,orc,flush=True)
model=HistGradientBoostingClassifier(max_iter=110,max_leaf_nodes=31,learning_rate=.09,l2_regularization=2,random_state=42,early_stopping=False)
model.fit(F,Y,sample_weight=np.where(Y>0,5.,1.));print('trained',flush=True);del F,Y,g
# Evaluate only the new model's corrections; baseline separately available. Calibrate on natural dev, without examples or tests.
def prepare(rows):
 F,Y,G,tot,orc=matrix(rows);s=model.predict_proba(F)[:,1] if len(F) else []
 ranked=[]
 for row,i,x,y,cs,a,b in G:
  z=s[a:b];order=np.argsort(z);best=order[-1];second=z[order[-2]] if len(order)>1 else 0
  ranked.append((row,i,x,y,cs[best][0],float(z[best]),float(z[best]-second)))
 return ranked,tot,orc

def scores(ranked,tot,t,g):
 fixes=wrong=clean=0;cl=collections.Counter();changed=0
 for row,i,x,y,v,s,p in ranked:
  if s<t or p<g:continue
  changed+=1
  if v==y and x!=y:fixes+=1;cl[kind(x,y)]+=1
  else:wrong+=1;clean+=x==y
 return dict(threshold=t,margin=g,fixes=fixes,wrong=wrong,clean_damage=clean,clean_total=tot.get('same',0),precision=fixes/max(1,changed),classes=dict(cl),changed=changed)
ranked,tot,orc=prepare(dev);print('dev oracle',tot,orc,flush=True)
pol=[]
for t in [.5,.6,.7,.8,.85,.9,.93,.95,.97,.98,.99,.995]:
 for g in [0,.1,.25,.4,.6,.8]:
  q=scores(ranked,tot,t,g);pol.append(q)
qual=[q for q in pol if q['precision']>=.95 and q['fixes']>=10 and q['clean_damage']<=.002*q['clean_total']]
if qual:chosen=max(qual,key=lambda q:(q['fixes'],-q['wrong']))
else:chosen=max(pol,key=lambda q:(q['precision'] if q['fixes']>=10 else 0,q['fixes']))
print('selected',chosen,flush=True)
print('top dev candidates', sorted([q for q in pol if q['fixes']>5],key=lambda q:(-q['precision'],-q['fixes']))[:5],flush=True)
T,G=chosen['threshold'],chosen['margin'];result={}
for name,rows in test.items():
 ranked,tot,orc=prepare(rows);q=scores(ranked,tot,T,G);q['total']=tot;q['oracle']=orc;result[name]=q;print(name,q,flush=True)
(D/'exp_real.json').write_text(json.dumps({'dev':chosen,'test':result,'train_n':len(tr),'dev_n':len(dev)},ensure_ascii=False,indent=2))
