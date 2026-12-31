"""Experimental, not the Windows implementation. Candidate expansion with
physical-key inverses, edge-punctuation ambiguity, one-letter words,
and per-selection layout context. Uses shipped native lexical counts only.
Train/dev inputs verified from original IDs. Calibrate on one dev half,
report the other fixed; never load the final test."""
import os, re, json, collections, math, pickle, hashlib, time
from functools import lru_cache
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from train_native import load, vectorized, Metrics, make_choices
from rank_experiment import choose_scores, metrics, feasible, objective
ROOT=Path(os.environ['KEYPATCH_EXPERIMENT_DIR']).resolve()
R=Path(os.environ['KEYPATCH_RESEARCH_DIR']).resolve()/'v4'
D=Path(os.environ['KEYPATCH_NATIVE_DIR']).resolve()/'data'
EN="\x60qwertyuiop[]asdfghjkl;'zxcvbnm,./"
RU="ёйцукенгшщзхъфывапролджэячсмитьбю."
assert len(EN)==len(RU)
E2R=dict(zip(EN,RU));R2E=dict(zip(RU,EN))
for a,b in list(E2R.items()):
 if a.isalpha():E2R[a.upper()]=b.upper();R2E[b.upper()]=a.upper()
for a,b in zip('{}:"<>~','ХЪЖЭБЮЁ'):E2R[a]=b;R2E[b]=a
PUNC=".,;:'\"\x60!?[]{}()<>«»–—"
PUNCRX=re.compile(r'[^\s]+')
PROTECT=re.compile(r"\x60[^\x60\n]+\x60|https?://[^\s]+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?:[A-Za-z]:[\\/]|/)[^\s]+|\b[\w-]+\.(?:ts|tsx|js|json|py|exe|dll|ru|com|md|txt)\b|\b(?:git|npm|pnpm|yarn|pip|uv|docker)\b[^\n;]*|--[\w-]+",re.I)
ALPHA=re.compile(r'^[A-Za-zА-Яа-яЁё]+$')
LEX={};BI={};TERMS=set()
for l in (D/'lexicon.tsv').read_text().splitlines():
 if '\t' in l:
  a,n=l.split('\t');LEX[a]=int(n)
for l in (D/'bigrams.tsv').read_text().splitlines():
 if '\t' in l:
  a,b,n=l.split('\t');BI[a,b]=int(n)
for l in (D/'terms.txt').read_text().splitlines():
 if l and not l.startswith('#'):TERMS.add(l.strip().lower())
def lang(s):
 en=any('a'<=c.lower()<='z' for c in s)
 ru=any('а'<=c.lower()<='я' or c.lower()=='ё' for c in s)
 return 0 if en==ru else 1 if en else 2
def flip(s,l):
 m=E2R if l==1 else R2E
 return ''.join(m.get(c,c) for c in s)
def base(s):return s.strip(PUNC)
def ln(w):return math.log1p(LEX.get(w.lower(),0))
def pc(a,b):return math.log1p(BI.get((a.lower(),b.lower()),0))
def swaps(s):
 for i in range(len(s)-1):
  if s[i].lower()!=s[i+1].lower():yield s[:i]+s[i+1]+s[i]+s[i+2:]
def title_or_lower(s):return len(s)>0 and s[1:]==s[1:].lower()
@lru_cache(maxsize=90000)
def options(raw):
 if not raw or len(raw)>45 or not any(c.isalpha() for c in raw):return ()
 core=base(raw)
 if raw.lower() in TERMS or core.lower() in TERMS or re.search('[0-9_/@\\\\=]',raw) or (len(core)>1 and core.isupper()) or lang(core)==0 or any(c.isupper() for c in core[2:]):return ()
 opts={}
 def emit(a,e,w,kind):
  if not ALPHA.fullmatch(w) or not lang(w) or not LEX.get(w.lower(),0) or not title_or_lower(w):return
  full=raw[:a]+w+raw[len(raw)-e:]
  if full!=raw:
   v=(full,w,kind,a,e)
   if full not in opts or kind<opts[full][2]:opts[full]=v
 for a in range(min(2,len(raw)-1)+1):
  for e in range(min(2,len(raw)-a-1)+1):
   if any(x.isalpha() for x in raw[:a]+raw[len(raw)-e:]):continue
   w=raw[a:len(raw)-e];l=lang(w)
   if not l or not any(c.isalpha() for c in w):continue
   if len(w)>=2 and ALPHA.fullmatch(w):
    for x in swaps(w):emit(a,e,x,2)
   f=flip(w,l)
   if lang(f) and lang(f)!=l and ALPHA.fullmatch(f):
    emit(a,e,f,1)
    if len(f)>=2:
     for x in swaps(f):emit(a,e,x,3)
 return tuple(opts.values())
def dataset_groups(rows,old):
 # Baseline native suggestions retained, not candidates guided by gold.
 og=collections.defaultdict(list)
 for g in old:og[g[0][0]].append(g)
 result=[]
 for i,r in enumerate(rows):
  raw=r['raw'];gold=r['gold'];ms=list(PUNCRX.finditer(raw));prots=[m.span() for m in PROTECT.finditer(raw)]
  cores=[base(m.group()) for m in ms]
  opts=[]
  for m in ms:
   s,e=m.span();v=m.group();rows0={}
   blocked=any(s<b and e>a for a,b in prots)
   if not blocked:
    for full,w,k,a,b in options(v): rows0[full]=(full,w,k,a,b)
   # preserve previously supported candidates, but do not bypass the new protection
   # (the oracle comparison separately exposes this policy difference).
   if not blocked:
    for g in og[i]:
     q0=g[0]
     if s<=q0[1] and q0[2]<=e:
      for q in g:
       w=q[5];a=q[1]-s;b=e-q[2];full=v[:a]+w+v[len(v)-b:]
       kind=1 if q[-1][6] else 2 if q[-1][7] else 3
       rows0.setdefault(full,(full,w,kind,a,b))
   opts.append(list(rows0.values()))
  anchors=[];strong=[]
  for j,cs in enumerate(opts):
   w=cores[j];best=max(cs,key=lambda q:ln(q[1])-.7*(q[2]==3),default=None)
   if best and best[2] in (1,3) and ln(best[1])-ln(w)>2 and not LEX.get(w.lower(),0):anchors.append(best[1]);strong.append((best[2],lang(best[1])))
   else:anchors.append(w);strong.append((0,lang(w)))
  for j,(m,cs) in enumerate(zip(ms,opts)):
   if not cs:continue
   s,e=m.span();w=cores[j];rf=ln(w);g=[]
   left,right=(cores[j-1] if j else '<s>',cores[j+1] if j+1<len(ms) else '</s>')
   al,ar=(anchors[j-1] if j else '<s>',anchors[j+1] if j+1<len(ms) else '</s>')
   around=[k for k in range(max(0,j-3),min(len(ms),j+4)) if k!=j]
   en=sum(lang(cores[k])==1 and LEX.get(cores[k].lower(),0)>0 for k in around)
   ru=sum(lang(cores[k])==2 and LEX.get(cores[k].lower(),0)>0 for k in around)
   sl=lang(w);rc=pc(left,w)+pc(w,right);ac=pc(al,w)+pc(w,ar)
   for full,c,k,a,b in cs:
    if len(full)!=len(m.group()):continue
    cf=ln(c);tl=lang(c);match_c=en if tl==1 else ru;match_s=en if sl==1 else ru;cr=pc(left,c)+pc(c,right);ca=pc(al,c)+pc(c,ar)
    same=sum(strong[z][0] and strong[z][1]==tl for z in around)
    fs=[rf,cf,cf-rf,int(rf>0),int(LEX.get(c.lower(),0)>=2),len(w),int(k==1),int(k==2),int(k==3),int(sl==2),int(tl==2),match_c,match_s,en+ru,int(w[:1].isupper()),int(not bool(ALPHA.fullmatch(w))),rc,cr,cr-rc,int(len(w)<=3),
       a,b,int(a==0),int(b==0),len(c),len(m.group()),len(cs),int(c.lower() in TERMS),int(w.lower() in TERMS),int(m.group()[0] in PUNC),int(m.group()[-1] in PUNC),ca,ac,ca-ac,same, int(len(c)==1),int(LEX.get(c.lower(),0)>1000),int(k in (1,3) and len(c)==1)]
    g.append((i,s,e,m.group(),gold[s:e],full,fs))
   if g:result.append(g)
 return result
def remap(choices, rows, ix):
 idx={old:i for i,old in enumerate(ix)}
 return [(idx[c[0]],*c[1:]) for c in choices if c[0] in idx],[rows[i] for i in ix]
def main():
 train=load(R,['syn_train','old_nat_train','mobile_train']);val=load(R,['syn_val','old_nat_val','mobile_val','tech_val'])
 oldtr,oldva=pickle.loads((ROOT/'rank-results.pkl').read_bytes())
 # Gold hash only decides partition, grouping the dirty/clean of a sentence.
 # Training doesn't include any portion of validation.
 cal=[i for i,r in enumerate(val) if hashlib.sha256(r['gold'].strip().casefold().encode()).digest()[0]<128];hold=sorted(set(range(len(val)))-set(cal))
 print('split',len(cal),len(hold),flush=True)
 tr=dataset_groups(train,oldtr);va=dataset_groups(val,oldva)
 X,Y,W=vectorized(tr,train);V=np.asarray([q[-1] for g in va for q in g]);print('shapes',X.shape,V.shape,flush=True)
 # Report strict exact-chunk oracle on new candidate lattice.
 def oracle(groups):
  out=[]
  for g in groups:
   for i,s,e,raw,gold,c,f in g:
    if raw!=gold and c==gold:out.append((i,s,e,sum(a!=b for a,b in zip(raw,gold)),0,1.0,1000));break
  return out
 o=oracle(va);m=Metrics(o,val);print('oracle full val',metrics(m,.5,0),flush=True)
 text=(D/'model.tsv').read_text().splitlines();th,gp,bias=map(float,text[0].split('\t'));coef=np.asarray([float(x) for x in text[1].split('\t')]);bs=make_choices(oldva,coef,bias)
 bcal,cr=remap(bs,val,cal);bh,hr=remap(bs,val,hold)
 results={'partition':{'calibration':len(cal),'dev_check':len(hold)},'baseline_calibration':metrics(Metrics(bcal,cr),th,gp),'baseline_dev_check':metrics(Metrics(bh,hr),th,gp),'oracle_full_dev':metrics(m,.5,0),'candidates':[]}
 # All run choices on calibration only. Never see holdout until final chosen.
 best=None
 for leaf,it in [(8,100),(15,160),(31,150)]:
  for weight in [1,4]:
   t0=time.monotonic();est=HistGradientBoostingClassifier(max_leaf_nodes=leaf,max_iter=it,learning_rate=.08,l2_regularization=1.,random_state=27,early_stopping=False)
   est.fit(X,Y,sample_weight=W*np.where(Y==1,weight,1));ch=choose_scores(va,est.decision_function(V));cc,rr=remap(ch,val,cal);cm=Metrics(cc,rr)
   for t in np.arange(-3,6.01,.25):
    for gap in [0,.25,.5,1.,1.5]:
     q=metrics(cm,t,gap)
     if not feasible(q):continue
     obj=objective(q)
     if best is None or obj>best[0]:best=(obj,float(t),float(gap),leaf,it,weight,q,ch,est)
   print('candidate trained',leaf,weight,'elapsed',round(time.monotonic()-t0,2),'best',round(best[0],4) if best else None,flush=True)
 if best:
  obj,t,gap,leaf,it,weight,q,ch,est=best
  hc,hr=remap(ch,val,hold)
  results['selected']={'objective':obj,'threshold':t,'gap':gap,'leaves':leaf,'iters':it,'weight':weight,'calibration':q,'dev_check':metrics(Metrics(hc,hr),t,gap)}
  print('selected',json.dumps(results['selected']),flush=True)
  (ROOT/'experimental_model.pkl').write_bytes(pickle.dumps(est))
 else: print('no feasible policy')
 (ROOT/'chunk-results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False))
 # Exact corpus RU breakdown, separate from selection; do not use for tuning.
 import bz2
 ids={r['id'].removesuffix('-clean') for r in val if r['dataset']=='syn_val'};langs={}
 for lang in ['rus','eng']:
  for l in bz2.open(str(R.parent/'v2'/f'{lang}.tsv.bz2'),'rt',encoding='utf-8'):
   id=l.split('\t',1)[0]
   if id in ids:langs[id]=lang[:2]
 assert set(langs)==ids
 holdrows=[dict(r) for r in hr]
 for r in holdrows:
  if r['dataset']=='syn_val':r['dataset']='syn_val_'+langs[r['id'].removesuffix('-clean')]
 oracleh,_=remap(o,val,hold); baseh,_=remap(bs,val,hold)
 rd={'baseline':Metrics(baseh,holdrows).eval(th,gp,['syn_val_ru']),'oracle':Metrics(oracleh,holdrows).eval(.5,0,['syn_val_ru'])}
 if best:rd['new']=Metrics(hc,holdrows).eval(t,gap,['syn_val_ru'])
 results['ru_dev_check']=rd;print('Russian check',rd,flush=True)
 (ROOT/'chunk-results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
