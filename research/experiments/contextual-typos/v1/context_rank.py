import json,sys,os,re,math,time,collections,functools,difflib,hashlib,resource
from pathlib import Path
D=Path(__file__).parent
from freeze import PAT,RU,kind,toks,alignment,TYPES
import numpy as np
import torch,wordfreq,pymorphy3
from transformers import AutoTokenizer,AutoModelForMaskedLM
from ruspell import RuSpell
ALPH='абвгдеёжзийклмнопрстуфхцчшщъыьэюя'
WF=wordfreq.get_frequency_dict('ru','large')
UNI={a:int(b) for a,b in (x.rstrip('\n').split('\t') for x in (D/'data/lexicon.tsv').open())}
BI={(a,b):int(c) for a,b,c in (x.rstrip('\n').split('\t') for x in (D/'data/bigrams.tsv').open())}
TERMS={x.strip().casefold() for x in (D/'data/terms.txt').open() if x.strip() and not x.startswith('#')}
MORPH=pymorphy3.MorphAnalyzer()
@functools.lru_cache(maxsize=400000)
def known(x):return MORPH.word_is_known(x)
def log(x):return math.log1p(x)
def zipf(w):return math.log10(WF[w])+9 if w in WF and WF[w]>0 else 0.
def prior(w):return max(zipf(w),1.25*math.log10(1+UNI.get(w,0)))+0.4*known(w)
KEY={c:(r,j+(.25 if r==1 else .5 if r==2 else 0)) for r,row in enumerate(['йцукенгшщзхъ','фывапролджэ','ячсмитьбю']) for j,c in enumerate(row)}
def describe_edit(x,y):
 k=kind(x,y);i=0
 while i<min(len(x),len(y)) and x[i]==y[i]:i+=1
 if k=='extra':ch=x[min(i,len(x)-1)];rep=int((i>0 and x[i-1]==ch) or (i+1<len(x) and x[i+1]==ch))
 elif k=='missing':ch=y[min(i,len(y)-1)];rep=int((i>0 and y[i-1]==ch) or (i+1<len(y) and y[i+1]==ch))
 else:rep=0
 near=0
 if k=='substitution' and i<len(x) and i<len(y):
  p,q=KEY.get(x[i]),KEY.get(y[i]);near=int(p is not None and q is not None and abs(p[0]-q[0])<=1 and abs(p[1]-q[1])<=1.2)
 return k,i,rep,near
@functools.lru_cache(maxsize=50000)
def candidates(x):
 if len(x)<3 or len(x)>32 or x in TERMS or not RU.fullmatch(x) or known(x):return ()
 c={}
 def add(w):
  if w==x or len(w)<2 or w.replace('ё','е')==x.replace('ё','е'):return
  if w in WF or w in UNI or known(w):c[w]=kind(x,w)
 for i,ch in enumerate(x):
  add(x[:i]+x[i+1:])
  if i+1<len(x):add(x[:i]+x[i+1]+ch+x[i+2:])
  for z in ALPH:
   if z!=ch:add(x[:i]+z+x[i+1:])
 for i in range(len(x)+1):
  for z in ALPH:add(x[:i]+z+x[i:])
 out=[]
 for q in TYPES:
  a=sorted([w for w,k in c.items() if k==q],key=lambda w:(-prior(w),w))
  out.extend(a[:(32 if q in ('extra','swap') else 12)])
 return tuple(out)

def map_pred(src,pred):
 a=toks(src);b=toks(pred);p={}
 for op,i,j,k,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
  if op=='replace' and j-i==l-k:
   for x,y in zip(range(i,j),range(k,l)):
    if kind(a[x],b[y]) in TYPES and a[x].replace('ё','е')!=b[y].replace('ё','е'):p[x]=b[y]
 return p

def props(rows,preds,stage):
 with RuSpell(min_version='0.5.7',strict_version=True) as sp:
  rr=sp.fix_batch([r['source'] for r in rows],workers=4,disable_segmentation=True,disable_real_word_context=True)
 for r,rsp in zip(rows,rr):
  s=r['source'];ms=list(PAT.finditer(s));a=[m.group().casefold() for m in ms];gold=alignment(s,r['correction']);rmap=map_pred(s,rsp);smap=map_pred(s,preds.get(r['id'],{}).get('sage','')) if stage=='ensemble' else {}
  for i,m in enumerate(ms):
   x=a[i];raw=m.group();y=gold.get(i)
   if not RU.fullmatch(x) or len(x)<2 or len(x)>40 or x in TERMS:continue
   if raw.isupper() or not (raw.islower() or raw.istitle()):continue
   # Avoid tokens inside identifiers, addresses, explicit backticks, etc.
   j,k=m.span();left=s[j-1:j] if j else '';right=s[k:k+1]
   if left in ('_','/','\\','@','`') or right in ('_','/','\\','@','`'):continue
   if y is None:continue
   c=list(candidates(x))
   for z in (rmap.get(i),smap.get(i)):
    if z and z not in c:c.append(z)
   if not c:continue
   yield {'id':r['id'],'split':r['split'],'i':i,'raw':raw,'x':x,'gold':y,'prev':a[i-1] if i>0 else '', 'next':a[i+1] if i+1<len(a) else '', 'left':s[max(0,j-160):j], 'right':s[k:k+160], 'c':c,'r':rmap.get(i,''),'s':smap.get(i,'')}

class Scorer:
 def __init__(self):
  torch.set_num_threads(int(os.environ.get('KP_BERT_THREADS','4')));torch.set_num_interop_threads(1)
  self.t=AutoTokenizer.from_pretrained(D/'rubert',local_files_only=True,trust_remote_code=False)
  self.m=AutoModelForMaskedLM.from_pretrained(D/'rubert',local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
  self.mask=self.t.mask_token_id;self.cls=self.t.cls_token_id;self.sep=self.t.sep_token_id;self.pad=self.t.pad_token_id
  assert self.mask is not None
 @functools.lru_cache(maxsize=200000)
 def word(self,w):return tuple(self.t.encode(w,add_special_tokens=False))
 def run(self,groups):
  queries=[];contexts=[]
  for gi,g in enumerate(groups):
   raw=g['raw'];case=lambda w: w.capitalize() if raw.istitle() else w
   allwords=[g['x']]+g['c'];ids=[self.word(case(w)) for w in allwords];left=self.t.encode(g['left'],add_special_tokens=False)[-28:];right=self.t.encode(g['right'],add_special_tokens=False)[:28]
   forms=collections.defaultdict(list)
   for wi,z in enumerate(ids):
    if 0<len(z)<=8 and self.t.unk_token_id not in z:forms[len(z)].append((wi,z))
   features=[(-30.,-30.,max(1,len(z))) for z in ids];contexts.append(features)
   for n,form in forms.items():queries.append((gi,[self.cls]+left+[self.mask]*n+right+[self.sep],len(left)+1,n,form))
  # Group lengths for padding efficiency; no token scores for context tokens.
  queries.sort(key=lambda q:len(q[1]))
  for i in range(0,len(queries),48):
   batch=queries[i:i+48];n=max(len(q[1]) for q in batch)
   inp=torch.full((len(batch),n),self.pad,dtype=torch.long);att=torch.zeros_like(inp);coords=[];index=[]
   for bi,q in enumerate(batch):
    _,seq,start,nm,_=q;inp[bi,:len(seq)]=torch.tensor(seq);att[bi,:len(seq)]=1
    index.append(len(coords));coords.extend((bi,z) for z in range(start,start+nm))
   with torch.inference_mode():
    h=self.m.bert(input_ids=inp,attention_mask=att).last_hidden_state
    logits=self.m.cls(h[[a for a,b in coords],[b for a,b in coords]])
    l=torch.log_softmax(logits,dim=-1).cpu().numpy()
   for bi,q in enumerate(batch):
    gi,seq,st,nm,form=q;off=index[bi]
    for wi,z in form:
     v=[float(l[off+j,t]) for j,t in enumerate(z)];contexts[gi][wi]=(sum(v),sum(v)/len(v),len(v))
  return contexts

def features(g,y,rawscore,yscore):
 x=g['x'];k,i,rep,near=describe_edit(x,y);p,n=g['prev'],g['next']
 rsum,rmean,rlen=rawscore;ysum,ymean,ylen=yscore
 xp,xn=log(BI.get((p,x),0)),log(BI.get((x,n),0));yp,yn=log(BI.get((p,y),0)),log(BI.get((y,n),0))
 return [len(x),len(y),i/max(1,len(x)),rep,near,int(g['raw'].istitle()),*[int(k==j) for j in TYPES],int(known(x)),int(known(y)),zipf(x),zipf(y),zipf(y)-zipf(x),log(UNI.get(x,0)),log(UNI.get(y,0)),yp,yn,yp-xp,yn-xn,rsum,rmean,rlen,ysum,ymean,ylen,ysum-rsum,ymean-rmean,int(g['r']==y),int(g['s']==y),int(bool(g['r'])),int(bool(g['s']))]

def main():
 stage=sys.argv[1] if len(sys.argv)>1 else 'oov';rows=[json.loads(l) for l in (D/'frozen_rows.jsonl').open()]
 preds={}
 if stage=='ensemble':preds={r['id']:r for r in map(json.loads,(D/'sage95_predictions.jsonl').open())};assert len(preds)>=len(rows)
 output=D/(stage+'_candidates.jsonl');done=set()
 if output.exists():done={json.loads(l)['id'] for l in output.open() if l.strip() and json.loads(l).get('done')}
 rows=[r for r in rows if r['id'] not in done];sc=Scorer();st=time.monotonic();n=0;ng=0
 with output.open('a') as f:
  for i in range(0,len(rows),80):
   batch=rows[i:i+80];groups=list(props(batch,preds,stage));scores=sc.run(groups);n+=len(batch);ng+=len(groups)
   for g,z in zip(groups,scores):
    fs=[features(g,y,z[0],z[j+1]) for j,y in enumerate(g['c'])]
    q={k:g[k] for k in ('id','split','i','raw','x','gold','c','r','s')};q['features']=fs;f.write(json.dumps(q,ensure_ascii=False)+'\n')
   for r in batch:f.write(json.dumps({'id':r['id'],'done':True})+'\n')
   f.flush()
   if n%320==0 or n==len(rows):print(stage,n,'/',len(rows),'groups',ng,'seconds',round(time.monotonic()-st,1),flush=True)
 print('RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':main()
