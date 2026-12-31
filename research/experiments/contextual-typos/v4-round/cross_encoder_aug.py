"""Small discriminative edit scorer inspired by Sorokin EMNLP 2022.
Train an encoder on (source, source with exactly one replacement), read out
first target subtoken and original subtoken. No arbitrary generation.
Train only on development corpus train partition, validate on clean-inclusive
dev, reference never enters model features at inference.
"""
import json,sys,collections,random,pickle,time,os
from pathlib import Path
import numpy as np,torch
from torch import nn
from transformers import AutoTokenizer,AutoModel
from v2.freeze import PAT,kind,toks,TYPES,hashkey,norm
ROOT=Path(__file__).parent
torch.set_num_threads(6);torch.set_num_interop_threads(1)
torch.manual_seed(2026);np.random.seed(2026);random.seed(2026)
tok=AutoTokenizer.from_pretrained(ROOT/'rubert',local_files_only=True,trust_remote_code=False)
def read(stage):
 d=ROOT/('dev-full' if stage=='dev' else 'train-full' if stage=='train' else 'aug-train' if stage=='aug' else 'gera-train' if stage=='gera_train' else 'gera-test' if stage=='gera' else 'manual-v4' if stage=='manual' else 'v4')
 rows={r['id']:r for r in map(json.loads,(d/'frozen_rows.jsonl').open()) if stage!='train' or r['split']=='train'}
 records=[r for r in map(json.loads,(d/'ensemble_candidates.jsonl').open()) if not r.get('done') and r['id'] in rows]
 # Use independent candidate shortlist from existing train-external v1 ranker,
 # never select with gold at inference. Keep every plausible candidate for
 # training; limit to 12 highest priors plus every proposal for compute.
 rank=pickle.loads((ROOT/'oov_ranker.pkl').read_bytes())[0]
 out=[]
 for r in records:
  if r['features'][0][10]:continue
  p=rank.predict_proba(np.asarray(r['features'],dtype=np.float32))[:,1]
  ix=set(np.argsort(p)[-12:].tolist())|{i for i,y in enumerate(r['c']) if y in (r['s'],r['r']) or r['features'][i][3]}
  s=rows[r['id']]['source'];a,b=list(PAT.finditer(s))[r['i']].span()
  for i in sorted(ix):
   y=r['c'][i]
   if kind(r['x'],y) not in TYPES:continue
   case=y.capitalize() if r['raw'].istitle() else y
   out.append((r['id'],r['i'],r['x'],y,r['gold'],s,a,b,case,float(p[i])))
 return rows,out
def encode(rec):
 _,_,_,_,_,s,a,b,y,_=rec
 # Word-centered context: 30 subtokens per side, exact source vs edit.
 left=tok.encode(s[max(0,a-160):a],add_special_tokens=False)[-28:]
 right=tok.encode(s[b:b+160],add_special_tokens=False)[:28]
 raw=tok.encode(s[a:b],add_special_tokens=False)[:12]
 cand=tok.encode(y,add_special_tokens=False)[:12]
 c=tok.cls_token_id;sep=tok.sep_token_id
 seq=[c]+left+raw+right+[sep]+left+cand+right+[sep]
 rawpos=1+len(left);tarpos=1+len(left)+len(raw)+len(right)+1+len(left)
 return seq,[0]*(1+len(left)+len(raw)+len(right)+1)+[1]*(len(left)+len(cand)+len(right)+1),rawpos,tarpos
def batch(rr):
 enc=[encode(r) for r in rr];n=max(len(z[0]) for z in enc);ids=torch.full((len(rr),n),tok.pad_token_id,dtype=torch.long);att=torch.zeros_like(ids);types=torch.zeros_like(ids);raw=[];tar=[]
 for i,(seq,ty,a,b) in enumerate(enc):
  ids[i,:len(seq)]=torch.tensor(seq);att[i,:len(seq)]=1;types[i,:len(seq)]=torch.tensor(ty);raw.append(a);tar.append(b)
 lab=torch.tensor([float(r[3]==r[4] and r[2]!=r[4]) for r in rr])
 return ids,att,types,torch.tensor(raw),torch.tensor(tar),lab
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.bert=AutoModel.from_pretrained(ROOT/'rubert',local_files_only=True,trust_remote_code=False,use_safetensors=True);d=self.bert.config.hidden_size
  self.head=nn.Sequential(nn.Linear(d*3,128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,1))
 def forward(self,ids,att,typ,a,b):
  h=self.bert(input_ids=ids,attention_mask=att,token_type_ids=typ).last_hidden_state;idx=torch.arange(len(ids));return self.head(torch.cat((h[:,0],h[idx,a],h[idx,b]),dim=-1)).squeeze(-1)
def train():
 # Real examples retained; synthetic typo pairs are generated exclusively from v2 train references.
 # GERA native explicit typo-only training includes difficult "KEEP" negatives.
 model_epoch=int(sys.argv[2])
 _,real=read('train');_,aug=read('aug');_,gera=read('gera_train')
 # Select full groups, not individual examples. Deterministic cap synthetic and GERA.
 def limit(rr,n):
  by=collections.defaultdict(list)
  for r in rr:by[r[0],r[1]].append(r)
  keys=sorted(by,key=lambda k:hashkey('mix:'+repr(k)))[:n]
  return [r for k in keys for r in by[k]]
 rr=real+limit(aug,900)+limit(gera,500)
 print('mixed train',len(rr),'positives',sum(r[3]==r[4] and r[2]!=r[4] for r in rr),flush=True)
 m=Model();m.load_state_dict(torch.load(ROOT/('cross_encoder_epoch'+str(model_epoch)+'.pt'),weights_only=True))
 opt=torch.optim.AdamW([{'params':m.bert.parameters(),'lr':7e-6},{'params':m.head.parameters(),'lr':3e-4}],weight_decay=.01)
 # Length buckets reduce padding; seed and shuffle buckets deterministically.
 rng=random.Random(632);rng.shuffle(rr)
 groups=[rr[i:i+256] for i in range(0,len(rr),256)]
 for g in groups:g.sort(key=lambda r:len(r[5]))
 batches=[g[i:i+32] for g in groups for i in range(0,len(g),32)]
 rng.shuffle(batches);m.train();st=time.monotonic();sumloss=0.;n=0
 for i,r in enumerate(batches):
  *a,y=batch(r);opt.zero_grad(set_to_none=True);pred=m(*a);loss=nn.functional.binary_cross_entropy_with_logits(pred,y,pos_weight=torch.tensor(1.7));loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();sumloss+=loss.item()*len(r);n+=len(r)
  if i%32==0:print('mix rows',n,'loss',round(sumloss/n,4),'sec',round(time.monotonic()-st,1),flush=True)
 temp=ROOT/'cross_encoder_epoch3.tmp';torch.save(m.state_dict(),temp);temp.replace(ROOT/'cross_encoder_epoch3.pt')
 print('mix loss',sumloss/n,'seconds',round(time.monotonic()-st,1),flush=True)
def score(stage,epoch):
 rows,rr=read(stage);m=Model();m.load_state_dict(torch.load(ROOT/('cross_encoder_epoch'+str(epoch)+'.pt'),weights_only=True));m.eval();out=ROOT/('cross_encoder_'+stage+'_epoch'+str(epoch)+'.jsonl');st=time.monotonic()
 with torch.inference_mode(),out.open('w') as f:
  for i in range(0,len(rr),64):
   r=rr[i:i+64];*a,y=batch(r);p=torch.sigmoid(m(*a)).numpy()
   for z,v in zip(r,p):f.write(json.dumps({'id':z[0],'i':z[1],'candidate':z[3],'p':float(v)},ensure_ascii=False)+'\n')
   if i%1024==0:print(stage,i,len(rr),'seconds',round(time.monotonic()-st,1),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='train':train()
 else:score(sys.argv[1],int(sys.argv[2]))
