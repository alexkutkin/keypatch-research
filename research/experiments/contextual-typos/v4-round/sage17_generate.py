"""One-edit proposals from dedicated model; actual output never applied directly."""
import json,sys,collections,time,os,resource
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
from v2.freeze import PAT,toks,kind,TYPES
import difflib
ROOT=Path(__file__).parent;stage=sys.argv[1]
D=ROOT/('dev-full' if stage=='dev' else 'manual-v4' if stage=='manual' else 'gera-test' if stage=='gera' else 'v4')
rows={r['id']:r for r in map(json.loads,(D/'frozen_rows.jsonl').open()) if stage!='dev' or r['split']=='dev'}
required={r['id'] for r in map(json.loads,(D/'ensemble_candidates.jsonl').open()) if not r.get('done') and r['id'] in rows and not r['features'][0][10]}
out=D/('sage17-gen-'+stage+'.jsonl');done={r['id'] for r in map(json.loads,out.open())} if out.exists() else set();ids=sorted(required-done,key=lambda k:len(rows[k]['source']))
torch.set_num_threads(7);torch.set_num_interop_threads(1)
tok=AutoTokenizer.from_pretrained(ROOT/'fred17-tokenizer',local_files_only=True,trust_remote_code=False);m=AutoModelForSeq2SeqLM.from_pretrained(ROOT/'sage17',local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.bfloat16).eval()
print('model ready',len(ids),'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
def patch(a,b):
 x,y=toks(a),toks(b);out={}
 for op,i,j,k,l in difflib.SequenceMatcher(None,x,y,autojunk=False).get_opcodes():
  if op=='replace' and j-i==l-k:
   for p,q in zip(range(i,j),range(k,l)):
    if kind(x[p],y[q]) in TYPES and x[p].replace('ё','е')!=y[q].replace('ё','е'):out[p]=y[q]
 return out
st=time.monotonic()
with out.open('a') as f,torch.inference_mode():
 for i in range(0,len(ids),8):
  bid=ids[i:i+8];sources=[rows[k]['source'] for k in bid];enc=tok(['<LM>'+s for s in sources],return_tensors='pt',padding=True)
  z=m.generate(**enc,num_beams=1,max_new_tokens=min(400,int(enc['input_ids'].shape[1]*1.6)+16),use_cache=True);pp=tok.batch_decode(z,skip_special_tokens=True)
  for rid,s,p in zip(bid,sources,pp):f.write(json.dumps({'id':rid,'patch':patch(s,p)},ensure_ascii=False)+'\n')
  f.flush()
  if (i+8)%32==0 or i+8>=len(ids):print(stage,min(i+8,len(ids)),len(ids),'seconds',round(time.monotonic()-st,1),flush=True)
