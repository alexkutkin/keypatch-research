import json,time,os,sys,resource
from pathlib import Path
D=Path(__file__).parent
import torch
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
from ruspell import RuSpell

def main():
 torch.set_num_threads(int(os.environ.get('KP_TORCH_THREADS','4')));torch.set_num_interop_threads(1)
 rows=[json.loads(l) for l in (D/'frozen_rows.jsonl').open()];outpath=D/'sage95_predictions.jsonl';done=set()
 if outpath.exists():done={json.loads(l)['id'] for l in outpath.open()}
 rows=[r for r in rows if r['id'] not in done];rows.sort(key=lambda r:(len(r['source']),r['id']))
 p=D/'sage95';tok=AutoTokenizer.from_pretrained(p,local_files_only=True,trust_remote_code=False);m=AutoModelForSeq2SeqLM.from_pretrained(p,local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
 st=time.monotonic();n=0;bs=16
 with RuSpell(min_version='0.5.7',strict_version=True) as sp,outpath.open('a') as f:
  for start in range(0,len(rows),bs):
   batch=rows[start:start+bs];raw=[r['source'] for r in batch];x=tok(raw,return_tensors='pt',padding=True)
   with torch.inference_mode(): z=m.generate(**x,max_new_tokens=min(400,int(x.input_ids.shape[1]*1.6)+16),num_beams=1,return_dict_in_generate=False)
   pred=tok.batch_decode(z,skip_special_tokens=True);rsp=sp.fix_batch(raw,workers=2,disable_segmentation=True,disable_real_word_context=True)
   for r,a,b in zip(batch,pred,rsp):f.write(json.dumps({'id':r['id'],'sage':a,'ruspell':b},ensure_ascii=False)+'\n')
   f.flush();n+=len(batch)
   if n%128==0 or n==len(rows):print('sage95',n,'/',len(rows),'seconds',round(time.monotonic()-st,1),flush=True)
 print('RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':main()
