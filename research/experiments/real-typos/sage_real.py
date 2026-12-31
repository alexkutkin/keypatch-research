import json,hashlib,time,resource,difflib,re,collections,sys
from pathlib import Path
from eval_real import D,pattern,kind,tokens,run,assess
import torch
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
from ruspell import RuSpell
# Freeze sample: 80 rows per public test, <=400 source chars, choose SHA of dataset ID/index.
def samples():
 for f in sorted((D/'corpora').glob('*_test.json')):
  rows=[json.loads(l) for l in f.open()]
  elig=[(i,r) for i,r in enumerate(rows) if 0<len(r['source'])<=400 and '\x1e' not in r['source']]
  elig.sort(key=lambda t:hashlib.sha256(f'{f.stem}:{t[0]}'.encode()).digest())
  sel=elig[:80];yield f.stem,[r for i,r in sel],[i for i,r in sel]
def guarded(raw,pred):
 orig=list(pattern.finditer(raw));g=list(pattern.finditer(pred));a=[m.group().casefold() for m in orig];b=[m.group().casefold() for m in g];patch=[]
 for op,i,j,k,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
  if op!='replace' or j-i!=l-k:continue
  for x,y in zip(range(i,j),range(k,l)):
   rm=orig[x];r=rm.group();z=b[y]
   if r!=r.lower() or kind(a[x],z) not in ('missing','extra','swap','substitution') or a[x].replace('ё','е')==z.replace('ё','е'):continue
   # skip words immediately adjacent to code-like punctuation; all other source characters unchanged
   p=rm.start();q=rm.end()
   if (p>0 and raw[p-1] in '._/\\@`') or (q<len(raw) and raw[q] in '_/\\@`'):continue
   patch.append((p,q,z))
 out=raw
 for p,q,z in reversed(patch):out=out[:p]+z+out[q:]
 return out

def main():
 torch.set_num_threads(4)
 p=D/'sage';tok=AutoTokenizer.from_pretrained(p,local_files_only=True,trust_remote_code=False);m=AutoModelForSeq2SeqLM.from_pretrained(p,local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
 result={}
 with RuSpell(min_version='0.5.7',strict_version=True) as sp:
  for name,rows,ids in samples():
   raws=[r['source'] for r in rows];t=time.monotonic();native=run(rows,str(D/'keypatch-cli'));rspell=sp.fix_batch(raws,workers=4,disable_segmentation=True,disable_real_word_context=True)
   output=[];st=time.monotonic()
   for i in range(0,len(raws),8):
    batch=raws[i:i+8];x=tok(batch,return_tensors='pt',padding=True)
    with torch.inference_mode(): out=m.generate(**x,max_new_tokens=min(400,int(x.input_ids.shape[1]*1.6)+12),num_beams=1)
    output.extend(tok.batch_decode(out,skip_special_tokens=True))
   secs=time.monotonic()-st;filtered=[guarded(x,y) for x,y in zip(raws,output)]
   result[name]={'ids':ids,'native':assess(rows,native),'ruspell':assess(rows,rspell),'sage_raw':assess(rows,output),'sage_guarded':assess(rows,filtered),'sage_s':secs}
   print(name,'sage_s',round(secs,2),json.dumps({k:v for k,v in result[name].items() if k!='ids'},ensure_ascii=False),flush=True)
 (D/'sage_real.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print('peak process RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
if __name__=='__main__':main()
