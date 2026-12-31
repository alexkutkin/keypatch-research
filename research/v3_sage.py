import os,json,time,re,difflib
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
from rapidfuzz.distance import OSA
import bench as b
P=Path('v3')
torch.set_num_threads(3)
n='ai-forever/sage-fredt5-distilled-95m'; rev='ed51b4a46603931380951a3d8456685c9215864f'
t=AutoTokenizer.from_pretrained(n,revision=rev,local_files_only=True,trust_remote_code=False)
m=AutoModelForSeq2SeqLM.from_pretrained(n,revision=rev,local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
print('loaded',sum(p.numel() for p in m.parameters()),flush=True)
rows=[json.loads(l) for l in (P/'ru_test.jsonl').open()]; rows=rows[:240]
out=[];times=[]
for i in range(0,len(rows),8):
    ds=rows[i:i+8];x=t([d['input'] for d in ds],return_tensors='pt',padding=True)
    st=time.perf_counter()
    with torch.inference_mode(): ids=m.generate(**x,max_new_tokens=min(180,int(x.input_ids.shape[1]*1.6)+8),num_beams=1)
    times.append((time.perf_counter()-st)/len(ds))
    for d,p in zip(ds,t.batch_decode(ids,skip_special_tokens=True)):
        rw=b.words(d['input']); g=d['gold']; pw=b.words(p);final=rw.copy()
        # Align generated words, accept eligible one-edit replacements only; no rewriting.
        for op,a,z,c,e in difflib.SequenceMatcher(None,rw,pw,autojunk=False).get_opcodes():
            if op=='replace' and z-a==e-c:
                for j,k in zip(range(a,z),range(c,e)):
                    x,y=rw[j],pw[k]
                    if x.isalpha() and y.isalpha() and len(x)>=3 and not b.protected(x) and b.lang(x)==b.lang(y) and OSA.distance(x.lower(),y.lower())==1 and x.lower().replace('ё','е')!=y.lower().replace('ё','е'):
                        final[j]=y
        out.append(dict(id=d['id'],raw_exact=p==d['clean'],raw_changed=p!=d['input'],fixed=sum(x!=g0 and y==g0 for x,y,g0 in zip(rw,final,g)),changes=sum(x!=y for x,y in zip(rw,final)),dirty=sum(x!=g0 for x,g0 in zip(rw,g)),clean_damaged=sum(x==g0 and y!=g0 for x,y,g0 in zip(rw,final,g)),exact=final==g,control=d['error'] is None))
    if i%40==0:print(i,len(rows),flush=True)
r={k:sum(z[k] for z in out) for k in ['fixed','changes','dirty','clean_damaged','exact','raw_exact','raw_changed']};r.update(n=len(out),controls=sum(z['control'] for z in out),control_damage=sum(z['control'] and z['changes']>0 for z in out),batch_mean_ms=float(np.mean(times)*1000),revision=rev,ids=[z['id'] for z in out])
(P/'sage_metrics.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
