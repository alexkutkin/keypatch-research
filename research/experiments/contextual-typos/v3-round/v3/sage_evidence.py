"""Teacher-forced score of exact source edit candidates; not free rewriting."""
import json,time,os,sys,resource,collections
from pathlib import Path
D=Path(__file__).parent
from freeze import PAT
import torch,numpy as np
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM

def main():
 torch.set_num_threads(int(os.environ.get('KP_SCORE_THREADS','4')));torch.set_num_interop_threads(1)
 rows={r['id']:r for r in map(json.loads,(D/'frozen_rows.jsonl').open())}
 raw=[json.loads(l) for l in (D/'ensemble_candidates.jsonl').open()];records=[r for r in raw if not r.get('done')];assert len({r['id'] for r in raw if r.get('done')})==len(rows)
 # Prior BERT ranker from v1 is used only to order non-neural alternatives;
 # keep all SAGE/ruspell, duplicate-letter deletions and the first six remaining scores.
 # No test labels used to choose candidates. Fit v2 from scratch on new disjoint data.
 import pickle
 prior=pickle.loads((D.parent/'oov_ranker.pkl').read_bytes())[0]
 F=np.asarray([f for r in records for f in r['features']],dtype=np.float32);p=prior.predict_proba(F)[:,1];off=0
 by=collections.defaultdict(list)
 for r in records:
  n=len(r['c']);pr=p[off:off+n];off+=n
  keep=set(np.argsort(pr)[-6:].tolist())|{i for i,y in enumerate(r['c']) if y in (r['r'],r['s']) or (r['features'][i][3] and len(y)==len(r['x'])-1)}
  ix=sorted(keep);r['c']=[r['c'][i] for i in ix];r['features']=[r['features'][i] for i in ix];by[r['id']].append(r)
 tok=AutoTokenizer.from_pretrained(D/'sage95',local_files_only=True,trust_remote_code=False);m=AutoModelForSeq2SeqLM.from_pretrained(D/'sage95',local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
 ids=sorted(by,key=lambda id:len(rows[id]['source']));outpath=D/'evidence_candidates.jsonl';done=set()
 if outpath.exists():done={q['id'] for q in map(json.loads,outpath.open()) if q.get('done')}
 ids=[i for i in ids if i not in done];st=time.monotonic();n=0;queries=0
 def target(s,a,b,new):
  v=s[:a]+new+s[b:];end=a+len(new);z=tok(v,add_special_tokens=False,return_offsets_mapping=True);ts=z['input_ids'];offs=z['offset_mapping'];loc=[i for i,(l,r) in enumerate(offs) if r>a and l<end];
  if not loc:return None
  last=loc[-1];more=last+1<len(ts);upto=last+2 if more else last+1;return ts[:upto],loc,(last+1 if more else None)
 with outpath.open('a') as f:
  for start in range(0,len(ids),32):
   bid=ids[start:start+32];sources=[rows[i]['source'] for i in bid];enc=tok(sources,return_tensors='pt',padding=True);groups=[];q=[];sco={}
   for si,rid in enumerate(bid):
    s=sources[si];ms=list(PAT.finditer(s));
    for r in by[rid]:
     gi=len(groups);groups.append(r);raw=r['raw'];a,b=ms[r['i']].span();forms=[raw]+[y.capitalize() if raw.istitle() else y for y in r['c']]
     for ci,w in enumerate(forms):
      z=target(s,a,b,w)
      if z is not None:q.append((si,gi,ci,*z))
   q.sort(key=lambda z:len(z[3]));queries+=len(q)
   with torch.inference_mode():
    h=m.encoder(input_ids=enc['input_ids'],attention_mask=enc['attention_mask']).last_hidden_state
    for startq in range(0,len(q),48):
     batch=q[startq:startq+48];L=max(len(z[3]) for z in batch);B=len(batch);dec=torch.full((B,L),m.config.pad_token_id,dtype=torch.long);att=torch.zeros_like(dec);coords=[];targets=[];lengths=[]
     for bi,z in enumerate(batch):
      si,gi,ci,ts,loc,bound=z;dec[bi,:len(ts)]=torch.tensor([m.config.decoder_start_token_id]+ts[:-1]);att[bi,:len(ts)]=1
      places=loc+([bound] if bound is not None else []);lengths.append((len(loc),bound is not None));coords.extend((bi,j) for j in places);targets.extend(ts[j] for j in places)
     idx=[z[0] for z in batch];hh=m.decoder(input_ids=dec,attention_mask=att,encoder_hidden_states=h[idx],encoder_attention_mask=enc['attention_mask'][idx],use_cache=False).last_hidden_state
     sub=hh[[a for a,b in coords],[b for a,b in coords]]
     if m.config.tie_word_embeddings:sub=sub*(m.model_dim**-.5)
     logits=m.lm_head(sub);lp=torch.log_softmax(logits,dim=-1)[torch.arange(len(targets)),torch.tensor(targets)].cpu().numpy();off=0
     for z,(ln,hasb) in zip(batch,lengths):
      _,gi,ci,*_=z;v=lp[off:off+ln];boundary=float(lp[off+ln]) if hasb else 0.;off+=ln+int(hasb);sco[gi,ci]=[float(v.sum()),float(v.mean()),int(ln),boundary]
   for gi,g in enumerate(groups):
    raw=sco.get((gi,0),[-30.,-30.,1,0.])
    for ci,fs in enumerate(g['features']):
     v=sco.get((gi,ci+1),[-30.,-30.,1,0.]);fs.extend(raw+v+[v[0]-raw[0],v[1]-raw[1],v[3]-raw[3],v[0]+v[3]-raw[0]-raw[3]])
    f.write(json.dumps(g,ensure_ascii=False)+'\n')
   for rid in bid:f.write(json.dumps({'id':rid,'done':True})+'\n')
   f.flush();n+=len(bid)
   if n%128==0 or n==len(ids):print('evidence',n,'/',len(ids),'queries',queries,'seconds',round(time.monotonic()-st,1),flush=True)
  for rid in rows.keys()-by.keys():f.write(json.dumps({'id':rid,'done':True})+'\n')
 print('RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':main()
