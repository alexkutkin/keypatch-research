"""Measure exact alternative scores with the official 1.7B SAGE model, locally.
Use BF16 for memory; compare intended word likelihood and following boundary,
not unconstrained rewritten text. Candidate sets are fixed by prior rankers.
"""
import json,sys,collections,pickle,time,os,resource
from pathlib import Path
import numpy as np,torch
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
from v2.freeze import PAT
ROOT=Path(__file__).parent
stage=sys.argv[1]
D=ROOT/('v2' if stage=='dev' else 'manual-v3' if stage=='manual' else 'gera-test' if stage=='gera' else 'v3')
rows={r['id']:r for r in map(json.loads,(D/'frozen_rows.jsonl').open()) if stage!='dev' or r['split']=='dev'}
def load(name):return {(r['id'],r['i']):r for r in map(json.loads,(D/name).open()) if not r.get('done') and r['id'] in rows}
base=load('ensemble_candidates.jsonl');e=load('evidence_candidates.jsonl');r1=pickle.loads((ROOT/'v2/ensemble_ranker.pkl').read_bytes())[0];r2=pickle.loads((ROOT/'v2/evidence_ranker.pkl').read_bytes())[0]
def probs(r,m):return dict(zip(r['c'],map(float,m.predict_proba(np.asarray(r['features'],dtype=np.float32))[:,1])))
by=collections.defaultdict(list)
for k,r in base.items():
 if k not in e:continue
 if r['features'][0][10]:continue # known raw
 p,q=probs(r,r1),probs(e[k],r2)
 cs=[]
 for z in [r['r'],r['s']]+sorted(q,key=q.get,reverse=True)[:3]+sorted(p,key=p.get,reverse=True)[:3]:
  if z and z not in cs and len(cs)<6:cs.append(z)
 by[k[0]].append((r,cs))
out=D/('sage17-'+stage+'.jsonl')
done={r['id'] for r in map(json.loads,out.open()) if r.get('done')} if out.exists() else set()
ids=sorted(set(by)-done,key=lambda x:len(rows[x]['source']))
torch.set_num_threads(int(os.environ.get('KP_SCORE_THREADS','6')));torch.set_num_interop_threads(1)
tok=AutoTokenizer.from_pretrained(ROOT/'fred17-tokenizer',local_files_only=True,trust_remote_code=False)
m=AutoModelForSeq2SeqLM.from_pretrained(ROOT/'sage17',local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.bfloat16).eval()
print('model ready',len(ids),'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
def target(s,a,b,new):
 v=s[:a]+new+s[b:];end=a+len(new);z=tok(v,add_special_tokens=False,return_offsets_mapping=True);ts=z['input_ids'];offs=z['offset_mapping'];loc=[i for i,(l,r) in enumerate(offs) if r>a and l<end]
 if not loc:return None
 last=loc[-1];more=last+1<len(ts);upto=last+2 if more else last+1
 return ts[:upto],loc,(last+1 if more else None)
st=time.monotonic();nq=0
with out.open('a') as f,torch.inference_mode():
 for i in range(0,len(ids),8):
  bid=ids[i:i+8];sources=[rows[rid]['source'] for rid in bid];enc=tok(['<LM>'+s for s in sources],return_tensors='pt',padding=True)
  h=m.encoder(input_ids=enc['input_ids'],attention_mask=enc['attention_mask']).last_hidden_state;queries=[];scores={};grps=[]
  for j,rid in enumerate(bid):
   s=sources[j];spans=list(PAT.finditer(s))
   for r,cs in by[rid]:
    gi=len(grps);grps.append((r,cs));a,b=spans[r['i']].span()
    for ci,w in enumerate([r['x']]+cs):
     z=target(s,a,b,w.capitalize() if r['raw'].istitle() else w)
     if z is not None:queries.append((j,gi,ci,*z))
  queries.sort(key=lambda q:len(q[3]))
  for k in range(0,len(queries),16):
   bs=queries[k:k+16];n=max(len(z[3]) for z in bs)
   dec=torch.full((len(bs),n),m.config.pad_token_id,dtype=torch.long);att=torch.zeros_like(dec);coords=[];targets=[];lengths=[]
   for bi,z in enumerate(bs):
    j,gi,ci,ts,loc,bound=z;dec[bi,:len(ts)]=torch.tensor([m.config.decoder_start_token_id]+ts[:-1]);att[bi,:len(ts)]=1
    places=loc+([bound] if bound is not None else []);lengths.append((len(loc),bound is not None));coords.extend((bi,z) for z in places);targets.extend(ts[z] for z in places)
   ix=[z[0] for z in bs];hh=m.decoder(input_ids=dec,attention_mask=att,encoder_hidden_states=h[ix],encoder_attention_mask=enc['attention_mask'][ix],use_cache=False).last_hidden_state
   sub=hh[[a for a,b in coords],[b for a,b in coords]]
   if m.config.tie_word_embeddings:sub=sub*(m.model_dim**-.5)
   logits=m.lm_head(sub).float();lp=torch.log_softmax(logits,dim=-1)[torch.arange(len(targets)),torch.tensor(targets)].numpy();offset=0
   for z,(ln,bound) in zip(bs,lengths):
    v=lp[offset:offset+ln];edge=float(lp[offset+ln]) if bound else 0.;offset+=ln+int(bound)
    scores[z[1],z[2]]=[float(v.sum()),float(v.mean()),int(ln),edge]
  for gi,(r,cs) in enumerate(grps):
   raw=scores.get((gi,0),[-30.,-30.,1,0.]);items={}
   for ci,w in enumerate(cs,1):
    v=scores.get((gi,ci),[-30.,-30.,1,0.]);items[w]=raw+v+[v[0]-raw[0],v[1]-raw[1],v[3]-raw[3],v[0]+v[3]-raw[0]-raw[3]]
   f.write(json.dumps(dict(id=r['id'],i=r['i'],items=items),ensure_ascii=False)+'\n')
  for rid in bid:f.write(json.dumps({'id':rid,'done':True})+'\n')
  f.flush();nq+=len(queries)
  if (i+8)%32==0 or i+8>=len(ids):print(stage,min(i+8,len(ids)),len(ids),'queries',nq,'seconds',round(time.monotonic()-st,1),flush=True)
 print('RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
