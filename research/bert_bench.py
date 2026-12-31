import os,sys,time,json,math
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForMaskedLM
import bench as b
torch.set_num_threads(4)
ROOT=Path(__file__).parent
OUT=ROOT/'results'
MODEL='cointegrated/rubert-tiny'
REV='5441c5ea8026d4f6d7505ec004845409f1259fb1'
t=time.perf_counter()
tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,trust_remote_code=False,local_files_only=True)
model=AutoModelForMaskedLM.from_pretrained(MODEL,revision=REV,trust_remote_code=False,use_safetensors=True,local_files_only=True).eval()
model_load=time.perf_counter()-t
print('model loaded',type(model).__name__,sum(p.numel() for p in model.parameters()),round(model_load,2),flush=True)
@lru_cache(maxsize=100000)
def encode(w):
    ids=tok.encode(w,add_special_tokens=False)
    return tuple(ids)

def calc_bert(rec,batch_size=128):
    # For each token, group candidates by BERT subword count. Mask the entire candidate
    # span and use average log probability of its pieces. This is approximate scoring,
    # not probability of an entire sentence (nor free generation).
    tasks={}; vals=[];pos=0
    for sent in rec:
        raw=[a[0] for a in sent]
        for i,(w,g,k,rows) in enumerate(sent):
            start=pos;pos+=len(rows)
            vals.extend([0.0]*len(rows))
            if len(rows)<2:continue
            left=encode(' '.join(raw[max(0,i-5):i]))[-24:]
            right=encode(' '.join(raw[i+1:i+6]))[:24]
            group={}
            for j,(v,_) in enumerate(rows):
                vi=encode(v)
                if len(vi)>0 and len(vi)<=8:
                    group.setdefault(len(vi),[]).append((start+j,vi))
            for n,vs in group.items():
                key=(left,right,n)
                tasks.setdefault(key,[]).extend(vs)
    items=list(tasks.items()); print('masked contexts',len(items),'candidates',len(vals),flush=True)
    t0=time.perf_counter()
    for ix in range(0,len(items),batch_size):
        batch=items[ix:ix+batch_size]
        seqs=[];positions=[];ns=[]
        for (left,right,n), vs in batch:
            seqs.append([tok.cls_token_id,*left,*([tok.mask_token_id]*n),*right,tok.sep_token_id])
            positions.append(1+len(left));ns.append(n)
        L=max(map(len,seqs)); ids=torch.full((len(batch),L),tok.pad_token_id,dtype=torch.long)
        mask=torch.zeros_like(ids)
        for i,s in enumerate(seqs):
            ids[i,:len(s)]=torch.tensor(s);mask[i,:len(s)]=1
        with torch.inference_mode():
            hidden=model.bert(input_ids=ids,attention_mask=mask).last_hidden_state
            mask_hidden=torch.cat([hidden[j,positions[j]:positions[j]+ns[j]] for j in range(len(batch))],dim=0)
            logp=model.cls(mask_hidden).log_softmax(-1)
            offset=0
            for n,((_,_,_),vs) in zip(ns,batch):
                probs=logp[offset:offset+n].numpy()
                for j,vi in vs: vals[j]=float(probs[np.arange(n),np.array(vi)].mean())
                offset+=n
        if ix and ix%(batch_size*40)==0:print('contexts done',ix,'seconds',round(time.perf_counter()-t0,1),flush=True)
    return np.array(vals,np.float32)
def load_data():
    return {s:[json.loads(line) for line in (OUT/f'{s}.jsonl').read_text().splitlines()] for s in ['train','val','test']}
def main():
    data=load_data();t=time.perf_counter();b.SYM=b.setup();b.UN,b.BI=b.train_context(data['train'])
    rec={s:[b.record(d) for d in data[s]] for s in ['val','test']}
    flat={s:b.flat(rec[s]) for s in rec}
    value={}
    for s in rec:
        t=time.perf_counter();value[s]=calc_bert(rec[s]);np.save(OUT/f'bert_{s}.npy',value[s]);print(s,'scored',round(time.perf_counter()-t,1),flush=True)
    # Choose weight and abstention margin exclusively on validation.
    xv,yv,gv=flat['val'];xx,yx,gx=flat['test']
    best=None
    for w in [0.15,.3,.6,1.,1.5,2.]:
        sv=b.raw_scores(xv,'dict')+w*value['val']
        margin,vm=b.tune(sv,gv,rec['val'])
        feasible=vm['damage']<=.005
        key=(feasible,vm['recall'] if feasible else -vm['damage'],vm['precision'])
        if best is None or key>best[0]:best=(key,w,margin,vm)
    _,weight,margin,vm=best
    score=b.raw_scores(xx,'dict')+weight*value['test']
    pp=b.predict(score,gx,margin);mm=b.metrics(pp,gx,rec['test'])
    print('BERT',weight,margin,mm,flush=True)
    def replace_tokens(d,ps):
        ms=list(b.TOKEN.finditer(d['input']));assert len(ms)==len(ps)
        chunks=[];p=0
        for m,v in zip(ms,ps):chunks.extend([d['input'][p:m.start()],v]);p=m.end()
        chunks.append(d['input'][p:]);return ''.join(chunks)
    predictions=[json.loads(line) for line in (OUT/'test_predictions.jsonl').read_text().splitlines()]
    pos=0
    for d,entry in zip(data['test'],predictions):
        n=len(d['raw']);entry['bert']=replace_tokens(d,pp[pos:pos+n]);pos+=n
    (OUT/'test_predictions.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in predictions))
    r=json.loads((OUT/'metrics.json').read_text())
    # Warm model, small independent requests, no batching across sentences.
    times=[]
    b.candidates.cache_clear()
    for d in data['test'][:50]:
        t=time.perf_counter();rec0=[b.record(d)];X,y,g=b.flat(rec0);v=calc_bert(rec0);b.predict(b.raw_scores(X,'dict')+weight*v,g,margin);times.append((time.perf_counter()-t)*1000)
    r['methods']['bert']={'weight':weight,'margin':margin,'validation':vm,'test':mm,'latency_ms':{'p50':float(np.percentile(times,50)),'p95':float(np.percentile(times,95)),'n':len(times)},'parameters':sum(p.numel() for p in model.parameters()),'model_load_s':model_load}
    for z in r['challenges']:
        raw=z['input'];w=b.words(raw);d={'raw':w,'gold':w,'kind':['clean']*len(w),'input':raw}
        re0=[b.record(d)];X,y,g=b.flat(re0);v=calc_bert(re0);z['bert']=replace_tokens(d,b.predict(b.raw_scores(X,'dict')+weight*v,g,margin))
    (OUT/'metrics.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
    print('done',flush=True)
if __name__=='__main__':main()
