"""Optional neural reject/rescue stage for SAME-LANGUAGE adjacent swaps.
Approximate within-word-left-to-right PLL (Kauf & Ivanova ACL 2023).
No generated tokens are inserted. Rules frozen on validation only.
"""
import json,time,math,collections
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForMaskedLM
import lightgbm as lgb
import v4_train as t
import v4_engine as e
import v4_lm as lm
import v3_swap as oldswap
import bench as b
from v4_data import stable
P=Path('v4')
MODELS={'ru':('cointegrated/rubert-tiny2','e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae'),'en':('distilbert/distilbert-base-uncased','12040accade4e8a0f71eabdb258fecc2e7e948be')}
def subset(rows,n):
    ids=sorted({d['id'].removesuffix('-clean') for d in rows},key=stable)[:n];ss=set(ids);return [d for d in rows if d['id'].removesuffix('-clean') in ss]
def calc_pll(tasks,lang):
    name,rev=MODELS[lang]
    tok=AutoTokenizer.from_pretrained(name,revision=rev,local_files_only=True,trust_remote_code=False)
    m=AutoModelForMaskedLM.from_pretrained(name,revision=rev,local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
    print('MLM',lang,sum(p.numel() for p in m.parameters()),'tasks',len(tasks),flush=True)
    records=[];out={};counts={}
    from functools import lru_cache
    @lru_cache(maxsize=30000)
    def enc(x):return tok.encode(x,add_special_tokens=False)
    for k,left,w,right in tasks:
        wid=enc(w)
        if not wid or len(wid)>8 or tok.unk_token_id in wid:continue
        L=enc(left)[-35:];R=enc(right)[:35]
        out[k]=0.;counts[k]=len(wid)
        for j,y in enumerate(wid):
            ids=[tok.cls_token_id,*L,*wid[:j],*([tok.mask_token_id]*(len(wid)-j)),*R,tok.sep_token_id]
            records.append((k,ids,1+len(L)+j,y))
    st=time.perf_counter()
    for i in range(0,len(records),64):
        batch=records[i:i+64];T=max(len(q[1]) for q in batch)
        ids=torch.full((len(batch),T),tok.pad_token_id,dtype=torch.long);mask=torch.zeros_like(ids)
        for j,q in enumerate(batch):ids[j,:len(q[1])]=torch.tensor(q[1]);mask[j,:len(q[1])]=1
        with torch.inference_mode():
            if lang=='ru':
                h=m.bert(input_ids=ids,attention_mask=mask).last_hidden_state;z=m.cls(h[torch.arange(len(batch)),torch.tensor([q[2] for q in batch])])
            else:
                h=m.distilbert(input_ids=ids,attention_mask=mask).last_hidden_state
                h=h[torch.arange(len(batch)),torch.tensor([q[2] for q in batch])]
                z=m.vocab_projector(m.vocab_layer_norm(m.activation(m.vocab_transform(h))))
            ll=z.log_softmax(-1)[torch.arange(len(batch)),torch.tensor([q[3] for q in batch])].cpu().numpy()
        for q,p in zip(batch,ll):out[q[0]]+=float(p)
        if i and i%3200==0:print(lang,i,len(records),'s',round(time.perf_counter()-st,1),flush=True)
    return out,counts
def prepare(docs,model,baseparams):
    data=t.build(docs,'mlm_prepare');ch,ds=t.choices(data,model);ev=t.Eval(ch,ds)
    arr=np.array([q[3] for q in ch]);ab=ev.abs;alt=ev.alt;raw=ev.raw
    tasks=collections.defaultdict(list);eligible=[]
    X,Y,W,groups,info=data
    for ix,(a,z,di,i,r,g,safe,mx,vs) in enumerate(groups):
        # score only uncertain same-language candidates, both raw and proposed word.
        al=alt[ix];l=b.lang(e.lexical(r));word=e.lexical(al);old=e.lexical(r)
        if r==al or l not in MODELS or b.lang(word)!=l or not -10<=arr[ix]<=10 or ab[ix]<-8:continue
        # exact adjacent transposition anywhere in the alphabetic portion;
        # use no neural proposals beyond the original constrained shortlist.
        if len(r)!=len(al):continue
        ix0=[j for j,(aa,bb) in enumerate(zip(r,al)) if aa!=bb]
        if len(ix0)!=2 or ix0[1]!=ix0[0]+1 or r[ix0[0]]!=al[ix0[1]] or r[ix0[1]]!=al[ix0[0]]:continue
        if not 2<=len(word)<=25:continue
        cs=e.CHUNK.findall(docs[di]['raw']);left=' '.join(cs[max(0,i-5):i]);right=' '.join(cs[i+1:i+6])
        tasks[l].extend([((ix,0),left,old,right),((ix,1),left,word,right)]);eligible.append(ix)
    dif=np.full(len(ch),np.nan);return ev,tasks,dif,eligible
def metrics(ev,p,full=False):
    changed=p!=ev.raw;correct=(p==ev.gold)&changed&ev.dirty;bad=p!=ev.gold
    exact=np.bincount(ev.doc,weights=bad,minlength=len(ev.ds))==0
    dc=np.bincount(ev.doc,weights=changed,minlength=len(ev.ds))>0
    r=dict(fixed=int(correct.sum()),dirty=int(ev.dirty.sum()),changes=int(changed.sum()),controls=int(ev.clean.sum()),control_damage=int((ev.clean&dc).sum()),dirty_docs=int((~ev.clean).sum()),dirty_exact=int((~ev.clean&exact).sum()))
    r.update(recall=r['fixed']/max(1,r['dirty']),precision=r['fixed']/max(1,r['changes']),control_rate=r['control_damage']/max(1,r['controls']),exact_dirty=r['dirty_exact']/max(1,r['dirty_docs']))
    return r
def baseline(ev,params):
    th,gap,absolute,agree=params
    thresholds=np.where((ev.alt==ev.safe)&(ev.alt!=ev.raw),th-agree,th)
    return np.where((ev.margin>=thresholds)&(ev.gap>=gap)&(ev.abs>=absolute),ev.alt,ev.raw)
def predict(ev,dif,baseparams,pm):
    delta,floor,vm=pm;b0=baseline(ev,baseparams);th,g,ab,agr=baseparams
    rescue=(b0==ev.raw)&(ev.alt!=ev.raw)&np.isfinite(dif)&(dif>=delta)&(ev.margin>=floor)
    veto=(b0!=ev.raw)&np.isfinite(dif)&(dif<=-vm)&(ev.margin<th+5)
    return np.where(veto,ev.raw,np.where(rescue,ev.alt,b0))
def score_all(ev,tasks,dif,eligible):
    for l,q in tasks.items():
        out,n=calc_pll(q,l)
        for ix in eligible:
            if (ix,0) in out and (ix,1) in out:dif[ix]=out[ix,1]-out[ix,0]
    return dif
def get(docs,model,params):
    ev,task,dif,ix=prepare(docs,model,params);return ev,score_all(ev,task,dif,ix)
def main():
    torch.set_num_threads(4);lm.load();oldswap.train();m=lgb.Booster(model_file=str(P/'model.txt'));bp=json.loads((P/'policies_b.json').read_text())['balanced']['params']
    # Pair clean controls with validation corruptions. All natural validation, plus
    # a deterministic 250-pair synthetic subset to prevent regression in clean text.
    nat=t.load_names(['old_nat_val','mobile_val']);syn=subset(t.read('syn_val'),250)
    ne,nd=get(nat,m,bp);se,sd=get(syn,m,bp)
    rows=[]
    for delta in [2,4,6,8,10,14,1000]:
        for floor in [-8,-5,-3,0]:
            for veto in [4,8,1000]:
                pm=(delta,floor,veto);nr=metrics(ne,predict(ne,nd,bp,pm));sr=metrics(se,predict(se,sd,bp,pm))
                rows.append((pm,nr,sr))
    nb=metrics(ne,baseline(ne,bp));sb=metrics(se,baseline(se,bp))
    feasible=[q for q in rows if q[1]['precision']>=max(.95,nb['precision']-.01) and q[1]['control_rate']<=.01 and q[2]['precision']>=max(.97,sb['precision']-.005) and q[2]['control_rate']<=.01]
    # Require precision and clean control before choosing recall improvement.
    chosen=max(feasible,key=lambda q:.75*q[1]['recall']+.25*q[2]['recall']) if feasible else ((1000,0,1000),nb,sb)
    pm=chosen[0];res={'params':pm,'feasible':bool(feasible),'baseparams':bp,'val':{'natural_baseline':nb,'natural_neural':chosen[1],'syn_baseline':sb,'syn_neural':chosen[2]},'eligible_val':{'natural':int(np.isfinite(nd).sum()),'synthetic':int(np.isfinite(sd).sum())}}
    (P/'mlm_policy_frozen.json').write_text(json.dumps(res,indent=2));print('MLM policy',res,flush=True)
    for name in ['gh_test','mobile_test','med_test','mobile_full_test','gh_clean','syn_final']:
        ds=t.read(name)
        if name=='syn_final':ds=subset(ds,300)
        if not ds:continue
        ev,dif=get(ds,m,bp);r={'base':metrics(ev,baseline(ev,bp)),'neural':metrics(ev,predict(ev,dif,bp,pm)),'eligible':int(np.isfinite(dif).sum()),'ids':[d['id'] for d in ds]}
        res[name]=r;print(name,r['base'],r['neural'],'neural checked',r['eligible'],flush=True)
        (P/'mlm_metrics.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':main()
