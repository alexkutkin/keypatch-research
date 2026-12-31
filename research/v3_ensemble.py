"""Constrained pretrained proposal + learned ranker; tune on RU validation only."""
import os,json,time,difflib
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
from rapidfuzz.distance import OSA
import v3_rank as rank
import v2_bench as v
import bench as b
import lightgbm as lgb
P=Path('v3')
def sage_proposal(ds):
    rev='ed51b4a46603931380951a3d8456685c9215864f';n='ai-forever/sage-fredt5-distilled-95m'
    tok=AutoTokenizer.from_pretrained(n,revision=rev,local_files_only=True,trust_remote_code=False)
    m=AutoModelForSeq2SeqLM.from_pretrained(n,revision=rev,local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
    result={}
    for i in range(0,len(ds),12):
        batch=ds[i:i+12];x=tok([d['input'] for d in batch],return_tensors='pt',padding=True)
        with torch.inference_mode(): ids=m.generate(**x,max_new_tokens=min(180,int(x.input_ids.shape[1]*1.6)+8),num_beams=1)
        for d,p in zip(batch,tok.batch_decode(ids,skip_special_tokens=True)):
            rw=d['raw'];pw=b.words(p);final=rw.copy()
            for op,a,z,c,e in difflib.SequenceMatcher(None,rw,pw,autojunk=False).get_opcodes():
                if op=='replace' and z-a==e-c:
                    for j,k in zip(range(a,z),range(c,e)):
                        x,y=rw[j],pw[k]
                        if x.isalpha() and y.isalpha() and len(x)>=3 and not b.protected(x) and b.lang(x)==b.lang(y) and OSA.distance(x.lower(),y.lower())==1 and x.lower().replace('ё','е')!=y.lower().replace('ё','е'):final[j]=y
            result[d['id']]=final
        if i%120==0:print('sage',i,len(ds),flush=True)
    return result
def evalset(ch,sage,mode,th=4,agree=0,alt=0):
    from collections import Counter
    m=Counter()
    for d,words in ch:
        changed=bad=0
        for (q,i,j,margin,second),p in zip(words,sage[d['id']]):
            raw=q['raw'];g=q['gold'];err=raw!=g;candidate=q['cands'][j]
            if mode=='rank':pred=candidate if j and margin>=4 else raw
            elif mode=='sage':pred=p
            elif mode=='ensemble':
                if j and p==candidate and margin>=agree:pred=candidate
                elif j and margin>=th:pred=candidate
                elif p!=raw and p in q['cands'] and (not j or margin<alt):pred=p
                else:pred=raw
            if err:m['dirty']+=1
            if pred!=raw:
                changed+=1;m['changes']+=1;m['fixed']+=err and pred==g;m['false_clean']+=not err
            bad+=pred!=g
        m['documents']+=1;m['exact']+=not bad
        if d['clean']:m['controls']+=1;m['control_damage']+=changed>0
    m=dict(m);m.update(recall=m.get('fixed',0)/max(1,m.get('dirty',0)),precision=m.get('fixed',0)/max(1,m.get('changes',0)),control_rate=m.get('control_damage',0)/max(1,m.get('controls',0)))
    return m
def main():
    torch.set_num_threads(3);rank.channel();mods,w=rank.setup();model=lgb.Booster(model_file=str(P/'ranker.txt'))
    # RU val; separate domain test where neither ranker nor ensemble learned.
    val=[d for d in rank.read('val') if d['lang']=='ru'];test=rank.read('ru_domain')[:320]
    ch=rank.choices(rank.generate('ensemble_val',val,mods,w),model);sp=sage_proposal(val)
    rows=[]
    for th in [3,4,5,6,7,9]:
       for ag in [-4,-2,0,2,4]:
          for alt in [-100,-1,1,3,5,100]:
              rows.append((th,ag,alt,evalset(ch,sp,'ensemble',th,ag,alt)))
    feasible=[r for r in rows if r[3]['precision']>=.96 and r[3]['control_rate']<=.02]
    best=max(feasible,key=lambda r:r[3]['recall']) if feasible else max(rows,key=lambda r:r[3]['recall']+.5*r[3]['precision']-3*r[3]['control_rate'])
    params=best[:3];r={'params':params,'feasible':bool(feasible),'val':{'ensemble':best[3],'rank':evalset(ch,sp,'rank'),'sage':evalset(ch,sp,'sage')}}
    print('val',r,flush=True)
    ch=rank.choices(rank.generate('ensemble_test',test,mods,w),model);sp=sage_proposal(test)
    r['test']={k:evalset(ch,sp,k,*params) for k in ['ensemble','rank','sage']}
    r['test_ids']=[d['id'] for d in test];(P/'ensemble_metrics.json').write_text(json.dumps(r,indent=2));print('final',r['test'],flush=True)
if __name__=='__main__':main()
