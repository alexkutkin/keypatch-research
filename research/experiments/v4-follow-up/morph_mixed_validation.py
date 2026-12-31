"""Validation-only ablation of tag-context LM on frozen V4b.
Build tag model from V4 train-only count LM; no retraining of V4b.
Deterministic paired calibration/audit split of V4 validation, no final data.
"""
import json, hashlib, collections, math, bz2
from functools import lru_cache
import numpy as np, lightgbm as lgb
import v4_train as t, v4_engine as e, v4_lm as lm
import v3_swap as oldswap, v4_guard_priority as guard

@lru_cache(maxsize=400000)
def tag(word):
    if t.e.b.lang(word) != 'ru' or not word.isalpha(): return 'X'
    p=e.M.parse(word.lower())[0]
    tg=p.tag
    if not tg.POS: return 'X'
    if tg.POS=='PREP': return 'PREP:'+word.lower()
    return '/'.join(str(x or '-') for x in (tg.POS,tg.case,tg.number,tg.gender))

def fit_tags():
    names={'X':0}; vocab=np.zeros(len(lm.VOC),dtype=np.int32)
    for w,i in lm.VOC.items():
        name=tag(w)
        vocab[i]=names.setdefault(name,len(names))
    # Smooth pair marginals within valid Russian tag pairs, mapped from train counts.
    k=np.array(lm.BC[0]); v=np.array(lm.BC[1],dtype=np.float64)
    t0=vocab[k>>21]; t1=vocab[k&lm.MASK]
    ok=(t0!=0)&(t1!=0); n=len(names)
    counts=np.bincount((t0[ok]*n+t1[ok]),weights=v[ok],minlength=n*n).reshape(n,n)
    # P(tag now | tag prev) relative to unconditional tag probability.
    # This log-odds feature is centered (no evidence -> 0), smoothed with 20 pseudo-observations.
    row=counts.sum(axis=1); col=counts.sum(axis=0); tot=counts.sum()
    prior=(col+1)/(tot+n); prev=(row+1)/(tot+n)
    ratio_f=(counts+20*prior[np.newaxis,:])/(row[:,np.newaxis]+20)/prior[np.newaxis,:]
    ratio_b=(counts+20*prev[:,np.newaxis])/(col[np.newaxis,:]+20)/prev[:,np.newaxis]
    s_f=np.clip(np.log(ratio_f),-4,4); s_b=np.clip(np.log(ratio_b),-4,4)
    s_f[0,:]=s_f[:,0]=0; s_b[0,:]=s_b[:,0]=0
    print('tag vocabulary',n,'valid pairs',int(tot),flush=True)
    return names,s_f,s_b
def save_tags(names,s_f,s_b):
    json.dump(names,open('tag_names.json','w'));np.savez('tag_scores.npz',f=s_f,b=s_b)

def validation_data(rows,model,names,sf,sb):
    data=t.build(rows,'validation'); X,Y,W,groups,docs=data
    margins=np.zeros(len(X),dtype=np.float32)
    anchors=[t.e.span_records(d['raw'])[2] for d in rows]
    def tid(w):return names.get(tag(w),0)
    for a,z,di,i,raw,gold,safe,mx,vs in groups:
        if a<0:continue
        ws=anchors[di]
        left=tid(ws[i-1]) if i>0 else 0
        right=tid(ws[i+1]) if i+1<len(ws) else 0
        for offset,full in enumerate(vs):
            w=t.e.lexical(full)
            c=tid(w)
            margins[a+offset]=sf[left,c]+sb[c,right]
    original=model.predict(X,raw_score=True,num_threads=4)
    return groups,docs,original,margins
def choices(groups,original,extra,weight):
    sc=original+weight*extra
    out=[]
    for a,z,di,i,raw,gold,safe,mx,vs in groups:
        if a<0:
            out.append((raw,gold,raw,-100.,-100.,-100.,safe,mx));continue
        ss=sc[a:z]
        j=int(np.argmax(ss[1:]))+1 if len(ss)>1 else 0
        other=max([ss[k] for k in range(1,len(ss)) if k!=j],default=-100.)
        out.append((raw,gold,vs[j],float(ss[j]-ss[0]),float(ss[j]-other),float(ss[j]),safe,mx))
    return out

def pkey(row):
    # Pair clean and dirty sibling, group exact normalised target.
    # No final example is read by this script.
    return hashlib.sha256(row['gold'].casefold().encode()).digest()[0] % 2

def main():
    lm.load();oldswap.train()
    names=json.load(open('tag_names.json'))
    scores=np.load('tag_scores.npz')
    sf,sb=scores['f'],scores['b']
    model=lgb.Booster(model_file='v4/model.txt')
    bp=json.load(open('v4/policies_b.json'))['balanced']['params']
    mask=json.load(open('v4/guard_priority_policy.json'))['mask']
    russian=lambda x:t.e.b.lang(x['gold'])=='ru'
    syn=t.read('syn_val')
    ids={x['id'].removesuffix('-clean') for x in syn}
    with bz2.open('v2/rus.tsv.bz2','rt',encoding='utf8') as f:
        ruids={line.split('\t',1)[0] for line in f if line.split('\t',1)[0] in ids}
    # Independent mixed-language Russian-source slice, excluding the pure
    # Russian selections examined in the initial pilot.
    sets={
      'synthetic': [x for x in syn if x['id'].removesuffix('-clean') in ruids and not russian(x)],
      'natural': [x for x in t.read('old_nat_val') if russian(x)],
    }
    # Tech validation complements Russian-only ordinary validation.
    # Do not read tech_final.
    sets['technical']=t.read('tech_val')
    allout={'calibration':{},'audit':{}}
    weights=[0,.25,.5,1,2]
    def eval_weights(rs,ws):
        g,ds,original,extra=validation_data(rs,model,names,sf,sb)
        results={}
        for w in ws:
          ev=t.Eval(choices(g,original,extra,w),ds)
          base,flags=guard.domain_masks(rs,ev,bp)
          p=guard.choose_pred(ev,base,flags,mask)
          results[str(w)]=guard.metric(ev,p,full=True)
        return results
    # Calibrate only on split 0. Keep baseline safety and natural recall.
    for name,rows in sets.items():
      rs=[x for x in rows if pkey(x)==0]
      if rs:allout['calibration'][name]=eval_weights(rs,weights)
    v=allout['calibration']; eligible=[]
    for w in weights:
      good=True
      for name,m in v.items():
        old=m['0'];new=m[str(w)]
        good &= new['control_damage']<=old['control_damage']
        good &= new['changes']-new['fixed']<=old['changes']-old['fixed']
        if name=='natural':good &= new['fixed']>=old['fixed']
      if good:eligible.append(w)
    chosen=max(eligible,key=lambda w:(v['synthetic'][str(w)]['fixed'],-w))
    allout['chosen']=chosen
    json.dump(allout,open('morph_mixed_validation_results.json','w'),indent=2)
    print('chosen from calibration only',chosen,flush=True)
    # Audit split is untouched until weight has been chosen and persisted.
    # Also evaluate a pre-specified w=1 as exploratory fixed-weight effect, not
    # an alternative selected on audit. Report it as negative if worse.
    for name,rows in sets.items():
      rs=[x for x in rows if pkey(x)==1]
      if rs:allout['audit'][name]=eval_weights(rs,sorted({0,chosen,1}))
      json.dump(allout,open('morph_mixed_validation_results.json','w'),indent=2)

if __name__=='__main__':main()
