"""Validation-only learned lexical/contextual release of overly broad V4 guard.
No unconstrained generation. Not a new final evaluation. A guarded edit can
be restored only when it already passed frozen V4b acceptance, is RU layout
correction with known word, and local contextual evidence is substantial.
"""
import json,bz2,hashlib,itertools,math
import numpy as np, lightgbm as lgb
import v4_train as t, v4_engine as e, v4_lm as lm
import v3_swap as oldswap,v4_guard_priority as g
from morph_validation import pkey,tag

def prepare(rows,model,bp,mask,tag_names,sf,sb):
    ev,base,flags,_=g.prepare(rows,model,bp,'guard-release')
    pred=g.choose_pred(ev,base,flags,mask)
    valid = (pred==ev.raw)&(base!=ev.raw)
    eligible=np.zeros(len(ev.raw),bool)
    lexgain=np.zeros(len(ev.raw));wordgain=np.zeros(len(ev.raw));morph=np.zeros(len(ev.raw))
    def tid(w):return tag_names.get(tag(w),0)
    off=0
    for d,info in zip(rows,ev.ds):
        ms,opts,anchors,strong=e.span_records(d['raw'])
        for i in range(len(ms)):
            j=off+i
            if not valid[j]:continue
            r=e.lexical(ev.raw[j]); w=e.lexical(base[j])
            if e.b.lang(r)!='en' or e.b.lang(w)!='ru' or not e.mk(w) or not w.isalpha():continue
            eligible[j]=True
            lexgain[j]=e.fr(w)-e.fr(r)
            left=anchors[i-1] if i>0 else '<s>'
            right=anchors[i+1] if i+1<len(ms) else '</s>'
            # Contextual support, not unconditional count gain alone.
            wordgain[j]=max(math.log1p(lm.bi(left,w)),math.log1p(lm.bi(w,right)),math.log1p(lm.tri(left,w,right)))
            c=tid(w);morph[j]=sf[tid(left),c]+sb[c,tid(right)]
        off+=len(ms)
    return ev,base,pred,eligible,lexgain,wordgain,morph

def evaluate(p,params):
    ev,base,pred,eligible,lex,ctx,morph=p
    if params is None:return g.metric(ev,pred,full=True)
    margin,lg,cg,mg=params
    release=eligible&(ev.margin>=margin)&(lex>=lg)&(ctx>=cg)&(morph>=mg)
    out=np.where(release,base,pred)
    return g.metric(ev,out,full=True)

def main():
    lm.load();oldswap.train(); model=lgb.Booster(model_file='v4/model.txt')
    bp=json.load(open('v4/policies_b.json'))['balanced']['params'];mask=json.load(open('v4/guard_priority_policy.json'))['mask']
    names=json.load(open('tag_names.json'));scores=np.load('tag_scores.npz');sf,sb=scores['f'],scores['b']
    syn=t.read('syn_val');ids={x['id'].removesuffix('-clean') for x in syn}
    with bz2.open('v2/rus.tsv.bz2','rt',encoding='utf8') as f:
        ruids={line.split('\t',1)[0] for line in f if line.split('\t',1)[0] in ids}
    sets={'synthetic':[x for x in syn if x['id'].removesuffix('-clean') in ruids],
          'natural':t.read('old_nat_val'),'technical':t.read('tech_val')}
    calibration={k:prepare([r for r in rows if pkey(r)==0],model,bp,mask,names,sf,sb) for k,rows in sets.items()}
    old={k:evaluate(v,None) for k,v in calibration.items()}
    # A finite, fixed grid. No lowering the V4 acceptance thresholds.
    grid=[None,*itertools.product([4,8,12],[0,1.5,3],[0,1,3],[-100,0,1])]
    all_opts=[]
    for params in grid:
        summary={k:evaluate(v,params) for k,v in calibration.items()}
        good=True
        for k,r in summary.items():
            b=old[k]
            good &= r['control_damage']<=b['control_damage'] and r['changes']-r['fixed']<=b['changes']-b['fixed']
            if k=='natural':good &= r['fixed']>=b['fixed']
        if good:all_opts.append((params,summary))
    best=max(all_opts,key=lambda q:(q[1]['synthetic']['fixed'], q[0] is None))
    params,cal=best
    out={'chosen':params,'calibration':{'baseline':old,'chosen':cal},'audit':{}}
    json.dump(out,open('guard_release_results.json','w'),indent=2)
    print('chosen',params,'gain',cal['synthetic']['fixed']-old['synthetic']['fixed'],flush=True)
    for k,rows in sets.items():
        p=prepare([r for r in rows if pkey(r)==1],model,bp,mask,names,sf,sb)
        out['audit'][k]={'baseline':evaluate(p,None),'chosen':evaluate(p,params)}
    json.dump(out,open('guard_release_results.json','w'),indent=2)
if __name__=='__main__':main()
