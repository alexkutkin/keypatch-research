"""Development only: exact native feature dump; no frozen final test loaded.
Compare frozen shipped linear, constrained boosted models, and one-hop layout
neighbor context. Experimental scores live in Python; no native port claimed."""
import sys, json, collections, math, time, pickle, argparse
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from train_native import dump,load,grouped,vectorized,Metrics,make_choices

def expanded(groups,rows,bi):
    # Candidate labels are not consulted here. Native groups ordered by byte-span.
    bydoc=collections.defaultdict(list)
    for group in groups: bydoc[group[0][0]].append(group)
    result=[]
    for rid,gs in bydoc.items():
        gs.sort(key=lambda g:g[0][1]); raw=rows[rid]['raw']
        for j,g in enumerate(gs):
            out=[]
            for q in g:
                i,s,e,original,gold,c,f=q
                # F6 and F8 are layout / layout+swap; F9 and F10 mark Cyrillic.
                layout=(f[6] or f[8])
                neighbor_ev=[]; pair_ev=[]; counts=[]
                for direction in [-1,1]:
                    k=j+direction
                    ev=pair=cnt=0.
                    if 0<=k<len(gs) and layout:
                        ng=gs[k]; n=ng[0]
                        sep=raw[n[2]:s] if direction==-1 else raw[e:n[1]]
                        if sep and sep.isspace() and '\n' not in sep and '\r' not in sep:
                            poss=[v for v in ng if (v[-1][6] or v[-1][8]) and v[-1][9]==f[9] and v[-1][10]==f[10]]
                            if poss:
                                # Evidence must come from the physical alternative only.
                                ev=max(v[-1][2] for v in poss)
                                cnt=float(any(v[-1][2]>1.0 and not v[-1][3] for v in poss))
                                pair=max(math.log1p(bi.get((v[5].lower(),c.lower()) if direction==-1 else (c.lower(),v[5].lower()),0)) for v in poss)
                    neighbor_ev.append(ev); pair_ev.append(pair); counts.append(cnt)
                more=[*neighbor_ev,*pair_ev,*counts,sum(pair_ev),sum(counts)]
                out.append((*q[:-1], list(f)+more))
            result.append(out)
    return result

def choose_scores(groups,scores):
    ds=[]; at=0
    for g in groups:
        sc=scores[at:at+len(g)];at+=len(g)
        ids=np.argsort(-sc,kind='stable')
        r=g[int(ids[0])]; other=[int(j) for j in ids[1:] if g[int(j)][5]!=r[5]]
        gap=float(sc[ids[0]]-sc[other[0]]) if other else 1000.
        ds.append((r[0],r[1],r[2],sum(a!=b for a,b in zip(r[3],r[4])),sum(a!=b for a,b in zip(r[5],r[4])),float(sc[ids[0]]),gap))
    return ds

def metrics(m,th,gp):
    return {'syn':m.eval(th,gp,['syn_val']),'natural':m.eval(th,gp,['old_nat_val','mobile_val']),'tech':m.eval(th,gp,['tech_val'])}

def feasible(d):
    sn,nt,te=d['syn'],d['natural'],d['tech']
    return sn['precision']>=.97 and sn['control_rate']<=.01 and nt['precision']>=.90 and nt['control_rate']<=.02 and te['control_rate']<=.03

def objective(d):return .65*d['syn']['recall']+.35*d['natural']['recall']

def split_syn(rows):
    # Language of synthetic corpus ID via lookup if present; for practical
    # diagnostics the gold text script majority is only an approximate slice.
    return ['ru' if sum('а'<=c.lower()<='я' or c.lower()=='ё' for c in r['gold'])>sum('a'<=c.lower()<='z' for c in r['gold']) else 'en' for r in rows]

def breakdown(choices, rows, th, gp):
    # Report by corruption class + primarily Cyrillic gold. Do not select
    # policy from this diagnostic, and never call it an exact Russian slice.
    nrows=[dict(r) for r in rows]; split=split_syn(rows)
    for i,r in enumerate(nrows):
        if r['dataset']=='syn_val':r['dataset']='syn_'+split[i]+'_'+r['kind']
    m=Metrics(choices,nrows)
    keys=sorted(set(r['dataset'] for r in nrows if r['dataset'].startswith('syn_')))
    return {k:m.eval(th,gp,[k]) for k in keys}

def main():
    a=argparse.ArgumentParser();a.add_argument('--research',required=True,type=Path);a.add_argument('--native',required=True,type=Path);a.add_argument('--lexicon',required=True,type=Path);a.add_argument('--output',required=True,type=Path)
    p=a.parse_args();d=p.research/'v4'
    train=load(d,['syn_train','old_nat_train','mobile_train']);val=load(d,['syn_val','old_nat_val','mobile_val','tech_val'])
    cache=p.output.with_suffix('.pkl')
    if cache.exists(): tr,va=pickle.loads(cache.read_bytes())
    else:
        tr=grouped(train,dump(train,p.native,p.lexicon));va=grouped(val,dump(val,p.native,p.lexicon));cache.write_bytes(pickle.dumps((tr,va)))
    text=(p.lexicon.parent/'model.tsv').read_text().splitlines();th,gp,bias=map(float,text[0].split('\t'));coef=np.asarray([float(x) for x in text[1].split('\t')]);baselinechoices=make_choices(va,coef,bias);base=metrics(Metrics(baselinechoices,val),th,gp)
    print('BASELINE',json.dumps(base),flush=True)
    truth=[]
    for g in va:
        for i,s,e,raw,gold,c,f in g:
            if raw!=gold and c==gold:truth.append((i,s,e,sum(a!=b for a,b in zip(raw,gold)),0,1.0,1000));break
    oracle=metrics(Metrics(truth,val),.5,0)
    print('ORACLE',json.dumps(oracle),flush=True)
    result={'frozen_linear':base,'candidate_oracle':oracle,'baseline_breakdown':breakdown(baselinechoices,val,th,gp),'oracle_breakdown':breakdown(truth,val,.5,0),'models':[]}
    bi={}
    for l in (p.lexicon.parent/'bigrams.tsv').open(encoding='utf-8'):
        x=l.rstrip('\r\n').split('\t')
        if len(x)==3:bi[x[0],x[1]]=int(x[2])
    for extra in [False,True]:
        tg,vg=(expanded(tr,train,bi),expanded(va,val,bi)) if extra else (tr,va)
        X,Y,W=vectorized(tg,train);V=np.asarray([q[-1] for g in vg for q in g])
        print('FEATURES',X.shape,'validation',V.shape,flush=True)
        for max_leaf_nodes,max_iter in [(8,100),(15,160),(31,150)]:
            for weight in [1,4]:
                t0=time.monotonic()
                est=HistGradientBoostingClassifier(max_leaf_nodes=max_leaf_nodes,max_iter=max_iter,learning_rate=.08,l2_regularization=1.,random_state=27,early_stopping=False)
                est.fit(X,Y,sample_weight=W*np.where(Y==1,weight,1))
                sc=est.decision_function(V);ch=choose_scores(vg,sc);m=Metrics(ch,val)
                best=None
                for threshold in np.arange(-3,6.01,.25):
                    for gap in [0,.25,.5,1.,1.5]:
                        q=metrics(m,threshold,gap)
                        if not feasible(q):continue
                        if best is None or objective(q)>best[0]:best=(objective(q),float(threshold),float(gap),q)
                if best:
                    o,t,g,q=best
                    result['models'].append({'extra_context':extra,'leaves':max_leaf_nodes,'iters':max_iter,'positive_weight':weight,'threshold':t,'gap':g,'objective':o,'metrics':q,'breakdown':breakdown(ch,val,t,g),'elapsed_s':time.monotonic()-t0})
                    print('CANDIDATE',extra,max_leaf_nodes,weight,'objective',round(o,4),json.dumps(q),flush=True)
                else: print('NO FEASIBLE',extra,max_leaf_nodes,weight,flush=True)
                p.output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print('DONE',flush=True)
if __name__=='__main__':main()
