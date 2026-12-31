"""Domain-aware KEEP gate. No new replacement proposals. Tune only on validation.
Technical vocabulary snapshot from public package/topic catalog; no user telemetry.
"""
import json,re,collections,time
from pathlib import Path
import numpy as np
import lightgbm as lgb
import v4_train as t
import v4_engine as e
import v4_lm as lm
import v3_swap as oldswap
import bench as b
P=Path('v4')
names=set()
for v in json.loads((P/'npm_packages.json').read_text()).values():
 if isinstance(v,list):names.update(x[0].lower().split('/')[-1] for x in v)
if (P/'github_topics.json').exists():names.update(json.loads((P/'github_topics.json').read_text()))
names.update(x.lower() for x in b.TRAIN_NAMES)
CODE=re.compile(r'\x60{3}[\s\S]*?\x60{3}|\x60[^\x60]*\x60|<[^<>\n]+>|https?://[^\s]+|(?:[A-Za-z]:[\\/]|/)[^\s]+|\b[\w-]+\.(?:[A-Za-z]{1,6})\b|\b(?:git|npm|pnpm|yarn|pip|uv|docker)\b[^\n;]*|--[\w-]+',re.I)
def lexical(x):return e.lexical(x)
def domain_masks(docs,ev,params):
    th,gap,absolute,agree=params
    thresholds=np.where((ev.alt==ev.safe)&(ev.alt!=ev.raw),th-agree,th)
    base=np.where((ev.margin>=thresholds)&(ev.gap>=gap)&(ev.abs>=absolute),ev.alt,ev.raw)
    flags=np.zeros((len(ev.raw),4),bool)
    offset=0
    for d,info in zip(docs,ev.ds):
        ms=list(e.CHUNK.finditer(d['raw']));n=len(ms);raw=ev.raw[offset:offset+n];dst=base[offset:offset+n]
        ws=[lexical(w) for w in raw];freqs=collections.Counter(w.casefold() for w in ws)
        cm=list(CODE.finditer(d['raw']));terms=set()
        for m in cm:
            terms.update(w.casefold() for w in b.words(m.group()))
        known_terms=sum(w.casefold() in names and len(w)>=3 for w in ws)
        technical=bool(cm or known_terms>=2 or re.search(r'[{}_=<>\\]|\b[A-Z]{2,}\b',d['raw']))
        for i,(m,r,a) in enumerate(zip(ms,raw,dst)):
            if r==a:continue
            w=ws[i];v=lexical(a);rl=b.lang(w);al=b.lang(v);j=offset+i
            nearby=[ws[k] for k in range(max(0,i-3),min(n,i+4)) if k!=i]
            votes=collections.Counter(b.lang(z) for z in nearby if z.isalpha() and (e.fr(z)>=2 or e.mk(z)) and len(z)>=2)
            run=sum(raw[k]!=dst[k] and b.lang(lexical(dst[k]))==al and b.lang(lexical(raw[k]))!=al for k in range(max(0,i-2),min(n,i+3)) if k!=i)
            # Structural guards: only protect clear code spans, not all punctuation.
            # Ordinary dot is allowed in layout errors (e.g. ю) when pieces are not code.
            dotted=re.search(r'[A-Za-z][A-Za-z0-9_]*\.[A-Za-z][A-Za-z0-9_]*',r)
            dotted_code=bool(dotted and (any(c.isupper() for c in dotted.group()) or all(e.fr(x)>=2 for x in dotted.group().split('.'))))
            explicit=any(m.start()<q.end() and m.end()>q.start() and (q.group().startswith(('`','<','http','/','--')) or '\\' in q.group() or re.search(r'\b(?:git|npm|pip|docker|yarn|pnpm)\b',q.group())) for q in cm)
            flags[j,0]=explicit or dotted_code or bool(re.search(r'[=_]|::',r))
            # Domain lexicon is activated only for technical text and genuine
            # titlecase or minority-script words; ordinary words remain eligible.
            title=w.istitle();minority=votes[al]>=2 and votes[al]>votes[rl]
            term=(w.casefold() in names or w.casefold() in terms)
            repeated=freqs[w.casefold()]>=2 and len(w)>=3 and title
            # Conservative titlecase preservation for plausible real foreign nouns.
            known_foreign=title and minority and e.fr(w)>=1.5 and rl!=al and rl=='en'
            flags[j,1]=technical and (term and (title or minority or w.casefold() in terms) or repeated or known_foreign) and run==0
            # Don't flip an intentional lone symbol in technical prose, unless part
            # of a contiguous wrong-layout run.
            flags[j,2]=technical and len(w)==1 and rl=='en' and al!=rl and run==0
            # Reject isolated cross-script conversion against local language.
            flags[j,3]=rl!=al and rl in ('ru','en') and al in ('ru','en') and votes[rl]>=2 and votes[rl]>votes[al] and run==0 and (e.fr(w)>=1.0 or e.mk(w) or technical)
        offset+=n
    return base,flags
def metric(ev,p,full=False):
    changed=p!=ev.raw;correct=(p==ev.gold)&changed&ev.dirty;bad=p!=ev.gold;exact=np.bincount(ev.doc,weights=bad,minlength=len(ev.ds))==0;dc=np.bincount(ev.doc,weights=changed,minlength=len(ev.ds))>0
    r=dict(fixed=int(correct.sum()),dirty=int(ev.dirty.sum()),changes=int(changed.sum()),controls=int(ev.clean.sum()),control_damage=int((ev.clean&dc).sum()),dirty_docs=int((~ev.clean).sum()),dirty_exact=int((~ev.clean&exact).sum()))
    r.update(recall=r['fixed']/max(1,r['dirty']),precision=r['fixed']/max(1,r['changes']),control_rate=r['control_damage']/max(1,r['controls']),exact_dirty=r['dirty_exact']/max(1,r['dirty_docs']))
    if full:
        r['by']={}
        for k in sorted(set(ev.kind)):
            dd=ev.kind==k;mask=dd[ev.doc];d0=ev.dirty&mask;c0=changed&mask;f0=correct&mask
            r['by'][k]=dict(docs=int(dd.sum()),exact=int((dd&exact).sum()),dirty=int(d0.sum()),fixed=int(f0.sum()),changes=int(c0.sum()))
    return r
def prepare(docs,model,params,name):
    dt=t.build(docs,name);ev=t.Eval(*t.choices(dt,model));base,flags=domain_masks(docs,ev,params);return ev,base,flags,dt
def choose_pred(ev,base,flags,mask):
    if not mask:return base
    flag=flags[:,[i for i in range(4) if mask&(1<<i)]].any(axis=1)
    return np.where(flag,ev.raw,base)
def scoped_metrics(ev,p):
    # Disclose narrower physical operation preserving the exact multiset of
    # characters. Capitalization changes and protected acronyms are outside the
    # original task; retain full natural metric separately.
    relevant=[]
    for i,(r,g) in enumerate(zip(ev.raw,ev.gold)):
        if r==g:continue
        ix=[j for j,(a,b0) in enumerate(zip(r,g)) if a!=b0]
        if len(r)==len(g) and len(ix)==2 and ix[1]==ix[0]+1 and r[ix[0]]==g[ix[1]] and r[ix[1]]==g[ix[0]] and not (len(lexical(r))>1 and lexical(r).isupper()):
            relevant.append(i)
    ix=np.asarray(relevant,int)
    return dict(n=len(ix),fixed=int((p[ix]==ev.gold[ix]).sum()) if len(ix) else 0)
def main():
    lm.load();oldswap.train();m=lgb.Booster(model_file=str(P/'model.txt'));bp=json.loads((P/'policies_b.json').read_text())['balanced']['params']
    sets={'syn_val':t.read('syn_val'),'nat_val':t.load_names(['old_nat_val','mobile_val']),'tech_val':t.read('tech_val')}
    vals={k:prepare(ds,m,bp,k)[:3] for k,ds in sets.items()}
    options=[]
    for mask in range(16):
        d={k:metric(ev,choose_pred(ev,base,flags,mask)) for k,(ev,base,flags) in vals.items()}
        options.append((mask,d))
    # Pick safety first within a bounded recall cost: <=1% absolute synthetic
    # loss, <=2% natural val loss; among eligible minimize technical clean changes.
    baseline=options[0][1]
    viable=[q for q in options if q[1]['syn_val']['recall']>=.96 and q[1]['nat_val']['recall']>=baseline['nat_val']['recall']-.04 and q[1]['syn_val']['precision']>=.99]
    for q in options:print('validation flags',q[0],q[1]['syn_val']['recall'],q[1]['nat_val']['recall'],q[1]['tech_val']['control_damage'],flush=True)
    best=min(viable,key=lambda q:(q[1]['tech_val']['control_damage'],-q[1]['syn_val']['recall'],-q[1]['nat_val']['recall']))
    mask=best[0];res={'mask':mask,'flags':['structural','term','short_symbol','local_language'],'validation':best[1],'baseline_validation':baseline,'catalog_terms':len(names)}
    (P/'guard_priority_policy.json').write_text(json.dumps(res,indent=2));print('guard policy',res,flush=True)
    for name in ['tech_final','gh_clean','syn_final','mobile_test','gh_test','med_test','mobile_full_test']:
        rows=t.read(name)
        if not rows:continue
        ev,base,flags,dt=prepare(rows,m,bp,name)
        pred=choose_pred(ev,base,flags,mask)
        res[name]={'baseline':metric(ev,base,full=True),'guard':metric(ev,pred,full=True),'v3safe':ev.evaluate('safe3',full=True),'scoped_guard':scoped_metrics(ev,pred) if name in ['mobile_test','gh_test','med_test','mobile_full_test'] else None}
        print(name,res[name]['baseline']['fixed'],res[name]['baseline']['control_damage'],'guard',res[name]['guard']['fixed'],res[name]['guard']['control_damage'],'scope',res[name]['scoped_guard'],flush=True)
        (P/'guard_priority_metrics.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':main()
