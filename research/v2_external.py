"""Frozen external evaluation and paired v1 baseline on fresh test.
Run after v2_bench or v2_resume; no training or tuning on the external slices."""
import bz2,json,time
from pathlib import Path
import numpy as np
import lightgbm as lgb
import bench as b
import bert_bench as bert
import v2_bench as v
V=Path(__file__).parent/'v2'
def clean_damage(p,g,lens):
    pos=0;nclean=0;bad=0
    for n in lens:
        chunk=g[pos:pos+n]
        if all(q[2]==q[3] for q in chunk):
            nclean+=1
            if any(p[pos+j]!=q[2] for j,q in enumerate(chunk)):bad+=1
        pos+=n
    return {'clean_sentences':nclean,'changed_clean_sentences':bad}
def main():
    result=json.loads((V/'metrics.json').read_text())
    oldr=json.loads((b.OUT/'metrics.json').read_text())
    oldtrain=[json.loads(l) for l in (b.OUT/'train.jsonl').read_text().splitlines()]
    # v2 context counts exactly original training source IDs.
    ids=set(json.loads((V/'corpus_ids.json').read_text())['train'])
    texts=[]
    for l in ['rus','eng']:
        for line in bz2.open(V/f'{l}.tsv.bz2','rt',encoding='utf8'):
            p=line.rstrip('\n').split('\t',2)
            if len(p)==3 and p[0] in ids:texts.append(p[2])
    print('context texts',len(texts),flush=True)
    v.context_train(texts+[d['clean'] for d in oldtrain])
    v.SYM=v.setup()
    models={n:lgb.Booster(model_file=str(V/f'{n}.txt')) for n in ['boosted','boosted_bert','full_bert'] if n in result['methods']}
    def all_scores(X):
        sc={n:m.predict(X[:,:m.num_feature()]) for n,m in models.items()}
        if 'noisy_channel_ensemble' in result['methods']:
            from v2_linear import features
            F=np.column_stack([features(X),*[sc[n].astype(np.float32) for n in ['boosted','boosted_bert','full_bert'] if n in sc]])
            sc['noisy_channel_ensemble']=F@np.asarray(result['methods']['noisy_channel_ensemble']['weights'],np.float32)
        return sc
    for lang in ['ru','en']:
        ds=[json.loads(l) for l in (V/f'external_{lang}.jsonl').read_text().splitlines()]
        rec=[v.record(d) for d in ds];X,y,g=v.flat_aug(rec)
        oracle=sum(w!=gold and gold in vs for a,z,w,gold,k,vs in g)/sum(w!=gold for a,z,w,gold,k,vs in g)
        result.setdefault('external_oracle',{})[lang]=oracle
        for n,sc in all_scores(X).items():
            for target,conf in result['methods'][n]['policies'].items():
                c=conf['params'];p=v.predict(sc,g,c['margin'],c['gap'],c['guard_known'],X)
                conf[f'external_{lang}']=b.metrics(p,g,rec)
        print('ext',lang,'oracle',oracle,flush=True)
    # Frozen mixed RU/EN and protected-fragment challenge, never used for fit/tuning.
    mixed=json.loads((V/'mixed_challenge.json').read_text())
    ds=[]
    for raw,expected in mixed:
        ws=b.words(raw);ds.append({'input':raw,'raw':ws,'gold':ws,'kind':['clean']*len(ws)})
    rec=[v.record(d) for d in ds];X,y,g=v.flat_aug(rec)
    for n,sc in all_scores(X).items():
        for target,conf in result['methods'][n]['policies'].items():
            c=conf['params'];p=v.predict(sc,g,c['margin'],c['gap'],c['guard_known'],X)
            pos=0;ok=0;bad=0;repaired=0;nc=0;nd=0
            for d, (raw,expected) in zip(ds,mixed):
                spans=list(b.TOKEN.finditer(raw));parts=[];j=0
                for m0,t in zip(spans,p[pos:pos+len(spans)]):
                    parts.extend([raw[j:m0.start()],t]);j=m0.end()
                parts.append(raw[j:]);out=''.join(parts);pos+=len(spans)
                ok+=int(out==expected)
                if raw==expected:nc+=1;bad+=int(out!=raw)
                else:nd+=1;repaired+=int(out==expected)
            conf['mixed_challenge']={'n':len(mixed),'exact':ok,'corrupt_paragraphs':nd,'repaired_paragraphs':repaired,'clean_paragraphs':nc,'changed_clean_paragraphs':bad}
    # Calculate paragraph-level false-change rates on both synthetic slices. Model
    # thresholds remain exactly those previously selected on validation.
    for s in ['oldtest','fresh']:
        f=np.load(V/f'{s}_features.npz');X=f['X'];g=json.loads((V/f'{s}_groups.json').read_text());lens=json.loads((V/f'{s}_lengths.json').read_text())
        for n,sc in all_scores(X).items():
            for target,conf in result['methods'][n]['policies'].items():
                c=conf['params'];p=v.predict(sc,g,c['margin'],c['gap'],c['guard_known'],X);conf[s].update(clean_damage(p,g,lens))
    # Rebuild the original v1 dictionary/context on new examples and reuse original
    # preselected score threshold. Benchmark both methods on identical fresh inputs.
    b.SYM=b.setup();b.UN,b.BI=b.train_context(oldtrain)
    g=json.loads((V/'fresh_groups.json').read_text());lens=json.loads((V/'fresh_lengths.json').read_text())
    pos=0;ds=[]
    for n in lens:
        chunk=g[pos:pos+n]
        ds.append({'raw':[q[2] for q in chunk],'gold':[q[3] for q in chunk],'kind':[q[4] for q in chunk]});pos+=n
    rec=[b.record(d) for d in ds];X,y,g=b.flat(rec)
    bv=bert.calc_bert(rec)
    result['v1_fresh']={}
    for n in ['dict','context','bert']:
        c=oldr['methods'][n];sc=b.raw_scores(X,'dict' if n=='bert' else n)+(c['weight']*bv if n=='bert' else 0)
        p=b.predict(sc,g,c['margin']);mm=b.metrics(p,g,rec);mm.update(clean_damage(p,g,lens));result['v1_fresh'][n]=mm
    (V/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print('external and baseline done',flush=True)
if __name__=='__main__':main()
