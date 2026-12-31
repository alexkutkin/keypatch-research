"""Measure end-to-end correction of the v2 ensemble and v1 external baseline."""
import time,bz2,json
from pathlib import Path
import numpy as np
import lightgbm as lgb
import bench as b
import bert_bench as bert
import v2_bench as v
from v2_linear import features
V=Path(__file__).parent/'v2';r=json.loads((V/'metrics.json').read_text())
trainold=[json.loads(l) for l in (b.OUT/'train.jsonl').read_text().splitlines()]
testold=[json.loads(l) for l in (b.OUT/'test.jsonl').read_text().splitlines()]
ids=set(json.loads((V/'corpus_ids.json').read_text())['train'])
txt=[]
for l in ['rus','eng']:
 for line in bz2.open(V/f'{l}.tsv.bz2','rt',encoding='utf8'):
  p=line.rstrip('\n').split('\t',2)
  if len(p)==3 and p[0] in ids:txt.append(p[2])
v.context_train(txt+[d['clean'] for d in trainold])
v.SYM=v.setup()
models={n:lgb.Booster(model_file=str(V/f'{n}.txt')) for n in ['boosted','boosted_bert','full_bert']}
weights=np.array(r['methods']['noisy_channel_ensemble']['weights'],np.float32)
c=r['methods']['noisy_channel_ensemble']['policies']['balanced']['params']
dur=[]
v.cand.cache_clear()
# Short, independent hotkey requests with resident dictionary and model; 50 actual old test sentences.
for d in testold[:50]:
 t=time.perf_counter();rec=[v.record(d)];X,y,g=v.flat_aug(rec);F=np.column_stack([features(X),*[m.predict(X[:,:m.num_feature()],num_threads=1).astype(np.float32) for m in models.values()]])
 p=v.predict(F@weights,g,c['margin'],c['gap'],c['guard_known'],X);dur.append((time.perf_counter()-t)*1000)
r['v2_latency_ms']={'p50':float(np.percentile(dur,50)),'p95':float(np.percentile(dur,95)),'n':len(dur),'pmax':max(dur)}
# Compare original v1 on frozen external slices, reuse original thresholds.
b.SYM=b.setup();b.UN,b.BI=b.train_context(trainold)
v1=json.loads((b.OUT/'metrics.json').read_text())
for lang in ['ru','en']:
 ds=[json.loads(l) for l in (V/f'external_{lang}.jsonl').read_text().splitlines()]
 rec=[b.record(d) for d in ds];X,y,g=b.flat(rec);bv=bert.calc_bert(rec)
 for n in ['dict','context','bert']:
  c=v1['methods'][n];sc=b.raw_scores(X,'dict' if n=='bert' else n)+(c['weight']*bv if n=='bert' else 0)
  p=b.predict(sc,g,c['margin']);r.setdefault('v1_external',{}).setdefault(n,{})[lang]=b.metrics(p,g,rec)
(V/'metrics.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
print('latency',r['v2_latency_ms'],'v1ext',{n:{l:m['fixed'] for l,m in d.items()} for n,d in r['v1_external'].items()})
