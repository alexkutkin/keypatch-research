import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import v4_train as t
import v4_lm as lm
import v3_swap as oldswap
P=Path('v4')
lm.load();oldswap.train();m=lgb.Booster(model_file=str(P/'model.txt'));bp=json.loads((P/'policies_b.json').read_text())['balanced']['params']
ds=t.read('tech_val');data=t.build(ds,'tech_dev');ce=t.Eval(*t.choices(data,m))
for idx,(raw,gold,alt,mar,gap,abs,s,mx) in enumerate(ce.ch):
 if alt!=raw and mar>=bp[0] and gap>=bp[1] and abs>=bp[2]:
  did=ce.doc[idx];print(repr(raw),'->',repr(alt),'margin',round(mar,1),'abs',round(abs,1),'from',ds[did]['raw'][:180])
print('baseline',ce.evaluate('model',*bp))
