import json,bz2,collections,time
from pathlib import Path
import numpy as np
import lightgbm as lgb
import v4_train as t
import v4_lm as lm
import v4_guard_priority as g
import v3_swap as oldswap
import v3_data as vd
from v3_natural_swap import is_swap
from v4_data import add_controls
import bench as b
P=Path('v4')
def synthetic():
 rows=t.read('syn_final')
 expected=json.loads((P/'extra_ids.json').read_text())['syn_final']
 assert [x['id'] for x in rows]==expected,'final test IDs differ'
 wanted={x['id'].removesuffix('-clean') for x in rows};rids=set()
 for line in bz2.open('v2/rus.tsv.bz2','rt',encoding='utf8'):
  id=line.split('\t',1)[0]
  if id in wanted:rids.add(id)
 return [x for x in rows if x['id'].removesuffix('-clean') in rids],[x for x in rows if x['id'].removesuffix('-clean') not in rids]
def natural():
 seen=set();res={}
 for name,path in [('RUSpellRU','v3/RUSpellRU_test.json'),('MultidomainGold','v3/MultidomainGold_test.json'),('MedSpellchecker','v4/med_ru.json')]:
  r=[]
  for i,line in enumerate(open(path)):
   d=json.loads(line);gold=d['correction'];raw=d['source']
   if gold.casefold() in seen:continue
   ds=[x for x in vd.make(f'{name}:{i}',raw,gold,None) if is_swap(*x['error'])]
   if ds:
    x=ds[0];seen.add(gold.casefold())
    r.append(dict(id=x['id'],raw=x['input'],gold=x['clean'],kind='natural_swap'))
  res[name]=add_controls(r)
 res['GitHubRU']=t.read('gh_test')
 return res
def main():
 ru,en=synthetic();print('synthetic group sizes',len(ru),len(en),flush=True)
 sets={'RU_synthetic':ru,'EN_synthetic':en,**natural()}
 lm.load();oldswap.train();m=lgb.Booster(model_file=str(P/'model.txt'))
 bp=json.loads((P/'policies_b.json').read_text())['balanced']['params'];mask=json.loads((P/'guard_priority_policy.json').read_text())['mask']
 result={}
 for name,rows in sets.items():
  if not rows:continue
  ev,base,flags,dt=g.prepare(rows,m,bp,name)
  pred=g.choose_pred(ev,base,flags,mask)
  r={'guard':g.metric(ev,pred,full=True),'base':g.metric(ev,base,full=True),'v3safe':ev.evaluate('safe3',full=True),'scope':g.scoped_metrics(ev,pred)}
  result[name]=r;print(name,json.dumps(r,ensure_ascii=False),flush=True)
 (P/'ru_slice_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
