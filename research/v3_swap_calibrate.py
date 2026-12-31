import json
from pathlib import Path
import v3_swap as s
from v3_data import load_ru,load_en,make
from v3_natural_swap import is_swap
P=Path('v3')
def main():
 s.train();parts=s.samples()
 # Note: samples() now excludes integrated IDs from earlier run, identical to original swap test.
 syn={k:[(*d,s.patch_candidates(d[1])) for d in ds] for k,ds in parts.items()}
 natural=[]
 for line in (P/'val.jsonl').open():
  d=json.loads(line)
  if d['error'] is not None and not is_swap(*d['error']):continue
  natural.append((d['id'],d['input'],d['clean'],s.patch_candidates(d['input'])))
 # Calibrate on separate validation, require both realistic clean preservation and synthetic precision.
 rows=[]
 for t in [0,.5,1,1.5,2,2.5,3]:
  for g in [0,.25,.5,1]:
   for guard in [False,True]:
    a=s.evaluate(syn['val'],t,g,guard);b=s.evaluate(natural,t,g,guard)
    rows.append((t,g,guard,a,b))
 feasible=[r for r in rows if r[3]['precision_lower']>=.97 and r[3]['control_rate']<=.01 and r[4]['control_rate']<=.01 and r[4]['precision_lower']>=.90]
 best=max(feasible,key=lambda r:r[3]['recall']+.25*r[4]['recall']) if feasible else max(rows,key=lambda r:r[3]['recall']+.25*r[4]['recall']+.25*r[4]['precision_lower']-5*r[4]['control_rate'])
 ids=set(json.loads((P/'natural_swap_extra_metrics.json').read_text())['ids']);extra=[]
 for loader in [load_ru('RUSpellRU_test'),load_ru('MultidomainGold_test'),load_en('test')]:
  for id,src,gold,pr in loader:
   for d in make(id,src,gold,pr):
    if d['id'] not in ids:continue
    extra.extend([(d['id'],d['input'],d['clean'],s.patch_candidates(d['input'])),(d['id']+'-clean',d['clean'],d['clean'],s.patch_candidates(d['clean']))])
 r=dict(params=best[:3],feasible=bool(feasible),syn_val=best[3],nat_val=best[4],syn_test=s.evaluate(syn['test'],*best[:3]),extra_test=s.evaluate(extra,*best[:3]),extra_baseline=s.evaluate(extra,0,0,False))
 (P/'swap_calibrated_metrics.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
if __name__=='__main__':main()
