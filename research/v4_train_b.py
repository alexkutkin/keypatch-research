"""Refinement based on validation-only missing-candidate analysis:
case-preserving swaps and literal-apostrophe segments. Freeze new policies before final test.
"""
import json,time,collections
from pathlib import Path
import numpy as np
import lightgbm as lgb
import v4_train as t
import v4_engine as eb
import v4_engine_a as ea
import v4_lm as lm
import v3_swap as oldswap
P=Path('v4')
def evaldata(rows,name,model,pol,engine):
    t.e=engine
    data=t.build(rows,name)
    ce=t.Eval(*t.choices(data,model))
    out={k:ce.evaluate('model',*r['params'],full=True) for k,r in pol.items()}
    base={k:ce.evaluate(k,full=True) for k in ['safe3','max3']}
    base['oracle']=t.oracle(data)
    return out,base
def main():
    lm.load();oldswap.train();t.e=eb
    train=t.load_names(['syn_train','old_nat_train','mobile_train']);data=t.build(train,'B_train');model=t.train_model(data);del train,data
    # t.train_model saves model.txt, A preserved.
    va=t.build(t.read('syn_val'),'B_syn_val');na=t.build(t.load_names(['old_nat_val','mobile_val']),'B_nat_val')
    ev=t.Eval(*t.choices(va,model));en=t.Eval(*t.choices(na,model));pol=t.choose(ev,en)
    (P/'policies_b.json').write_text(json.dumps(pol,indent=2));print('B frozen',json.dumps(pol),flush=True)
    del va,na,ev,en
    # Evaluate repeated holdout to compare change, plus never evaluated final synthetic set.
    # Also new independent domain and full actually typed mobile rows.
    modela=lgb.Booster(model_file=str(P/'model_a.txt'));pa=json.loads((P/'policies_a.json').read_text())
    res={'policies_b':pol,'tests':{}}
    # Wait until final dataset created by independent deterministic selector.
    for _ in range(120):
        if (P/'syn_final.jsonl').exists() and len((P/'syn_final.jsonl').read_text().splitlines())>=3500:break
        time.sleep(1)
    for name in ['syn_test','syn_final','gh_test','mobile_test','gh_clean','med_test','mobile_full_test']:
        rows=t.read(name)
        if not rows:continue
        regs,base=evaldata(rows,name+'_B',model,pol,eb)
        # A metrics frozen on first test; also evaluate A on new sets.
        ag,ab=evaldata(rows,name+'_A',modela,pa,ea)
        res['tests'][name]={'a':ag,'b':regs,'v3':base,'a_oracle':ab['oracle']}
        print(name,'A balanced',ag['balanced']['recall'],ag['balanced']['precision'],'B balanced',regs['balanced']['recall'],regs['balanced']['precision'],'oracle',base['oracle'],flush=True)
        (P/'metrics_b.json').write_text(json.dumps(res,indent=2))
    # Resident prediction on NEW short inputs as actual per-selection, no batching across inputs.
    t.e=eb;lat=[]
    for d in t.read('syn_final')[:200]:
        start=time.perf_counter();q=t.build([d],'lat');ce=t.Eval(*t.choices(q,model));ce.evaluate('model',*pol['balanced']['params']);lat.append((time.perf_counter()-start)*1000)
    res['latency_ms']=dict(n=len(lat),p50=float(np.percentile(lat,50)),p95=float(np.percentile(lat,95)),p99=float(np.percentile(lat,99)))
    (P/'metrics_b.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':main()
