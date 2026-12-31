"""One fixed natural Russian adjacent-transposition benchmark after freeze."""
import os,sys,json,pickle,hashlib
from pathlib import Path
import numpy as np
from train_native import dump,grouped,Metrics,make_choices
from rank_experiment import choose_scores
from chunk_experiment import ROOT,D,dataset_groups
COR=Path(os.environ['KEYPATCH_RESEARCH_DIR']).resolve();sys.path.insert(0,str(COR));os.chdir(COR)
import v3_data as vd
from v3_natural_swap import is_swap
from v4_data import add_controls
def main():
 assert (ROOT/'experimental_model.pkl').is_file(), 'retrain the frozen policy first'
 policy=json.loads((ROOT/'chunk-results.json').read_text())['selected'];th=policy['threshold'];gp=policy['gap']
 seen=set();rows=[];names=['RUSpellRU','MultidomainGold','MedSpellchecker','GitHubRU']
 for name,path in [('RUSpellRU','v3/RUSpellRU_test.json'),('MultidomainGold','v3/MultidomainGold_test.json'),('MedSpellchecker','v4/med_ru.json')]:
  r=[]
  for i,line in enumerate(open(path)):
   d=json.loads(line);gold=d['correction'];raw=d['source']
   if gold.casefold() in seen:continue
   ds=[x for x in vd.make(f'{name}:{i}',raw,gold,None) if is_swap(*x['error'])]
   if ds:
    x=ds[0];seen.add(gold.casefold())
    r.append(dict(id=x['id'],raw=x['input'],gold=x['clean'],kind='natural_swap'))
  rows.extend(x|{'dataset':name} for x in add_controls(r))
 rows.extend(json.loads(l)|{'dataset':'GitHubRU'} for l in open('v4/gh_test.jsonl'))
 g0=grouped(rows,dump(rows,Path(os.environ['KEYPATCH_BASELINE_CLI']).resolve(),D/'lexicon.tsv'))
 oldtext=(D/'model.tsv').read_text().splitlines();bth,bgp,bias=map(float,oldtext[0].split('\t'));coef=np.asarray([float(x) for x in oldtext[1].split('\t')]);bc=make_choices(g0,coef,bias);bm=Metrics(bc,rows)
 g=dataset_groups(rows,g0);F=np.asarray([q[-1] for group in g for q in group]);model=pickle.loads((ROOT/'experimental_model.pkl').read_bytes());c=choose_scores(g,model.decision_function(F));nm=Metrics(c,rows)
 result={name:{'native':bm.eval(bth,bgp,[name]),'experiment':nm.eval(th,gp,[name])} for name in names}
 result['all']={'native':bm.eval(bth,bgp,names),'experiment':nm.eval(th,gp,names)}
 print(json.dumps(result,ensure_ascii=False))
 (ROOT/'natural_results.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
