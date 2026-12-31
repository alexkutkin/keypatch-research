"""One-shot fresh post-freeze test from previously unused Tatoeba test-partition sentences.
Exclude all old IDs and their normalized hashes. Fixed model and threshold;
no calibration or model changes in this script."""
import os,sys,json,hashlib,random,bz2,collections,re,pickle
from pathlib import Path
import numpy as np
from train_native import dump,grouped,Metrics,make_choices
from rank_experiment import choose_scores
from chunk_experiment import ROOT,D,dataset_groups
COR=Path(os.environ['KEYPATCH_RESEARCH_DIR']).resolve()
sys.path.insert(0,str(COR));os.chdir(COR)
from v4_data import previous_ids,stable,split,corrupt,add_controls
import bench as b
def main():
 assert (ROOT/'experimental_model.pkl').is_file(), 'retrain the frozen policy first'
 policy=json.loads((ROOT/'chunk-results.json').read_text())['selected'];th=policy['threshold'];gp=policy['gap']
 used=previous_ids()
 for p in [COR/'v4/ids.json',COR/'v4/extra_ids.json']:
  for ds in json.loads(p.read_text()).values():used.update(q.removesuffix('-clean') for q in ds)
 # Filter old texts, including duplicates under a new ID.
 oldhash=set()
 for l in ['rus','eng']:
  for line in bz2.open(COR/'v2'/f'{l}.tsv.bz2','rt',encoding='utf8'):
   v=line.rstrip('\n').split('\t',2)
   if len(v)==3 and v[0] in used:oldhash.add(stable(v[2].casefold().strip()))
 rng=random.Random(918273645);selected=[];selhash=set()
 for l in ['rus','eng']:
  a=[];n=0
  for line in bz2.open(COR/'v2'/f'{l}.tsv.bz2','rt',encoding='utf8'):
   v=line.rstrip('\n').split('\t',2)
   if len(v)!=3 or v[0] in used:continue
   id,_,t=v;ws=b.words(t)
   if split(t)!='test' or not 4<=len(ws)<=20 or len(t)>180 or b.lang(t)!=l[:2] or re.search(r'[^A-Za-zА-Яа-яЁё ,.!?;:\'’"«»–—()\-]',t):continue
   h=stable(t.casefold().strip())
   if h in selhash or h in oldhash:continue
   n+=1
   if len(a)<900:a.append((id,t,l[:2]));selhash.add(h)
   else:
    j=rng.randrange(n)
    if j<len(a):selhash.discard(stable(a[j][1].casefold().strip()));a[j]=(id,t,l[:2]);selhash.add(h)
  selected+=a
 rng.shuffle(selected);rows=[]
 for i,(id,t,l) in enumerate(selected):
  q=corrupt(id,t,rng,['swap','layout','both','layoutswap','run'][i%5])
  if q:
   for row in add_controls([q]):rows.append(row|{'dataset':'fresh_'+l,'language':l})
 assert not set(r['id'].removesuffix('-clean') for r in rows)&used
 print('fresh rows',len(rows),'excluded ids',len(used),'excluded corpus hashes',len(oldhash),flush=True)
 # Write IDs only; no raw corpus redistribution.
 (ROOT/'fresh_ids.json').write_text(json.dumps([{'id':r['id'],'kind':r['kind'],'language':r['language']} for r in rows],indent=2))
 baseline=grouped(rows,dump(rows,Path(os.environ['KEYPATCH_BASELINE_CLI']).resolve(),D/'lexicon.tsv'))
 oldtext=(D/'model.tsv').read_text().splitlines();bth,bgp,bias=map(float,oldtext[0].split('\t'));coef=np.asarray([float(x) for x in oldtext[1].split('\t')]);bc=make_choices(baseline,coef,bias);bm=Metrics(bc,rows)
 g=dataset_groups(rows,baseline);F=np.asarray([q[-1] for group in g for q in group]);model=pickle.loads((ROOT/'experimental_model.pkl').read_bytes());c=choose_scores(g,model.decision_function(F));nm=Metrics(c,rows)
 oracle=[]
 for group in g:
  for i,s,e,raw,gold,c0,f in group:
   if raw!=gold and c0==gold:oracle.append((i,s,e,sum(a!=b for a,b in zip(raw,gold)),0,1.0,1000));break
 om=Metrics(oracle,rows)
 keys=['fresh_ru','fresh_en'];result={'selection_seed':918273645,'used_ids_excluded':len(used),'old_text_hashes_excluded':len(oldhash),'rows':len(rows),'frozen_threshold':th,'frozen_gap':gp,'model_sha256':hashlib.sha256((ROOT/'experimental_model.pkl').read_bytes()).hexdigest(),'by_language':{k:{'baseline':bm.eval(bth,bgp,[k]),'experiment':nm.eval(th,gp,[k]),'oracle':om.eval(.5,0,[k])} for k in keys}}
 # Whole-selection exact counts plus class split (no tuning).
 rr=[dict(r,dataset=r['dataset']+'_'+r['kind']) for r in rows]; mm=Metrics(c,rr);bb=Metrics(bc,rr)
 result['ru_by_class']={k:{'experiment':mm.eval(th,gp,[k]),'baseline':bb.eval(bth,bgp,[k])} for k in sorted(set(r['dataset'] for r in rr if r['dataset'].startswith('fresh_ru')))}
 (ROOT/'fresh_results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
 print(json.dumps(result['by_language'],ensure_ascii=False),flush=True)
if __name__=='__main__':main()
