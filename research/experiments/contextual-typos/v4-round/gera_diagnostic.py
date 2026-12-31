"""Secondary, post-holdout annotation audit.
Do not alter official strict S:TYPO metric or select policies using this diagnostic.
Other annotated single-word edits are counted separately from unsupported edits.
"""
import json,pickle,collections
from fit_cross import *
from metrics_v4 import likely_physical
from v2.freeze import PAT
# GERA M2 whitespace token offsets; map token span to alpha tokens without normalizing source.
blocks=(ROOT/'gera/GERA.test.m2').read_text().strip().split('\n\n')
def annotated(rid):
 i=int(rid.rsplit(':',1)[1]);lines=blocks[i].splitlines();words=lines[0][2:].split();map_token={}
 j=0
 for n,w in enumerate(words):
  z=list(PAT.finditer(w))
  if len(z)==1 and z[0].span()==(0,len(w)):map_token[n]=j
  j+=len(z)
 out=collections.defaultdict(list)
 for l in lines[1:]:
  if not l.startswith('A '):continue
  z=l[2:].split('|||');a,b=map(int,z[0].split())
  if b-a!=1 or a not in map_token or len(z[2].split())!=1:continue
  if kind(words[a].casefold(),z[2].casefold()) not in TYPES:continue
  out[map_token[a],z[2].casefold()].append(z[1])
 return out
out={}
for label in ['selected','physical','balanced']:
 model,best=pickle.loads((ROOT/('cross_policy.pkl' if label=='selected' else 'cross_policy_'+label+'.pkl')).read_bytes());rows,rr=load('gera',best['epoch'],best['large']);F=np.array([r['features'] for r in rr],np.float32)
 if best['model'].endswith('_nocross'):F=np.delete(F,[35,36],axis=1)
 p=model.predict_proba(F)[:,1] if model is not None else np.array([r[best['model']] for r in rr])
 mask=[i for i,r in enumerate(rr) if not best.get('physical_only',False) or likely_physical(r['x'],r['y'])];grp=group([rr[i] for i in mask],np.asarray(p)[mask],best['known_candidate_only'])
 count=collections.Counter()
 for (rid,i),(r,p) in grp.items():
  if p<best['threshold']:continue
  types=annotated(rid).get((i,r['y']),[])
  if 'S:TYPO' in types and r['gold']==r['y']:count['strict_typo_correct']+=1
  elif types:count['other_annotated_'+types[0]]+=1
  else:count['no_matching_single_word_annotation']+=1
 out[label]=dict(count)
 print(label,out[label])
(ROOT/'gera_secondary_diagnostic.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
