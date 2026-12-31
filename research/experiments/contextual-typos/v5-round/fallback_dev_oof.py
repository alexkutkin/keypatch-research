"""Secondary development diagnostic: group-out-of-fold predictions for the V4
primary model, with the inherited threshold and frozen fallback condition.
Never used to change the V5 policy."""
import json, numpy as np
from sklearn.model_selection import GroupKFold
from fallback_v5 import ROOT,load,mat,group,metrics,models,likely_physical,eligibility,summary,POLICY,EPOCH
rows,rr=load('dev',EPOCH,True);F,Y,G=mat(rows,rr)
p=np.empty(len(Y))
for tr,va in GroupKFold(n_splits=5).split(F,Y,G):
 m=models()[POLICY['model']]();m.fit(F[tr],Y[tr]);p[va]=m.predict_proba(F[va])[:,1]
mask=[i for i,r in enumerate(rr) if likely_physical(r['x'],r['y'])]
grp=group([rr[i] for i in mask],p[mask],POLICY['known_candidate_only'])
base={k:(r,1.) for k,(r,v) in grp.items() if v>=POLICY['threshold']}
elig=eligibility('dev',rows,base);f=json.load(open(ROOT/'fallback_v5_dev.json'))['dev_selected']
out=summary('dev-oof',rows,base,elig,f['threshold'],f['rare_only'])
(ROOT/'fallback_dev_oof.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print({k:out[k] for k in ['rare_only','eligible_abstentions','additional_changes','additional_correct','additional_wrong']},'primary',out['primary'].get('correct'),out['primary'].get('changes'),'fallback',out['fallback'].get('correct'),out['fallback'].get('changes'))
