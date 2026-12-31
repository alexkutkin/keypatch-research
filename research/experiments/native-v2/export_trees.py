"""Export locally trained/pinned sklearn tree ensemble to simple numeric TSV.
Never interpret untrusted pickle files. This is an offline research tool."""
import sys,pickle,json,hashlib
from pathlib import Path
import numpy as np
p=Path(sys.argv[1]);out=Path(sys.argv[2])
model=pickle.loads(p.read_bytes())
assert model.n_features_in_==38 and len(model.classes_)==2
assert all(len(p)==1 for p in model._predictors)
bias=float(model._baseline_prediction.item());trees=[]
for pred in model._predictors:
 n=pred[0].nodes
 trees.append([(int(x['feature_idx']),float(x['num_threshold']),int(x['left']),int(x['right']),float(x['value']),int(x['is_leaf']),int(x['missing_go_to_left'])) for x in n])
data=[f'KP_TREE_V1\t38\t{len(trees)}\t{bias:.17g}\t1.75\t0']
for t in trees:
 data.append('tree\t'+str(len(t)))
 for f,h,l,r,v,leaf,ml in t:data.append(f'{f}\t{h:.17g}\t{l}\t{r}\t{v:.17g}\t{leaf}\t{ml}')
out.write_text('\n'.join(data)+'\n')
def evaluate(x):
 y=bias
 for t in trees:
  i=0
  while True:
   f,h,l,r,v,leaf,ml=t[i]
   if leaf:y+=v;break
   i=l if (np.isnan(x[f]) and ml) or (not np.isnan(x[f]) and x[f]<=h) else r
 return y
rng=np.random.default_rng(128);F=rng.normal(size=(500,38))*5
F[::9,3]=np.nan
dec=model.decision_function(F);custom=np.asarray([evaluate(x) for x in F]);err=float(np.max(np.abs(dec-custom)))
assert err<1e-10
print(json.dumps({'feature_count':38,'trees':len(trees),'nodes':sum(map(len,trees)),'bytes':out.stat().st_size,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'verification_rows':len(F),'max_abs_logit_error':err}))
