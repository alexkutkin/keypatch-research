import json,time,collections
from eval_real import D,assess
from ruspell import RuSpell
result={}
with RuSpell(min_version='0.5.7',strict_version=True) as sp:
 for f in sorted((D/'corpora').glob('*_test.json')):
  rows=[json.loads(l) for l in f.open()];rows=[r for r in rows if r['source'] and '\x1e' not in r['source'] and '\x1e' not in r['correction']];t=time.monotonic()
  out=sp.fix_batch([r['source'] for r in rows],workers=4,disable_segmentation=True,disable_real_word_context=True)
  r=assess(rows,out);r['seconds']=time.monotonic()-t;result[f.stem]=r;print(f.stem,json.dumps(r,ensure_ascii=False),flush=True)
(D/'ruspell_real.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
