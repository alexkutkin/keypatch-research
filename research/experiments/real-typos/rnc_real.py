import json,collections,hashlib,time
from eval_real import D,kind,run,tokens,ru
from ruspell import RuSpell

def main():
 p=D/'corpora/rnc-real.json';raw=json.load(p.open());prior=set()
 for f in (D/'corpora').glob('*_*.json'):
  if f.name not in ['RUSpellRU_train.json','RUSpellRU_test.json','MultidomainGold_train.json','MultidomainGold_test.json','GitHubTypoCorpusRu_test.json','MedSpellchecker_test.json']:continue
  for l in f.open():
   r=json.loads(l)
   for s in (r['source'],r['correction']):prior.add(' '.join(tokens(s)))
 seen=set();rows=[];ids=[]
 for i,(a,b) in enumerate(raw):
  x=' '.join(a);y=' '.join(b);k=(' '.join(tokens(x)),' '.join(tokens(y)))
  if not x or '\x1e' in x or k[0] in prior or k[1] in prior or k in seen:continue
  seen.add(k);rows.append({'source':x,'correction':y,'a':a,'b':b});ids.append(i)
 def assess(outs):
  cl=collections.defaultdict(collections.Counter);tot=collections.Counter()
  for r,out in zip(rows,outs):
   a,b,c=r['a'],r['b'],out.split();tot['rows']+=1
   tot['unaligned_output']+=len(c)!=len(a)
   for i,(x,y) in enumerate(zip(a,b)):
    x=x.casefold();y=y.casefold()
    if not ru.fullmatch(x) or not ru.fullmatch(y):continue
    k=kind(x,y);q=cl[k];q['total']+=1
    if len(c)!=len(a):q['unaligned']+=1;continue
    v=c[i].casefold();q['fixed']+=v==y;q['changed']+=v!=x;q['wrong_change']+=v!=x and v!=y
  return {'totals':tot,'classes':cl}
 native=run(rows,str(D/'keypatch-cli'))
 with RuSpell(min_version='0.5.7',strict_version=True) as sp:rsp=sp.fix_batch([r['source'] for r in rows],workers=4,disable_segmentation=True,disable_real_word_context=True)
 d={'n':len(rows),'original_n':len(raw),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'ids':ids,'native':assess(native),'ruspell':assess(rsp)}
 print(json.dumps({k:v for k,v in d.items() if k!='ids'},ensure_ascii=False));(D/'rnc_metrics.json').write_text(json.dumps(d,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
