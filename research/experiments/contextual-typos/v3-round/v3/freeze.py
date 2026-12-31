import json,re,hashlib,collections,difflib,sys
from pathlib import Path
D=Path(__file__).parent
PAT=re.compile(r'[^\W\d_]+',re.UNICODE); RU=re.compile(r'^[а-яё]+$',re.I)
def toks(s):return [m.group().casefold() for m in PAT.finditer(s)]
def norm(s):return ' '.join(toks(s))
def hashkey(s):return hashlib.sha256(s.encode()).digest()
def kind(a,b):
 if a==b:return 'same'
 if not RU.fullmatch(a) or not RU.fullmatch(b):return 'other'
 if len(a)==len(b):
  ix=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]
  if len(ix)==1:return 'substitution'
  if len(ix)==2 and ix[1]==ix[0]+1 and a[ix[0]]==b[ix[1]] and a[ix[1]]==b[ix[0]]:return 'swap'
 if len(b)==len(a)+1 and any(b[:i]+b[i+1:]==a for i in range(len(b))):return 'missing'
 if len(a)==len(b)+1 and any(a[:i]+a[i+1:]==b for i in range(len(a))):return 'extra'
 return 'other'
TYPES=['missing','extra','swap','substitution']
def alignment(s,g):
 a=toks(s);b=toks(g);mapping={}
 for op,i,j,k,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
  if op in ('equal','replace') and j-i==l-k:
   for x,y in zip(range(i,j),range(k,l)):mapping[x]=b[y]
 return mapping

def main():
 sets={};alltest=set();sagerows={}
 for f in sorted((D/'corpora').glob('*_test.json')):
  rows=[json.loads(l) for l in f.open()]; sagerows[f.stem]=rows
  for r in rows:alltest.add(norm(r['source']));alltest.add(norm(r['correction']))
 rnc=json.load(open(D/'corpora/rnc-real.json'))
 for a,b in rnc:alltest.add(norm(' '.join(a)));alltest.add(norm(' '.join(b)))
 trainall=[];seen=set()
 for f in sorted((D/'corpora').glob('*_train.json')):
  for i,l in enumerate(f.open()):
   r=json.loads(l);s,g=r['source'],r['correction'];x,y=norm(s),norm(g)
   if not s or len(s)>400 or not x or x in alltest or y in alltest or (x,y) in seen:continue
   seen.add((x,y));r['id']=f'{f.stem}:{i}';r['split']='dev' if int.from_bytes(hashkey(y)[:4],'big')%5==0 else 'train';trainall.append(r)
 for split,n in [('train',1500),('dev',500)]:
  rows=[r for r in trainall if r['split']==split];rows.sort(key=lambda r:hashkey('kp-edits-v1:'+r['id']));sets[split]=rows[:n]
 for name,rows in sagerows.items():
  elig=[r|{'id':f'{name}:{i}','split':name} for i,r in enumerate(rows) if 0<len(r['source'])<=400]
  elig.sort(key=lambda r:hashkey('kp-edits-test-v1:'+r['id']));sets[name]=elig[:200]
 rrows=[];seen=set();sagekeys={norm(r['source']) for rows in sagerows.values() for r in rows}|{norm(r['correction']) for rows in sagerows.values() for r in rows}|{norm(r['source']) for r in trainall}|{norm(r['correction']) for r in trainall}
 for i,(a,b) in enumerate(rnc):
  s,g=' '.join(a),' '.join(b);x,y=norm(s),norm(g)
  if not s or len(s)>400 or not x or x in sagekeys or y in sagekeys or (x,y) in seen:continue
  seen.add((x,y));rrows.append({'source':s,'correction':g,'id':f'RNC:{i}','split':'RNC'})
 rrows.sort(key=lambda r:hashkey('kp-edits-rnc-v1:'+r['id']));sets['RNC']=rrows[:400]
 out=[];manifest={}
 for name,rows in sets.items():
  classes=collections.Counter();n=0
  for r in rows:
   m=alignment(r['source'],r['correction']);a=toks(r['source'])
   for i,y in m.items():classes[kind(a[i],y)]+=1
   n+=len(a);out.append({**r,'split':name})
  manifest[name]={'ids':[r['id'] for r in rows],'words':n,'classes':classes};print(name,len(rows),n,dict(classes),flush=True)
 (D/'frozen_rows.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
 (D/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
