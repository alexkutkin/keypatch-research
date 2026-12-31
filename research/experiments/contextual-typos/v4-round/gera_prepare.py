"""GERA native-speaker school essays, S:TYPO labels only.
Research only: public author-provided corpus, no explicit redistribution licence.
No original sentences committed. Keep official partitions; preserve all other
annotations (orthography, syntax, punctuation) exactly in the target.
"""
from pathlib import Path
import collections,json,hashlib
from v2.freeze import kind,toks,alignment,TYPES,norm
ROOT=Path(__file__).parent
def read(file):
 for i,block in enumerate(file.read_text().strip().split('\n\n')):
  lines=block.splitlines()
  if not lines or not lines[0].startswith('S '):continue
  words=lines[0][2:].split();edits=[]
  for l in lines[1:]:
   if not l.startswith('A '):continue
   z=l[2:].split('|||');a,b=map(int,z[0].split())
   if z[1]!='S:TYPO' or z[3]!='REQUIRED' or b-a!=1 or len(z[2].split())!=1:continue
   if kind(words[a].casefold(),z[2].casefold()) not in TYPES:continue
   edits.append((a,b,z[2]))
  c=words[:]
  for a,b,y in sorted(edits,reverse=True):c[a:b]=[y]
  yield dict(id=file.stem+':'+str(i),source=' '.join(words),correction=' '.join(c),domain_group='GERA',split=file.stem.split('.')[1],annotated_typo=len(edits))
def main():
 allrows=[]
 old=[]
 for p in (ROOT/'frozen_rows.jsonl',ROOT/'v2/frozen_rows.jsonl',ROOT/'v3/frozen_rows.jsonl'):
  old.extend(map(json.loads,p.open()))
 keys={norm(r['source']) for r in old}|{norm(r['correction']) for r in old}
 seen=set()
 for f in sorted((ROOT/'gera').glob('*.m2')):
  rr=[]
  for r in read(f):
   x,y=norm(r['source']),norm(r['correction'])
   if not x or x in keys or y in keys or x in seen or len(r['source'])>400:continue
   rr.append(r);seen.add(x)
  # This is an independent official partition; no selective test rows.
  print(f.name,'rows',len(rr),'annotated one-edit',sum(r['annotated_typo'] for r in rr),'rows with typos',sum(r['annotated_typo']>0 for r in rr),flush=True)
  allrows.extend(rr)
 p=ROOT/'gera/typo_only_rows.jsonl';p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in allrows))
 (ROOT/'gera/typo_only_manifest.json').write_text(json.dumps({s:{'ids':[r['id'] for r in allrows if r['split']==s],'rows':sum(r['split']==s for r in allrows),'annotated_one_edit':sum(r['annotated_typo'] for r in allrows if r['split']==s)} for s in ('train','dev','test')},indent=2))
if __name__=='__main__':main()
