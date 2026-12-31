import os,json,glob,re,subprocess,collections,difflib,hashlib,time
from pathlib import Path
D=Path(os.environ.get('KEYPATCH_REAL_DIR',Path(__file__).parent/'.local')).resolve(); pattern=re.compile(r'[^\W\d_]+',re.UNICODE); ru=re.compile(r'[а-яё]+$',re.I)
def tokens(s):return [x.casefold() for x in pattern.findall(s)]
def kind(a,b):
 if a==b:return 'same'
 if not ru.fullmatch(a) or not ru.fullmatch(b):return 'other'
 if len(a)==len(b):
  ix=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]
  if len(ix)==1:return 'substitution'
  if len(ix)==2 and ix[1]==ix[0]+1 and a[ix[0]]==b[ix[1]] and a[ix[1]]==b[ix[0]]:return 'swap'
 if len(b)==len(a)+1 and any(b[:i]+b[i+1:]==a for i in range(len(b))):return 'missing'
 if len(a)==len(b)+1 and any(a[:i]+a[i+1:]==b for i in range(len(a))):return 'extra'
 return 'other'
def run(rows,exe):
 result=[];chunk=[];n=0;t=time.monotonic()
 def flush():
  raw='\x1e'.join(chunk);p=subprocess.run([exe,'--batch',str(D/'data/lexicon.tsv')],input=raw.encode(),capture_output=True,check=True,timeout=60)
  out=p.stdout.decode().split('\x1e');assert len(out)==len(chunk),(len(out),len(chunk));result.extend(out)
 for r in rows:
  s=r['source'];k=len(s.encode())+1
  if n+k>700000:flush();chunk=[];n=0
  chunk.append(s);n+=k
 if chunk:flush()
 print('run seconds',round(time.monotonic()-t,2),flush=True);return result

def assess(rows,outputs):
 totals=collections.Counter();counts=collections.defaultdict(collections.Counter)
 for r,out in zip(rows,outputs):
  s,g=r['source'],r['correction'];ss,gg,oo=map(tokens,(s,g,out));totals['rows']+=1
  totals['raw_exact']+=out==g;totals['word_exact']+=oo==gg
  if s==g:totals['unchanged_rows']+=1;totals['unchanged_rows_damaged']+=out!=s
  # Only evaluate unambiguous equal-token alignment; avoid sentence splits, word boundary changes.
  if len(ss)!=len(gg):totals['skip_token_count']+=1;continue
  totals['aligned_rows']+=1
  if len(ss)!=len(oo):totals['output_count_mismatch']+=1
  # Source->reference equal-token length is not enough if insert/delete pairs cancel.
  # Only equal-length contiguous replacements found by SequenceMatcher qualify.
  for op,a,b,c,d in difflib.SequenceMatcher(None,ss,gg,autojunk=False).get_opcodes():
   if op=='equal':
    if len(oo)==len(ss):
     for i in range(a,b):
      if not ru.fullmatch(ss[i]):continue
      totals['clean_words']+=1;totals['clean_words_damaged']+=oo[i]!=ss[i]
    continue
   if op!='replace' or b-a!=d-c:totals['skip_unaligned_blocks']+=1;continue
   for i,j in zip(range(a,b),range(c,d)):
    x,y=ss[i],gg[j];k=kind(x,y);q=counts[k];q['total']+=1
    if len(oo)==len(ss):
     q['fixed']+=oo[i]==y;q['changed']+=oo[i]!=x;q['wrong_change']+=oo[i]!=x and oo[i]!=y
    else:q['output_count_mismatch']+=1
 return dict(totals=totals,classes=counts)
if __name__=='__main__':
 allrows={};full={}
 for f in sorted((D/'corpora').glob('*_test.json')):
  rows=[json.loads(l) for l in f.open()];rows=[r for r in rows if r['source'] and '\x1e' not in r['source'] and '\x1e' not in r['correction']];print(f.name,len(rows),flush=True)
  out=run(rows,str(D/'keypatch-cli'));r=assess(rows,out);r['sha256']=hashlib.sha256(f.read_bytes()).hexdigest();full[f.stem]=r
  print(json.dumps(r,ensure_ascii=False),flush=True);allrows[f.stem]=(rows,out)
 (D/'baseline_real.json').write_text(json.dumps(full,indent=2,ensure_ascii=False))
