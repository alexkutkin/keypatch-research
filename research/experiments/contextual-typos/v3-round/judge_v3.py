"""Constrained choices, all option probabilities; no reference in model prompts."""
import json,sys,os,math,pickle,collections,urllib.request,time,concurrent.futures
from pathlib import Path
import numpy as np
from v2.freeze import PAT,hashkey
ROOT=Path(__file__).parent
stage,tag=sys.argv[1:3]
D=ROOT/('v2' if stage=='dev' else 'manual-v3' if stage=='manual' else 'gera-test' if stage=='gera' else 'v3')
rows={r['id']:r for r in map(json.loads,(D/'frozen_rows.jsonl').open()) if stage!='dev' or r['split']=='dev'}
def load(name):return {(r['id'],r['i']):r for r in map(json.loads,(D/name).open()) if not r.get('done') and r['id'] in rows}
base=load('ensemble_candidates.jsonl');evidence=load('evidence_candidates.jsonl')
rank=pickle.loads((ROOT/'v2/ensemble_ranker.pkl').read_bytes())[0];erank=pickle.loads((ROOT/'v2/evidence_ranker.pkl').read_bytes())[0]
def probabilities(records,model):
 out={}
 for k,r in records.items():out[k]=dict(zip(r['c'],map(float,model.predict_proba(np.asarray(r['features'],dtype=np.float32))[:,1])))
 return out
p1=probabilities(base,rank);p2=probabilities(evidence,erank)
jobs=[]
for k,r in base.items():
 if k not in evidence:continue
 if os.environ.get('KP_FALLBACK_ONLY')=='1':
  if r['features'][0][10] or not any(f[11] and (y==r['s'] or (f[3] and len(y)==len(r['x'])-1)) for y,f in zip(r['c'],r['features'])):continue
 # keep independent candidates, top 3 from each model; max 8.
 cs=[]
 for z in [r['r'],r['s']]+[x for x,f in zip(r['c'],r['features']) if f[3] and len(x)==len(r['x'])-1]+sorted(p2[k],key=p2[k].get,reverse=True)[:4]+sorted(p1[k],key=p1[k].get,reverse=True)[:4]:
  if z and z not in cs and len(cs)<8:cs.append(z)
 cs.sort(key=lambda z:hashkey(r['id']+':'+str(r['i'])+':'+z))
 case=lambda z:z.capitalize() if r['raw'].istitle() else z
 opts=[r['raw']]+[case(z) for z in cs]
 s=rows[r['id']]['source'];a,b=list(PAT.finditer(s))[r['i']].span()
 ctx=s[max(0,a-150):a]+'[['+s[a:b]+']]'+s[b:b+150]
 jobs.append((k,opts,ctx))
SYSTEM='''Исправляй только механические опечатки в выделенном русском слове: пропущенная, лишняя, переставленная или случайно неверная буква. Не редактируй грамматику, смысл, стиль или разговорное выражение. Учитывай предложение целиком: восстанови слово, которое человек хотел напечатать, если один из вариантов явно подходит. Не меняй корректные имена, жаргон и сокращения. Если нет явной опечатки или подходящего варианта, выбери 0. Ответ только цифра.'''
if tag=='qwen4':
 SYSTEM='''Ты проверяешь одно выделенное слово на случайную ошибку при наборе. Сначала по смыслу предложения определи, какое слово автор хотел написать. Сравни предложенные варианты с исходным написанием. Исправляй только одну лишнюю, пропущенную, переставленную или неверную букву. Не исправляй грамматику, разговорную речь, имена и технические термины. Если исходное слово допустимо в этом контексте или неясно, выбирай 0. Ответ только цифра.'''
url='http://127.0.0.1:8734/completion'
def call(job):
 (rid,i),opts,context=job
 prompt='<|im_start|>system\n'+SYSTEM+'<|im_end|>\n<|im_start|>user\nТекст: '+context+'\nВарианты:\n'+'\n'.join(f'{n}. {w}' for n,w in enumerate(opts))+'\nОтвет (цифра):<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
 data={'prompt':prompt,'temperature':0,'n_predict':1,'grammar':'root ::= ['+''.join(str(j) for j in range(len(opts)))+']','n_probs':16,'cache_prompt':True,'stream':False}
 r=json.load(urllib.request.urlopen(urllib.request.Request(url,data=json.dumps(data).encode(),headers={'Content-Type':'application/json'}),timeout=120))
 j=int(r['content'].strip());assert 0<=j<len(opts)
 q=r.get('completion_probabilities',[]);lp={int(k['token']):float(k['logprob']) for k in q[0]['top_logprobs'] if k['token'].isdigit() and 0<=int(k['token'])<len(opts)} if q else {}
 vals=[lp.get(n,-25.) for n in range(len(opts))];z=max(vals);tot=sum(math.exp(v-z) for v in vals)
 return dict(id=rid,i=i,opts=[x.casefold() for x in opts],chosen=j,logp=vals,p=[math.exp(v-z)/tot for v in vals])
path=D/(tag+'_v3_'+stage+'.jsonl')
done={(q['id'],q['i']) for q in map(json.loads,path.open())} if path.exists() else set()
todo=[j for j in jobs if j[0] not in done];print(stage,tag,'rows',len(rows),'groups',len(jobs),'todo',len(todo),flush=True)
start=time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool,path.open('a') as f:
 for n,q in enumerate(pool.map(call,todo),1):
  f.write(json.dumps(q,ensure_ascii=False)+'\n');f.flush()
  if n%25==0 or n==len(todo):print(n,'/',len(todo),'seconds',round(time.monotonic()-start,1),flush=True)
