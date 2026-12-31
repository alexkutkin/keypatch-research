import json,time,os,sys,hashlib,collections,random,urllib.request,concurrent.futures,math,pickle
from pathlib import Path
D=Path(__file__).parent
from freeze import PAT,alignment,kind,toks,TYPES,hashkey
import numpy as np,pymorphy3,functools
morph=pymorphy3.MorphAnalyzer()
@functools.lru_cache(maxsize=400000)
def known(x):return morph.word_is_known(x)
rows={r['id']:r for r in map(json.loads,(D/'frozen_rows.jsonl').open())};groups=[r for r in map(json.loads,(D/'ensemble_candidates.jsonl').open()) if not r.get('done')]
model,gate,chosen,explore=pickle.loads((D/'ensemble_ranker.pkl').read_bytes())
SYSTEM='Ты проверяешь одно выделенное слово в контексте. Выбирай только исправление механической опечатки (пропущенная, лишняя, переставленная или случайно неверная буква). Сохраняй разговорные слова, технический жаргон, имена, сокращения, грамматическую форму и смысл. Если слово правильное или выбор неоднозначен, выбери 0, оставить. Не предлагай других вариантов. Ответ — только одна цифра из списка.'
URL='http://127.0.0.1:'+os.environ.get('KP_QWEN_PORT','8734')+'/completion'
TAG=os.environ.get('KP_QWEN_TAG','qwen')
DEV_ONLY=os.environ.get('KP_QWEN_DEV_ONLY','0')=='1'

def options(g):
 f=np.asarray(g['features'],dtype=np.float32);p=model.predict_proba(f)[:,1];order=np.argsort(p);best=g['c'][order[-1]]
 vals=[g['c'][i] for i in order[-4:][::-1]]
 # Preserve independent proposals and repeated-letter deletion candidate.
 for z in [g['r'],g['s']]+[w for w,ft in zip(g['c'],g['features']) if ft[3] and len(w)==len(g['x'])-1 and known(w)]:
  if z and z not in vals and len(vals)<6:vals.append(z)
 vals.sort(key=lambda w:hashkey(g['id']+':'+str(g['i'])+':'+w))
 if g['raw'].istitle():opts=[g['raw']]+[w.capitalize() for w in vals]
 else:opts=[g['raw']]+vals
 return opts,best,float(p[order[-1]])
def call(g):
 s=rows[g['id']]['source'];ms=list(PAT.finditer(s));m=ms[g['i']];a,b=m.span();context=s[max(0,a-120):a]+'[['+s[a:b]+']]'+s[b:b+120]
 opts,best,p=options(g)
 prompt='<|im_start|>system\n'+SYSTEM+'<|im_end|>\n<|im_start|>user\nКонтекст: '+context+'\nВарианты:\n'+'\n'.join(f'{i}. {w}' for i,w in enumerate(opts))+'\nОтвет (цифра):<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
 data={'prompt':prompt,'temperature':0,'n_predict':1,'grammar':'root ::= ['+''.join(str(i) for i in range(len(opts)))+']','n_probs':12,'cache_prompt':True,'stream':False};r=json.load(urllib.request.urlopen(urllib.request.Request(URL,data=json.dumps(data).encode(),headers={'Content-Type':'application/json'}),timeout=60))
 i=int(r['content'].strip());assert 0<=i<len(opts);q=r.get('completion_probabilities',[]);lp={int(k['token']):float(k['logprob']) for k in q[0]['top_logprobs'] if k['token'].isdigit() and 0<=int(k['token'])<len(opts)} if q else {}
 lpi=lp.get(i,-20.);mx=max(lp.get(j,-20.) for j in range(len(opts)) if j!=i);z=sum(math.exp(lp.get(j,-20.)) for j in range(len(opts)))
 return dict(id=g['id'],split=g['split'],i=g['i'],x=g['x'],gold=g['gold'],best=best,p=p,opts=[x.casefold() for x in opts],selected=opts[i].casefold(),choice=i,prob=math.exp(lpi)/max(1e-10,z),margin=lpi-mx,vs_keep=lpi-lp.get(0,-20.),agree=opts[i].casefold()==best)

# Choose complete rows, not selectively known-error groups. All candidate groups in these rows are checked.
by=collections.defaultdict(list)
for r in rows.values():
 if r['split']=='train' or (DEV_ONLY and r['split']!='dev'):continue
 by[r['split'],r.get('domain_group','unknown')].append(r)
selected={}
for (split,domain),rr in by.items():
 rr.sort(key=lambda r:hashkey('qwen-judge-v1:'+r['id']));cap=(35 if DEV_ONLY else 65) if split=='dev' else 100
 for r in rr[:cap]:selected[r['id']]=r
jobs=[g for g in groups if g['id'] in selected];jobs.sort(key=lambda g:(g['split'],g['id'],g['i']))
fpath=D/(TAG+'_predictions.jsonl');done={}
if fpath.exists():done={(q['id'],q['i']):q for q in map(json.loads,fpath.open())}
todo=[g for g in jobs if (g['id'],g['i']) not in done];print('rows',collections.Counter(r['split'] for r in selected.values()),'groups',len(jobs),'todo',len(todo),flush=True)
st=time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool,fpath.open('a') as f:
 for n,q in enumerate(pool.map(call,todo),1):
  done[q['id'],q['i']]=q;f.write(json.dumps(q,ensure_ascii=False)+'\n');f.flush()
  if n%25==0 or n==len(todo):print('qwen',n,'/',len(todo),'seconds',round(time.monotonic()-st,1),flush=True)
# Select threshold from dev only; report heldout proportions including no-proposal words.
counts=collections.defaultdict(collections.Counter)
for r in selected.values():
 for i,y in alignment(r['source'],r['correction']).items():
  x=toks(r['source'])[i];k=kind(x,y);counts[r['split']][k]+=1
  if k in TYPES and not known(x):counts[r['split']]['oov_'+k]+=1

def metric(split,t,g,agree,pt):
 out=collections.Counter();by=collections.defaultdict(collections.Counter)
 for q in done.values():
  if q['split']!=split or q['id'] not in selected:continue
  k=kind(q['x'],q['gold']);out['candidate_oracle']+=q['gold']!=q['x'] and q['gold'] in q['opts'] and k in TYPES
  if q['choice']==0 or q['prob']<t or q['margin']<g or (agree and not q['agree']) or (q['p']<pt):continue
  out['changes']+=1;by[k]['changed']+=1
  if q['selected']==q['gold'] and q['x']!=q['gold']:out['correct']+=1;by[k]['fixed']+=1;out['oov_fixed']+=not known(q['x']) and k in TYPES
  else:out['wrong']+=1;by[k]['wrong']+=1;out['clean_damage']+=k=='same'
 c=counts[split];den=sum(c[k] for k in TYPES);oov=sum(c['oov_'+k] for k in TYPES);mech=sum(by[k]['fixed'] for k in TYPES)
 return dict(prob=t,margin=g,agree=agree,rank_threshold=pt,changes=out['changes'],correct=out['correct'],wrong=out['wrong'],precision=out['correct']/max(1,out['changes']),clean_damage=out['clean_damage'],clean_total=c['same'],mechanical_fixed=mech,mechanical_total=den,recall=mech/max(1,den),oov_fixed=out['oov_fixed'],oov_total=oov,oov_recall=out['oov_fixed']/max(1,oov),candidate_oracle=out['candidate_oracle'],by=by)
pol=[metric('dev',t,g,a,p) for t in (0.,.35,.45,.55,.65,.75,.85,.9) for g in (0.,.3,.7,1.2,2.) for a in (False,True) for p in (0.,.3,.6)]
qual=[q for q in pol if q['precision']>=.95 and q['correct']>=20 and q['clean_damage']<=.002*q['clean_total']]
chosen=max(qual,key=lambda q:(q['mechanical_fixed'],-q['wrong'])) if qual else max([q for q in pol if q['correct']>=10],key=lambda q:(q['precision'],q['mechanical_fixed']))
print('QWEN DEV GATE',bool(qual),json.dumps(chosen,ensure_ascii=False),flush=True)
raw=metric('dev',0.,-50.,False,0.);print('QWEN RAW DEV',json.dumps(raw,ensure_ascii=False),flush=True)
opts=[chosen['prob'],chosen['margin'],chosen['agree'],chosen['rank_threshold']];result={'dev_gate_met':bool(qual),'dev':chosen,'dev_raw':raw,'test':{}}
for split in sorted(set(r['split'] for r in selected.values())-{'dev'}):
 q=metric(split,*opts);r=metric(split,0.,-50.,False,0.);result['test'][split]={'safe':q,'raw':r};print(split,'safe',json.dumps(q,ensure_ascii=False),'raw',json.dumps(r,ensure_ascii=False),flush=True)
result['row_ids']=sorted(selected);(D/(TAG+'_results.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2))
