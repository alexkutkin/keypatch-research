"""Specific physical repeated-letter verifier. Candidate from rule (unique
known deletion of adjacent duplicated letter), model only decides yes/no.
Evaluate all eligible dev groups, including valid rare words.
"""
import json,sys,os,math,pickle,collections,urllib.request,time,concurrent.futures
from pathlib import Path
from v2.freeze import PAT,hashkey
ROOT=Path(__file__).parent
stage,tag=sys.argv[1:3];D=ROOT/('dev-full' if stage=='dev' else 'manual-v5' if stage=='manual' else 'gera-test' if stage=='gera' else 'v5')
rows={r['id']:r for r in map(json.loads,(D/'frozen_rows.jsonl').open()) if stage!='dev' or r['split']=='dev'}
base=[r for r in map(json.loads,(D/'ensemble_candidates.jsonl').open()) if not r.get('done') and r['id'] in rows]
jobs=[]
for r in base:
 if r['features'][0][10] or not r['raw'].islower():continue
 cand=[y for y,f in zip(r['c'],r['features']) if f[11] and f[3] and len(y)==len(r['x'])-1]
 if len(cand)!=1 or len(cand[0])<3:continue
 y=cand[0];ch=next((r['x'][i] for i in range(len(r['x'])) if r['x'][:i]+r['x'][i+1:]==y),'')
 if ch in 'аеёиоуыэюя' or not ch:continue
 s=rows[r['id']]['source'];a,b=list(PAT.finditer(s))[r['i']].span();ctx=s[max(0,a-150):a]+'[['+s[a:b]+']]'+s[b:b+150];jobs.append((r['id'],r['i'],r['x'],y,ch,ctx))
SYSTEM='''Ты проверяешь только случайное двойное нажатие клавиши при наборе русского текста. Предложенное исправление удаляет одну из двух одинаковых соседних согласных. Проверь, подходит ли исправленное слово в данном предложении и сохраняет ли смысл и стиль. Сохраняй правильные удвоенные согласные, фамилии, намеренные искажения, жаргон и сокращения. Если исходное слово явно содержит случайную лишнюю букву, а предложенное слово подходит, выбери 1. Если исходное написание допустимо или предложенное слово не подходит, выбери 0. Не исправляй остальной текст. Ответ только цифра.'''
url='http://127.0.0.1:8734/completion'
def call(j):
 rid,i,x,y,ch,ctx=j
 prompt='<|im_start|>system\n'+SYSTEM+'<|im_end|>\n<|im_start|>user\nТекст: '+ctx+'\nПредлагается удалить одну повторную букву «'+ch+'»: '+x+' → '+y+'\n0. Оставить '+x+'\n1. Исправить на '+y+'\nОтвет (цифра):<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
 data={'prompt':prompt,'temperature':0,'n_predict':1,'grammar':'root ::= [01]','n_probs':8,'cache_prompt':True,'stream':False}
 r=json.load(urllib.request.urlopen(urllib.request.Request(url,data=json.dumps(data).encode(),headers={'Content-Type':'application/json'}),timeout=120));choice=int(r['content'].strip());q=r.get('completion_probabilities',[]);lp={int(k['token']):float(k['logprob']) for k in q[0]['top_logprobs'] if k['token'] in ('0','1')} if q else {};p=1/(1+math.exp(max(-50,min(50,lp.get(0,-25)-lp.get(1,-25)))))
 return dict(id=rid,i=i,candidate=y,choice=choice,p=p)
path=D/(tag+'_duplicate_'+stage+'.jsonl');done={(r['id'],r['i']) for r in map(json.loads,path.open())} if path.exists() else set();todo=[j for j in jobs if (j[0],j[1]) not in done];print(stage,tag,'eligible',len(jobs),'todo',len(todo),flush=True);start=time.monotonic()
with path.open('a') as f:
 for i,j in enumerate(todo,1):
  f.write(json.dumps(call(j),ensure_ascii=False)+'\n');f.flush()
  if i%10==0 or i==len(todo):print(i,len(todo),round(time.monotonic()-start,1),flush=True)
