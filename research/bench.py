import os,sys,random,re,time,json,math,collections,statistics,platform,csv
from functools import lru_cache
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from symspellpy import SymSpell,Verbosity
from wordfreq import top_n_list,zipf_frequency
from pathlib import Path
ROOT=Path(__file__).parent
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
RANDOM_SEED=20261231
# Fixed, author-created templates; template IDs disjoint across splits.
TEMPLATES = {
'train':[
'Я хочу проверить {ruobj} перед выпуском новой версии.',
'Давай запустим проверку и посмотрим на результат.',
'Нам нужно исправить ошибку в {tech} сегодня утром.',
'Пожалуйста, сохрани файл и не меняй остальные настройки.',
'У меня есть вопрос про {tech} и его ограничения.',
'После обновления приложение начало медленно работать.',
'Мы обсудили задачу и решили перенести встречу.',
'Сначала проверь данные, потом отправь отчёт.',
'Вчера я скачал новую модель для локального запуска.',
'На выходных хочу немного отдохнуть и поиграть.',
'Проверь, пожалуйста, почему у меня не работает {tech}.',
'Мне нужно сравнить результаты двух подходов.',
'Я думаю, что это можно сделать гораздо проще.',
'Сейчас попробую открыть документ и найти нужный раздел.',
'Пусть {tech} остаётся без изменений до конца месяца.',
'Не забудь добавить тест на повторный запрос.',
'Блин, опять забыл переключить раскладку.',
'Сделаем это позже, когда появится свободное время.',
'Мы можем использовать {tech}, но нужен хороший пример.',
'Вот здесь почему-то появляется неправильное значение.',
'Please check the {enobj} before we publish the new version.',
'I want to update the {tech} configuration today.',
'We should fix this problem before the next release.',
'Could you explain how this function works?',
'The client needs another report by tomorrow morning.',
'Save the file and keep the original text unchanged.',
'I am trying to run a small model on my computer.',
'The tests failed after the latest update.',
'Do not rewrite the sentence, just fix the mistake.',
'Let us compare the two approaches on the same input.',
'We can use {tech} for this part of the project.',
'I forgot to switch the keyboard layout again.',
'The message includes a link to the original document.',
'I need to find the source of this error.',
'Keep the formatting and preserve the technical terms.',
'Я открыл {tech} и пытаюсь проверить {enobj}.',
'Сегодня надо сделать review перед release.',
'В новом API нужен нормальный error handling.',
'Покажи пример, где {tech} реально помогает.',
'Можно сделать на Python, а интерфейс на React.',
'В этом commit исправили проблему с cache.',
'Проверь pull request, там осталось несколько ошибок.',
'Мы используем GitHub, но задачи лежат в Jira.',
'This {tech} example is ready, можно проверить.',
'Нужно сохранить {name} и не менять исходную строку.'
],
'val':[
'Почему {tech} снова выдаёт ошибку при открытии файла?',
'Проверь итоговую таблицу и напиши, что получилось.',
'Мне нравится этот вариант, но есть один недостаток.',
'Завтра попробуем проверить {ruobj} на другой машине.',
'Хотелось бы оставить стиль сообщения таким же.',
'Не меняй название {name}, это важная часть текста.',
'Включи локальный запуск и проверь потребление памяти.',
'I need the original {enobj} for the comparison.',
'Please keep {name} unchanged in the output.',
'The new release seems faster than the previous one.',
'Can we reproduce the error with a smaller test?',
'The result should contain the same words and punctuation.',
'У нас есть {tech}, осталось проверить production build.',
'Давай сравним latency и точность на своих данных.',
'В README надо указать, как повторить запуск.',
'Сделал новый branch, дальше надо написать тесты.'
],
'test':[
'Мне кажется, что {ruobj} стоит проверить отдельно от остальных.',
'Если получится, покажи результаты в виде небольшой таблицы.',
'Уже несколько раз замечаю, что переставляю буквы местами.',
'Отправь мне исходный текст, ничего больше не добавляй.',
'Пока не понимаю, откуда взялась такая разница.',
'Я собираюсь купить подарок и хочу узнать цену.',
'Можно ли здесь обойтись без дополнительной зависимости?',
'Данные обновились, но график всё ещё показывает старые числа.',
'Мне бы хотелось, чтобы программа работала без интернета.',
'Сколько времени занимает обработка длинного сообщения?',
'Никогда не исправляй название {name}, даже если оно редкое.',
'Это не новая функция, а небольшое изменение поведения.',
'Как думаешь, {tech} можно использовать в этом проекте?',
'Я забыл, как правильно называется эта библиотека.',
'Сначала сравним входные данные с ожидаемым результатом.',
'Я не хочу, чтобы программа перефразировала моё сообщение.',
'Скорее всего, ошибка произошла при повторной загрузке.',
'После работы хочется послушать музыку или посмотреть фильм.',
'We need a reliable way to recover the original message.',
'Could this issue be caused by an unexpected network response?',
'The {enobj} looks different after the last deployment.',
'I would rather keep the original wording, even if it is informal.',
'Make sure the result does not contain any extra information.',
'The new application should work without internet access.',
'Before changing anything, check whether the input is valid.',
'We can investigate the problem using a separate test environment.',
'This is a simple example, not a complete production system.',
'I noticed that some letters were typed in the wrong order.',
'Keep {name} exactly as written, including the capitalization.',
'We still need to evaluate the performance of {tech}.',
'У меня {tech} работает, но иногда ломается autocomplete.',
'В pull request нужно оставить комментарий про race condition.',
'Сравни {tech} и обычный словарь, а потом покажи benchmark.',
'Можно ли быстро проверить JSON без изменения содержимого?',
'Я вчера смотрел gameplay, там неплохой build на {name}.',
'Похоже, этот backend не умеет нормально обрабатывать timeout.',
'The {tech} integration looks good, но надо проверить тесты.',
'Я запустил {tech}, а потом увидел странный error message.',
'В {name} хочу добавить локальный spell checker.',
'Мы не трогаем git history, только исправляем текст.'
]}
SLOTS={
'ruobj':['систему','документ','программу','реализацию','настройку','таблицу','функцию','структуру','модель','библиотеку','выгрузку','спецификацию','инструкцию','страницу','отчёт','сборку','выборку','подборку'],
'enobj':['document','report','configuration','application','function','implementation','interface','database','response','repository','screenshot','spreadsheet','dataset','benchmark','workflow','release'],
'tech':['API','React','Python','TypeScript','GitHub','Docker','PostgreSQL','Windows','JavaScript','Node.js','LLM','RAG','MCP','VSCode','Ollama','JSON','Rust','Redis'],
'name':['ASMR','PasteHatch','NovaDrift','FinAnalytics','OpenClaw','Herdr','Qwen','RimWorld','TLA','Prometheus','XGBoost']
}
# Held-out proper names entirely excluded from custom allowlist / training corpus.
TEST_NAMES=['Jotai','TanStack','PGlite','SvelteKit','CodeMirror','Zustand','Kysely','NixOS','Sops','Bun','Vercel','eBPF','Hono','Zod','tRPC','WebGPU']
TRAIN_NAMES=set(SLOTS['name']+SLOTS['tech']+['review','release','production','build','commit','cache','pull','request','error','handling','branch','README','Python','React'])
EN='qwertyuiop[]asdfghjkl;\'zxcvbnm,.`'
RU='йцукенгшщзхъфывапролджэячсмитьбюё'
assert len(EN)==len(RU)
ENC=dict(zip(EN,RU)); RUC=dict(zip(RU,EN))
E2R=str.maketrans(EN+EN.upper(),RU+RU.upper())
R2E=str.maketrans(RU+RU.upper(),EN+EN.upper())
TOKEN=re.compile(r'[A-Za-zА-Яа-яЁё]+(?:[A-Za-zА-Яа-яЁё0-9._-]*[A-Za-zА-Яа-яЁё0-9])?')
def lang(w):
    a=bool(re.search('[a-zA-Z]',w)); b=bool(re.search('[а-яА-ЯёЁ]',w))
    return 'en' if a and not b else 'ru' if b and not a else 'mix'
def words(s): return TOKEN.findall(s)
def protected(w):
    return w in TRAIN_NAMES or (len(w)>1 and w.isupper()) or bool(re.search(r'[0-9_.-]|[a-zа-яё][A-ZА-ЯЁ]',w)) or lang(w)=='mix'
def flip(w):
    l=lang(w)
    return w.translate(E2R if l=='en' else R2E) if l!='mix' else w
def render(t,rng,split):
    slots=dict(SLOTS)
    if split=='test': slots['name']=TEST_NAMES
    return t.format(**{k:rng.choice(v) for k,v in slots.items()})
def corrupt(w,typ,rng):
    # For the main layout benchmark restrict wrong-layout outputs to letters.
    # Collisions with punctuation are covered by separately reported challenge cases.
    alphabet=EN if lang(w)=='en' else RU
    if typ in ['layout','layout_typo']:
        v=flip(w)
        if not v.isalpha() or lang(v)==lang(w) or v==w:return None
        if typ=='layout':return v
        v=corrupt(v,'transpose',rng)
        return v
    if typ=='transpose':
        inds=[i for i in range(len(w)-1) if w[i].lower()!=w[i+1].lower()]
        if not inds:return None
        i=rng.choice(inds);return w[:i]+w[i+1]+w[i]+w[i+2:]
    i=rng.randrange(len(w))
    if typ=='delete':return w[:i]+w[i+1:]
    if typ=='insert':return w[:i]+rng.choice([x for x in alphabet if x.isalpha()])+w[i:]
    if typ=='replace':
        c=w[i].lower(); pos=alphabet.find(c)
        choices=[a for a in alphabet[max(0,pos-1):pos+2] if a!=c and a.isalpha()] if pos>=0 else []
        if not choices: choices=[x for x in alphabet if x.isalpha() and x!=c]
        return w[:i]+rng.choice(choices)+w[i+1:]
def make_data(split,n,seed):
    rng=random.Random(seed); out=[]; seen=set()
    # Many templates have no variables; use natural prefixes/suffixes to diversify.
    pre=['','Слушай, ','Кстати, ','Думаю, ','Извини, ','Ну, ','Если честно, ','А ещё: ']
    enpre=['','Hey, ','Actually, ','By the way, ','For now, ','I think: ','Well, ','Quick question: ']
    posts=['',' Спасибо.',' Это важно.',' Пока всё.',' Что скажешь?',' Можно так?',' Как думаешь?',' Серьёзно.',' Без спешки.',' И всё.',' Только сегодня.',' Ничего больше.']
    enposts=['',' Thanks.',' That matters.',' For now.',' What do you think?',' Is that possible?',' No rush.',' Please.',' Nothing else.',' Just today.',' Maybe tomorrow.',' Let me know.']
    while len(out)<n:
        t=rng.choice(TEMPLATES[split]); base=render(t,rng,split)
        p,s=(pre,posts) if lang(base.split()[0])=='ru' else (enpre,enposts)
        clean=rng.choice(p)+base+rng.choice(s)
        # Unique clean strings per split, independent templates.
        if clean in seen:continue
        seen.add(clean)
        ws=words(clean); ms=list(TOKEN.finditer(clean))
        raw=ws.copy(); kinds=['clean']*len(ws)
        typ=rng.choices(['clean','transpose','delete','insert','replace','layout','layout_typo'],[36,14,10,9,10,15,6])[0]
        if typ!='clean':
            cnt=2 if rng.random()<.20 else 1
            ix=list(range(len(ws)));rng.shuffle(ix)
            for i in ix:
                if len(ws[i])<4 or protected(ws[i]) or not ws[i].isalpha():continue
                v=corrupt(ws[i],typ,rng)
                if v and v!=ws[i] and TOKEN.fullmatch(v):
                    raw[i]=v;kinds[i]=typ;cnt-=1
                    if cnt==0:break
        chunks=[];p0=0
        for m,v in zip(ms,raw):chunks.extend([clean[p0:m.start()],v]);p0=m.end()
        chunks.append(clean[p0:])
        out.append({'split':split,'clean':clean,'input':''.join(chunks),'gold':ws,'raw':raw,'kind':kinds})
    return out

@lru_cache(maxsize=400000)
def freq(w,l):
    if l not in ('en','ru'):return 0.
    return zipf_frequency(w,l)
def known(w):
    return freq(w.lower(),lang(w))>=2.0
def matchcase(v,w):
    if w.istitle():return v.capitalize()
    if w.isupper():return v.upper()
    return v
def setup():
    s=SymSpell(max_dictionary_edit_distance=1,prefix_length=7)
    for l in ['ru','en']:
        for w in top_n_list(l,100000):
            if w.isalpha() and lang(w)==l and len(w)>1:
                f=freq(w,l)
                s.create_dictionary_entry(w, max(1,int(10**f)))
    # Include deliberately limited domain vocabulary from training list only.
    for w in TRAIN_NAMES:
        if w.isalpha():s.create_dictionary_entry(w.lower(),10000)
    return s
SYM=None
@lru_cache(maxsize=200000)
def candidates(w):
    if protected(w) or len(w)<3:return [(w,0,0)]
    orig=w.lower(); result={w:(0,0)}
    for layout,base in [(0,w),(1,flip(w))]:
        l=lang(base)
        if not base.isalpha() or l=='mix':continue
        if layout and (known(base) or base.lower() in SYM.words):
            result.setdefault(matchcase(base.lower(),w),(layout,0))
        for sug in SYM.lookup(base.lower(), Verbosity.ALL,max_edit_distance=1)[:18]:
            if lang(sug.term)!=l:continue
            val=matchcase(sug.term,w)
            result.setdefault(val,(layout,sug.distance))
    return [(v,*k) for v,k in result.items()]
def train_context(data):
    un=collections.Counter();bi=collections.Counter()
    for d in data:
        w=['<s>']+[x.lower() for x in d['gold']]+['</s>']
        un.update(w);bi.update(zip(w,w[1:]))
    return un,bi
UN,BI=None,None
def context_score(left,v,right):
    # Smoothed conditional count feature, not a calibrated probability.
    left=left.lower();v=v.lower();right=right.lower()
    return math.log1p(BI[(left,v)])+math.log1p(BI[(v,right)])-.25*math.log1p(UN[v])
def record(d):
    x=d['raw'];gold=d['gold'];out=[]
    for i,w in enumerate(x):
        left=x[i-1] if i>0 else '<s>';right=x[i+1] if i+1<len(x) else '</s>'
        l=lang(w);fc=freq(w.lower(),l)
        cs=candidates(w)
        rows=[]
        for v,lay,ed in cs:
            lv=lang(v);fv=freq(v.lower(),lv)
            ctx=context_score(left,v,right)
            rawctx=context_score(left,w,right)
            agree=sum(lang(z)==lv for z in [left,right] if z not in ['<s>','</s>'])
            vals=[float(v==w),lay,ed,fv,fc,fv-fc,len(w),len(v)-len(w),agree,ctx,rawctx,ctx-rawctx,float(lv=='ru'),float(l=='ru'),float(w.istitle()),float(v.lower() in SYM.words),float(w.lower() in SYM.words),float(w.lower() in UN),float(v.lower() in UN)]
            rows.append((v,vals))
        out.append((w,gold[i],d['kind'][i],rows))
    return out

def flat(records):
    X=[]; y=[]; groups=[]
    for d in records:
        for w,g,k,rows in d:
            st=len(X)
            for v,f in rows:X.append(f);y.append(int(v==g))
            groups.append((st,len(X),w,g,k,[v for v,f in rows]))
    return np.array(X,np.float32),np.array(y),groups

def raw_scores(X,method):
    identical,lay,ed,f,fc,df,length,delta,agree,ctx,rawctx,dctx=X[:,:12].T
    # Deliberately transparent score, frequency is from corpus, context from train only.
    # An original word gets a modest preservation prior; a layout change costs less than an arbitrary typo.
    score=f+identical*1.1-lay*1.25-ed*1.65
    if method=='context':score+=.48*ctx+.32*agree
    return score

def predict(scores,groups,margin):
    pred=[]
    for a,b,w,g,k,vs in groups:
        ss=scores[a:b]; i=int(np.argmax(ss))
        # Original always first. Refuse uncertain replacements.
        pred.append(vs[i] if i!=0 and ss[i]-ss[0]>=margin else w)
    return pred

def metrics(pred,groups,records):
    p=np.array(pred,dtype=object); raw=np.array([g[2] for g in groups],dtype=object)
    gold=np.array([g[3] for g in groups],dtype=object); dirty=raw!=gold; changed=p!=raw; correct=p==gold
    fix=changed & correct & dirty
    falseclean=changed & ~dirty
    n_dirty=int(dirty.sum());n_clean=int((~dirty).sum())
    acc=[]
    i=0
    for d in records:
        acc.append(bool(correct[i:i+len(d)].all()));i+=len(d)
    precision=float(fix.sum()/max(1,changed.sum()))
    by={}
    for k in sorted(set(g[4] for g in groups)-{'clean'}):
        mask=np.array([g[4]==k for g in groups]); by[k]={'n':int(mask.sum()),'recall':float((correct&mask).sum()/max(1,mask.sum()))}
    return {'changed':int(changed.sum()),'fixed':int(fix.sum()),'false_clean':int(falseclean.sum()),'dirty_wrong_change':int((dirty&changed&~correct).sum()),'dirty':n_dirty,'clean':n_clean,'precision':precision,'recall':float(fix.sum()/max(1,n_dirty)),'damage':float(falseclean.sum()/max(1,n_clean)),'sentence_exact':float(np.mean(acc)), 'by':by}
def tune(scores,groups,records):
    # Select on validation only under 0.5% clean-token damage budget.
    opts=[]
    for margin in np.arange(0,4.01,.05):
        m=metrics(predict(scores,groups,margin),groups,records)
        opts.append((float(margin),m))
    feasible=[o for o in opts if o[1]['damage']<=.005]
    return max(feasible,key=lambda o:(o[1]['recall'],o[1]['precision'],-o[0])) if feasible else min(opts,key=lambda o:(o[1]['damage'],-o[1]['recall']))

def main():
    global SYM,UN,BI
    t=time.perf_counter(); SYM=setup();load=time.perf_counter()-t
    print('dictionary',len(SYM.words),'load',round(load,2),flush=True)
    data={s:make_data(s,n,RANDOM_SEED+i) for i,(s,n) in enumerate([('train',1600),('val',400),('test',800)])}
    assert not(set(d['clean'] for d in data['train']) & set(d['clean'] for d in data['test']))
    assert not(set(d['clean'] for d in data['val']) & set(d['clean'] for d in data['test']))
    for s,ds in data.items():
        (OUT/f'{s}.jsonl').write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in ds),encoding='utf8')
    UN,BI=train_context(data['train'])
    rec={}; flats={}
    for s,ds in data.items():
        t=time.perf_counter();rec[s]=[record(d) for d in ds];flats[s]=flat(rec[s]);print(s,len(flats[s][2]),len(flats[s][0]),round(time.perf_counter()-t,2),flush=True)
    # Neural model predicts candidate suitability based on 19 local features, NOT a text-generating LLM.
    xt,yt,gt=flats['train']
    # Drop single-candidate groups from training; weight is balanced via group sampling.
    sel=np.concatenate([np.arange(a,b) for a,b,*_ in gt if b-a>1])
    nn=make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),max_iter=45,random_state=RANDOM_SEED,early_stopping=True,validation_fraction=.1,batch_size=256))
    t=time.perf_counter();nn.fit(xt[sel],yt[sel]);train_time=time.perf_counter()-t
    print('trained',round(train_time,2),'iter',nn[-1].n_iter_,flush=True)
    results={'dictionary_words':len(SYM.words),'dictionary_load_s':load,'train_s':train_time,'neural_parameters':int(sum(x.size for x in nn[-1].coefs_+nn[-1].intercepts_)),'seed':RANDOM_SEED,'cpu':platform.processor(),'sizes':{s:len(ds) for s,ds in data.items()},'methods':{}}
    def score_nn(X):
        pr=nn.predict_proba(X)[:,1]
        return np.log(np.clip(pr,1e-6,1-1e-6)/(1-np.clip(pr,1e-6,1-1e-6)))
    xv,yv,gv=flats['val'];xx,yx,gx=flats['test']
    predictions={}
    for name in ['no_change','dict','context','neural']:
        if name=='no_change': pp=[g[2] for g in gx]; margin=None;vm=None
        else:
            score=score_nn if name=='neural' else lambda X:raw_scores(X,name)
            margin,vm=tune(score(xv),gv,rec['val'])
            pp=predict(score(xx),gx,margin)
        predictions[name]=pp
        mm=metrics(pp,gx,rec['test']);results['methods'][name]={'margin':margin,'validation':vm,'test':mm}
        print(name,margin,mm,flush=True)
    results['oracle_candidate_recall']=sum(g[3] in g[5] for g in gx if g[2]!=g[3])/sum(g[2]!=g[3] for g in gx)
    # Timed end-to-end correction on 200 sentences, cache cold for candidates (dictionary already loaded).
    for name in ['dict','context','neural']:
        margin=results['methods'][name]['margin']; times=[]
        candidates.cache_clear()
        for d in data['test'][:200]:
            t=time.perf_counter();X,y,g=flat([record(d)]); score=score_nn(X) if name=='neural' else raw_scores(X,name);predict(score,g,margin);times.append((time.perf_counter()-t)*1000)
        results['methods'][name]['latency_ms']={'p50':float(np.percentile(times,50)),'p95':float(np.percentile(times,95)),'n':len(times)}
    # Export sentence-level outputs preserving punctuation, no stylistic rewriting.
    def replace_tokens(d,ps):
        ms=list(TOKEN.finditer(d['input']));assert len(ms)==len(ps)
        chunks=[];p=0
        for m,v in zip(ms,ps):chunks.extend([d['input'][p:m.start()],v]);p=m.end()
        chunks.append(d['input'][p:]);return ''.join(chunks)
    with (OUT/'test_predictions.jsonl').open('w',encoding='utf8') as f:
        pos=0
        for d in data['test']:
            count=len(d['raw']);entry={'input':d['input'],'expected':d['clean'],'types':d['kind']}
            for name,p in predictions.items():entry[name]=replace_tokens(d,p[pos:pos+count])
            pos+=count;f.write(json.dumps(entry,ensure_ascii=False)+'\n')
    # Explicit manually specified challenge set, not used to fit/tune.
    challenges=[
    ('Я хчоу gthtgbcfnm React API','Я хочу переписать React API'),
    ('Привет, hf,jnftn ли эта штука?','Привет, работает ли эта штука?'),
    ('ASMR, JSON и Qwen остаются как есть.','ASMR, JSON и Qwen остаются как есть.'),
    ('I wnat to test the API.','I want to test the API.'),
    ('У меня не рабоатет WebGPU.','У меня не работает WebGPU.'),
    ('Он сел на стул и начал читать.','Он сел на стул и начал читать.'),
    ('Я видел замок, а потом попал в замок.','Я видел замок, а потом попал в замок.'),
    ('Слушай, блть, это же просто фигня.','Слушай, блять, это же просто фигня.'),
    ('Запусти код в терминале: git reset --hard','Запусти код в терминале: git reset --hard'),
    ('Установи пакет через npm install zod.','Установи пакет через npm install zod.'),
    ('Я хочу ghbdtn сказать, а не переписывать фразу.','Я хочу привет сказать, а не переписывать фразу.'),
    ('I have a good idae, давай попробуем.','I have a good idea, давай попробуем.'),
    ('Это тест, yt vfkj.','Это тест, не мало.'),
    ('Я хочу использовать tRPC и Kysely.','Я хочу использовать tRPC и Kysely.'),
    ('Я пошёл на ферму.','Я пошёл на ферму.'),
    ('Всё норм, щас сделаем.','Всё норм, щас сделаем.'),
    ('The env var is NODE_ENV and path is C:\\repo.','The env var is NODE_ENV and path is C:\\repo.'),
    ('Не меняй стиль!!!   Я хчоу проверить это.','Не меняй стиль!!!   Я хочу проверить это.')
    ]
    ch=[]
    for raw,expected in challenges:
        w=words(raw); d={'raw':w,'gold':w,'kind':['clean']*len(w),'input':raw}
        X,y,g=flat([record(d)]);z={'input':raw,'expected':expected}
        for name in ['dict','context','neural']:
            score=score_nn(X) if name=='neural' else raw_scores(X,name)
            z[name]=replace_tokens(d,predict(score,g,results['methods'][name]['margin']))
        ch.append(z)
    results['challenges']=ch
    (OUT/'metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
    print('done',flush=True)
if __name__=='__main__':main()
