import json,re,collections,random
from pathlib import Path
import bench as b
V=Path(__file__).parent/'v2'
def only_edit(a,c,l):
    ma=list(b.TOKEN.finditer(a));mc=list(b.TOKEN.finditer(c))
    if len(ma)!=len(mc) or not 4<=len(ma)<=30:return None
    aa=[m.group() for m in ma];cc=[m.group() for m in mc]
    ix=[i for i,(x,y) in enumerate(zip(aa,cc)) if x!=y]
    if len(ix)!=1:return None
    i=ix[0];w=aa[i];v=cc[i]
    if not (w.isalpha() and v.isalpha() and b.lang(w)==l and b.lang(v)==l and min(len(w),len(v))>=3):return None
    if w.casefold()==v.casefold() or w.lower().replace('ё','е')==v.lower().replace('ё','е'):return None
    # Require exact replacement in source (no punctuation/whitespace/rewrites elsewhere).
    if a[:ma[i].start()]+v+a[ma[i].end():]!=c:return None
    s=w.lower();t=v.lower()
    if len(s)==len(t):
        jj=[j for j,(x,y) in enumerate(zip(s,t)) if x!=y]
        if len(jj)==1:kind='replace'
        elif len(jj)==2 and jj[1]==jj[0]+1 and s[jj[0]]==t[jj[1]] and s[jj[1]]==t[jj[0]]:kind='transpose'
        else:return None
    elif len(s)+1==len(t) and any(t[:j]+t[j+1:]==s for j in range(len(t))):kind='delete'
    elif len(s)==len(t)+1 and any(s[:j]+s[j+1:]==t for j in range(len(s))):kind='insert'
    else:return None
    # Exclude exact valid words except transposition: single-letter grammatical edits such
    # as singular/plural in the annotated fluency corpus are not the targeted typo task.
    if kind!='transpose' and b.freq(w.lower(),l)>=2.5:return None
    if b.freq(v.lower(),l)<1.5:return None
    ty=['clean']*len(aa);ty[i]=kind
    return {'input':a,'clean':c,'raw':aa,'gold':cc,'kind':ty,'changed':(w,v,kind)}
rus=[];rawru=0;seen=set()
for k,line in enumerate((V/'gh_ru.json').read_text().splitlines()):
    item=json.loads(line);a,c=item['source'],item['correction'];rawru+=1
    rec=only_edit(a,c,'ru')
    if rec and (a,c) not in seen:
        seen.add((a,c));rec['id']=k;rus.append(rec)
src=(V/'jfleg.src').read_text().splitlines()
refs=[(V/f'jfleg.ref{i}').read_text().splitlines() for i in range(4)]
eng=[]
for i,a in enumerate(src):
    # At least 2 annotators independently made the identical one-character replacement only.
    counts=collections.Counter()
    for r in refs:
        d=only_edit(a,r[i],'en')
        if d:counts[r[i]]+=1
    for c,n in counts.items():
        if n>=2:
            d=only_edit(a,c,'en');d['id']=i;eng.append(d);break
print('retained',len(rus),'from',rawru,'RU;',len(eng),'from',len(src),'EN')
# Select all eligible; still noisy proxy labels, manual sample check.
for name,rows in [('ru',rus),('en',eng)]:
    rows=[d for d in rows if d['id'] not in ({440} if name=='ru' else {498})] # exclusions frozen before scoring
    (V/f'external_{name}.jsonl').write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in rows))
    print(name,collections.Counter(d['changed'][2] for d in rows),'sample', [d['changed'] for d in random.Random(123).sample(rows,min(20,len(rows)))])
