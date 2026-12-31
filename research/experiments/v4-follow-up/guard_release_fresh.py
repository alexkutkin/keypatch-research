"""One fixed operating point on a fresh Russian development cohort.
Exclude previous selected IDs and normalized source text. Only Tatoeba
validation partition, not the frozen final/test partition. No tuning.
"""
import json,bz2,random,re,collections
from pathlib import Path
import numpy as np,lightgbm as lgb
from v4_data import previous_ids,stable,split,corrupt,add_controls
from guard_release import prepare,evaluate
import v4_train as t, v4_lm as lm, v3_swap as oldswap
def cohort():
    ids=previous_ids()
    for rows in json.load(open('v4/ids.json')).values():
        ids.update(x.removesuffix('-clean') for x in rows)
    # Exclude normalized texts sharing IDs with older selections.
    hashes=set()
    for lang in ['rus','eng']:
      with bz2.open('v2/'+lang+'.tsv.bz2','rt',encoding='utf8') as f:
        for line in f:
            a=line.rstrip('\n').split('\t',2)
            if len(a)==3 and a[0] in ids:hashes.add(stable(a[2].casefold()))
    rng=random.Random(991271);selected=[];seen=set();n=0
    with bz2.open('v2/rus.tsv.bz2','rt',encoding='utf8') as f:
      for line in f:
        a=line.rstrip('\n').split('\t',2)
        if len(a)!=3 or a[0] in ids:continue
        id,_,text=a;h=stable(text.casefold())
        if h in hashes or h in seen or split(text)!='val' or not 4<=len(t.e.b.words(text))<=20 or len(text)>180 or t.e.b.lang(text)!='ru':continue
        if re.search(r'[^A-Za-zА-Яа-яЁё ,.!?;:\'’"«»–—()\-]',text):continue
        n+=1
        if len(selected)<1050:selected.append((id,text));seen.add(h)
        else:
            j=rng.randrange(n)
            if j<len(selected):
                seen.remove(stable(selected[j][1].casefold()));selected[j]=(id,text);seen.add(h)
    rng.shuffle(selected);rows=[]
    for i,(id,text) in enumerate(selected):
        x=corrupt(id,text,rng,['swap','layout','both','layoutswap','run'][i%5])
        if x:rows.append(x)
    return add_controls(rows)
def main():
    rows=cohort();json.dump([x['id'] for x in rows],open('guard_release_fresh_ids.json','w'))
    lm.load();oldswap.train();model=lgb.Booster(model_file='v4/model.txt')
    bp=json.load(open('v4/policies_b.json'))['balanced']['params'];mask=json.load(open('v4/guard_priority_policy.json'))['mask']
    names=json.load(open('tag_names.json'));scores=np.load('tag_scores.npz')
    params=json.load(open('guard_release_results.json'))['chosen']
    data=prepare(rows,model,bp,mask,names,scores['f'],scores['b'])
    result={'frozen_params':params,'sample':'fresh Russian source IDs in development hash partition','baseline':evaluate(data,None),'chosen':evaluate(data,params)}
    json.dump(result,open('guard_release_fresh_results.json','w'),indent=2)
    print(result,flush=True)
if __name__=='__main__':main()
