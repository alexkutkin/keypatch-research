"""Soft morphosyntactic evidence for neighboring words.
No rewriting; compare candidate's plausible case/number/gender against nearby
modifier or preposition. Inspired by Sorokin et al., ACL 2017.
"""
import pymorphy3,functools,math
M=pymorphy3.MorphAnalyzer()
PREP={'в':{'accs','loct','loc2'},'во':{'accs','loct','loc2'},'на':{'accs','loct','loc2'},'из':{'gent','gen2'},'изо':{'gent','gen2'},'для':{'gent','gen2'},'к':{'datv'},'ко':{'datv'},'без':{'gent','gen2'},'у':{'gent','gen2'},'от':{'gent','gen2'},'до':{'gent','gen2'},'после':{'gent','gen2'},'про':{'accs'},'через':{'accs'},'при':{'loct','loc2'},'о':{'loct','loc2','accs'},'об':{'loct','loc2','accs'},'обо':{'loct','loc2','accs'},'между':{'ablt','gent'},'над':{'ablt'},'под':{'ablt','accs'},'с':{'ablt','gent','gen2'},'со':{'ablt','gent','gen2'},'по':{'datv','loct','accs'},'перед':{'ablt'},'вокруг':{'gent'},'около':{'gent'}}
@functools.lru_cache(maxsize=50000)
def parses(w):
 if not w:return []
 return [(p.tag, max(0.,float(p.score))) for p in M.parse(w)[:12]]
def compat(a,b):
 if a.number and b.number and a.number!=b.number:return False
 if a.case and b.case and a.case!=b.case:
  if {a.case,b.case} not in ({'gent','gen2'},{'loct','loc2'},{'accs','acc2'}):return False
 if a.number!='plur' and b.number!='plur' and a.gender and b.gender and a.gender!=b.gender:return False
 return True
def agreement(a,b):
 mass=match=0.
 for x,p in parses(a):
  if x.POS not in ('ADJF','PRTF','NPRO','NUMR','NOUN'):continue
  for y,q in parses(b):
   if not ((x.POS in ('ADJF','PRTF') and y.POS=='NOUN') or (x.POS=='NOUN' and y.POS in ('ADJF','PRTF'))):continue
   v=p*q;mass+=v;match+=v*compat(x,y)
 return (mass,match,match/max(1e-8,mass),mass-match)
def prep(a,b):
 if a not in PREP:return (0.,0.,0.)
 mass=match=0.
 for y,q in parses(b):
  if y.POS in ('NOUN','ADJF','PRTF','NPRO','NUMR') and y.case:mass+=q;match+=q*(y.case in PREP[a])
 return (mass,match,match/max(1e-8,mass))
def names(w):
 tags=parses(w)
 return [sum(p for t,p in tags if g in t) for g in ('Name','Surn','Patr','Geox','Orgn','Abbr','Slng','Infr')]
@functools.lru_cache(maxsize=100000)
def features(x,y,prev,nxt):
 a=agreement(prev,x)+agreement(x,nxt)+prep(prev,x);b=agreement(prev,y)+agreement(y,nxt)+prep(prev,y)
 return list(a)+list(b)+[v-u for u,v in zip(a,b)]+names(x)+names(y)
