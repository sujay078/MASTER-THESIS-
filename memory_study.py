"""Public retrieval implementation. Supply local data and encoder. No network calls.
Adapted from the study runner to exclude all prompts, generation and private paths.
"""
import math, json, re, heapq, collections, sys
from pathlib import Path
from dataclasses import dataclass
from collections import Counter, defaultdict
base = b = d = sys.modules[__name__]

WORDS = re.compile(r"[a-z][a-z0-9'-]+",re.I)

CUES = re.compile(r"\b(?:i (?:am|was|have|had|live|work|like|love|prefer|want|need|bought|went|started|changed|plan|will|used|met|paid|moved|learned|decided|received|own|enjoy|dislike|remember)|my|we (?:are|have|had|went|live|work|plan)|our|appointment|birthday|address|date|schedule|deadline|cost|price|name|favorite|favourite|prefer|decided|previously|now|instead|updated|changed|last|next)\b",re.I)

DETAILS = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b|\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december)\b",re.I)

STOP = set('the a an and or to of in is it that this for on with as at be are was were by from you your they them he she his her what how when which where why can could would should have has had do does did i me my we our not but so if about just really like'.split())

@dataclass(frozen=True)
class Memory:
    index: int
    date: str
    turns: tuple
    def line(self):
        return (json.dumps({'index':self.index,'date':self.date,'turns':self.turns},ensure_ascii=False,separators=(',',':'))+'\n').encode('utf-8')
    def text(self):
        return 'Session date: '+self.date+'\n'+'\n'.join(f'{r.strip()}: {t.strip()}' for r,t in self.turns)

def observed_history(item):
    # The retention policy sees only neutral sequence positions, dates and role/content.
    # No question, gold answer, original benchmark ID, or turn annotations are passed.
    dates, sessions = item['haystack_dates'], item['haystack_sessions']
    if len(dates)!=len(sessions) or len(sessions)!=len(item['haystack_session_ids']):
        raise ValueError('History arrays differ')
    return sorted([Memory(i,str(d),tuple((str(t['role']),str(t['content'])) for t in s))
                  for i,(d,s) in enumerate(zip(dates,sessions,strict=True))],key=lambda x:(x.date,x.index))

def features(memory,previous):
    text='\n'.join(t for _,t in memory.turns)
    user='\n'.join(t for r,t in memory.turns if r.lower()=='user')
    tokens=[w.lower() for w in WORDS.findall(text)]
    vocab=set(tokens)-STOP
    length=max(1,len(tokens))
    # Cap each component; do not reward raw length alone. Novelty is relative to
    # currently retained content at arrival, not to the future query or labels.
    disclosure=min(1.,len(CUES.findall(user))/8.)
    factual=min(1.,len(DETAILS.findall(text))/10.)
    diversity=min(1.,len(vocab)/max(1.,math.sqrt(length)*12.))
    overlap=max((len(vocab & other)/max(1,len(vocab|other)) for other in previous),default=0.)
    novelty=1.-overlap
    utility=.40*disclosure+.25*factual+.15*diversity+.20*novelty
    return {'disclosure':disclosure,'concrete_details':factual,'lexical_diversity':diversity,'novelty':novelty,'utility':utility},vocab

def retain(history,policy,budget):
    # Streaming replay: each session arrives once in chronological order.
    # Only retained entries and current session are visible to smart scoring.
    retained=[]; used=0; audit=[]
    for m in history:
        size=len(m.line()); score={}; vocab=set()
        if policy=='smart':
            score,vocab=features(m,[x['vocab'] for x in retained])
            # Modest byte-efficiency penalty, deterministic and not trained on labels.
            score['priority']=score['utility']/(max(1.,size/4096.)**.25)
        entry={'memory':m,'bytes':size,'score':score,'vocab':vocab}
        event={'position':m.index,'bytes':size,'score':score,'evicted_positions':[]}
        if size>budget:
            event.update(action='discard_oversize',retained_bytes_after=used); audit.append(event); continue
        retained.append(entry); used+=size
        while used>budget:
            if policy=='static': victim=0
            elif policy=='smart':
                victim=min(range(len(retained)),key=lambda i:(retained[i]['score']['priority'],i))
            else: raise AssertionError('Store-all budget must fit all sessions')
            old=retained.pop(victim); used-=old['bytes']; event['evicted_positions'].append(old['memory'].index)
        event.update(action='retain' if any(x['memory'].index==m.index for x in retained) else 'discard_budget',retained_bytes_after=used)
        audit.append(event)
        assert used<=budget
    return [x['memory'] for x in retained],audit

@dataclass(frozen=True)
class Fragment:
    index:int
    date:str
    turn:int
    start:int
    end:int
    role:str
    text:str
    def line(self):
        return (json.dumps([self.index,self.date,self.turn,self.start,self.end,self.role,self.text],ensure_ascii=False,separators=(',',':'))+'\n').encode('utf-8')

def as_sessions(kept):
    groups=defaultdict(list)
    for f in kept:groups[(f.date,f.index)].append(f)
    # Same retriever and top-10 source-session groups as V1; known gaps are explicitly marked.
    result=[]
    for (date,index),fs in sorted(groups.items()):
        turns=[]; prev=None
        for f in fs:
            if prev is not None and f.turn==prev.turn and f.start==prev.end:
                turns[-1]=(f.role,turns[-1][1]+f.text)
            else:
                gap = f.start > 0 or (prev is None and f.turn > 0) or (prev is not None and f.turn > prev.turn+1)
                turns.append((f.role,("[Earlier text omitted] " if gap else "")+f.text))
            prev=f
        result.append(base.Memory(index,date,tuple(turns)))
    return result

def coverage(item,history,kept,selected):
    # Label-relative metrics only, after all retention and retrieval.
    ids=list(map(str,item['haystack_session_ids']));gold=set(map(str,item['answer_session_ids']))
    eligible=bool(gold) and not str(item['question_id']).endswith('_abs')
    selected=set(selected); retained_pos={f.index for f in kept}
    # Gold session IDs may repeat. Session presence is ID-based; character coverage is position-based.
    total=ret=got=atotal=aret=agot=0
    annotated=set()
    for m in history:
        if ids[m.index] not in gold:continue
        for t,(_,text) in enumerate(m.turns):
            total+=len(text.encode('utf-8'))
            if item['haystack_sessions'][m.index][t].get('has_answer') is True:
                annotated.add((m.index,t));atotal+=len(text.encode('utf-8'))
    for f in kept:
        if ids[f.index] not in gold:continue
        size=len(f.text.encode('utf-8'));ret+=size;got+=size*(f.index in selected)
        if (f.index,f.turn) in annotated:aret+=size;agot+=size*(f.index in selected)
    r={ids[i] for i in retained_pos};s={ids[i] for i in selected}
    ratio=lambda x,y:x/y if eligible and y else None
    return {'gold_session_presence':ratio(len(gold&r),len(gold)),'retrieved_gold_session_presence':ratio(len(gold&s),len(gold)),
            'gold_session_text_retained':ratio(ret,total),'gold_session_text_retrieved':ratio(got,total),
            'annotated_turn_text_retained':ratio(aret,atotal),'annotated_turn_text_retrieved':ratio(agot,atotal),
            'complete_gold_session_text_retained':ret==total if eligible and total else None,
            'complete_gold_session_text_retrieved':got==total if eligible and total else None,
            'gold_text_bytes':total if eligible else None,'annotated_text_bytes':atotal if eligible else None}

def full_fragments(history,positions):
    return [Fragment(m.index,m.date,t,0,len(text),role,text) for m in history if m.index in positions for t,(role,text) in enumerate(m.turns) if text]

def words(text):
 return [w for w in re.findall(r"[a-z0-9]+",text.lower()) if w not in b.STOP and len(w)>1]

personal=re.compile(r"\b(?:my|our|we|i'm|i've|i (?:have|had|just|was|did|went|got|prefer|bought|love|like|hate|avoid|started|live|moved|need|work|used|remember|plan))\b",re.I)

def write(history,cap,credit=True):
 if type(cap)!=int or cap<0:raise ValueError('budget')
 heap=[];size=serial=0;last=None;peak=0
 for m in history:
  if last is not None and (m.date,m.index)<=last:raise ValueError('order')
  last=m.date,m.index
  turns=m.turns
  us=[set(words(s)) if r=='user' else set() for r,s in turns]
  density=sum(bool(personal.search(s)) for r,s in turns if r=='user')/max(1,sum(r=='user' for r,s in turns))
  seen=set()
  for i,(r,s) in enumerate(turns):
   if not s.strip() or (r,s) in seen:continue
   seen.add((r,s))
   f=d.Fragment(m.index,m.date,i,0,len(s),r,s)
   cost=len(f.line())
   if cost>cap:continue
   if r=='user':
    score=5+int(bool(personal.search(s)))+.3*bool(b.DETAILS.search(s))
   else:
    # Credit terms introduced by this answer and picked up in a later user turn.
    new=set(words(s))-set().union(*us[:i])
    follow=sum(min(3,len(new & u))/(1+.25*j) for j,u in enumerate(us[i+1:]) if u)
    score=.4+.2*bool(b.DETAILS.search(s))+.2*min(len(new)/50,1)
    if credit:score+=1.3*density+.65*min(2,follow)+.5*bool(i and personal.search(turns[i-1][1]))
   value=score/(max(1,cost/1024)**.28)
   heapq.heappush(heap,(value,serial,cost,f));size+=cost;serial+=1
   while size>cap:size-=heapq.heappop(heap)[2]
   peak=max(peak,size)
 raw=b''.join(f.line() for *_,f in sorted(heap,key=lambda e:e[1]))
 assert size==len(raw)<=cap
 return raw,peak

def read(raw):
 return [d.Fragment(*json.loads(line)) for line in raw.splitlines()]

def route(ms,q,encoder):
 # Select one query-focused excerpt per session, then fuse lexical and neural ranks.
 query=set(words(q));docs=[Counter(words(m.text())) for m in ms]
 df=Counter(w for t in docs for w in t)
 idf={w:math.log((len(ms)+1)/(df[w]+.5)) for w in query}
 mean=sum(t.total() for t in docs)/max(1,len(ms)) or 1
 excerpts=[];lex=[]
 for m,t in zip(ms,docs):
  score=sum(idf[w]*2.2*t[w]/(t[w]+.3+.9*t.total()/mean) for w in sorted(query))
  best=-1;excerpt=''
  for r,s in m.turns:
   a=s.split()
   for j in range(0,len(a),32):
    clip=' '.join(a[j:j+44])
    z=sum(idf[w] for w in sorted(query.intersection(words(clip))))*(1.15 if r=='user' else 1)
    if z>best:best=z;excerpt=clip
  excerpts.append(excerpt);lex.append(score+.55*best)
 def order(a):return sorted(range(len(a)),key=lambda i:(a[i],i),reverse=True)
 rank=order(lex)
 pool=rank[:18]
 if not pool:return [],[]
 emb=encoder([q]+[excerpts[i] for i in pool])
 sim=emb[1:]@emb[0]
 dense={j:k for k,j in enumerate(order(sim))}
 mixed=sorted(range(len(pool)),key=lambda j:.65/(6+j)+.35/(6+dense[j]),reverse=True)
 return sorted(rank[:10]),sorted(pool[j] for j in mixed[:10])

def rank(ms,q,k=10):
 def tokens(x):return collections.Counter(w for w in b.WORDS.findall(x.lower()) if w not in b.STOP)
 docs=[tokens(m.text()) for m in ms];n=len(ms)
 if not n:return []
 df=collections.Counter(w for doc in docs for w in doc)
 avg=sum(map(lambda x:sum(x.values()),docs))/n or 1
 query=tokens(q)
 def score(i):
  doc=docs[i];a=1.2*(.25+.75*sum(doc.values())/avg)
  return sum(math.log(1+(n-df[w]+.5)/(df[w]+.5))*doc[w]*2.2/(doc[w]+a) for w in query)
 return sorted(sorted(range(n),key=lambda i:(score(i),i),reverse=True)[:k])

class Encoder:
 def __init__(self, directory, limit):
  from tokenizers import Tokenizer
  import numpy as np
  model = Path(directory)/"model.safetensors"
  tokfile = Path(directory)/"tokenizer.json"
  self.token=Tokenizer.from_file(str(tokfile))
  self.token.enable_truncation(max_length=limit)
  with model.open('rb') as f:
   h=json.loads(f.read(int.from_bytes(f.read(8),'little')))
   offset=f.tell()
  self.w={k:np.memmap(model,mode='r',dtype='<f4',offset=offset+v['data_offsets'][0],shape=tuple(v['shape'])) for k,v in h.items() if k!='__metadata__' and v['dtype']=='F32'}
 def __call__(self,texts):
  import numpy as np
  seq=[s.ids for s in self.token.encode_batch(texts)]
  order=sorted(range(len(seq)),key=lambda i:len(seq[i]))
  out=np.empty((len(seq),384),np.float32)
  for start in range(0,len(order),24):
   group=order[start:start+24];n=len(group);t=len(seq[group[-1]])
   ids=np.array([seq[j]+[0]*(t-len(seq[j])) for j in group])
   mask=(ids!=0)
   w=self.w
   def norm(x,k):
    x=x-x.mean(-1,keepdims=True)
    return x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-12)*w[k+'.weight']+w[k+'.bias']
   x=norm(w['embeddings.word_embeddings.weight'][ids]+w['embeddings.position_embeddings.weight'][:t]+w['embeddings.token_type_embeddings.weight'][0],'embeddings.LayerNorm')
   for layer in range(6):
    p=f'encoder.layer.{layer}.'
    def linear(x,k):
     a=w[p+k+'.weight']
     return ((x.reshape(-1,a.shape[1])@a.T)+w[p+k+'.bias']).reshape(n,t,-1)
    q,k,v=[linear(x,'attention.self.'+key).reshape(n,t,12,32).transpose(0,2,1,3) for key in ('query','key','value')]
    s=(q@k.swapaxes(-1,-2))*(32**-.5)
    s-=10000*(~mask[:,None,None,:])
    a=np.exp(s-s.max(-1,keepdims=True));a/=a.sum(-1,keepdims=True)
    y=(a@v).transpose(0,2,1,3).reshape(n,t,384)
    x=norm(x+linear(y,'attention.output.dense'),p+'attention.output.LayerNorm')
    y=linear(x,'intermediate.dense')
    y=.5*y*(1+np.tanh(.79788456*y*(1+.044715*y*y)))
    x=norm(x+linear(y,'output.dense'),p+'output.LayerNorm')
   z=(x*mask[:,:,None]).sum(1)
   out[group]=z/np.linalg.norm(z,axis=1,keepdims=True)
  return out


POLICIES = ("Store", "FIFO", "Smart", "Core", "Credit")
MODES = ("BM25", "MiniLM", "Fusion")

def snapshot(h, policy, budget):
    if policy not in POLICIES or budget not in (25,50,75):
        raise ValueError("Unknown configuration")
    original=sum(len(m.line()) for m in h)
    cap=original if policy=="Store" else original*budget//100
    if policy in ("Store","FIFO","Smart"):
        sessions=h if policy=="Store" else retain(h,"static" if policy=="FIFO" else "smart",cap)[0]
        used=sum(len(m.line()) for m in sessions)
        fragments=full_fragments(h,{m.index for m in sessions})
    else:
        raw,peak=write(h,cap,policy=="Credit")
        assert peak<=cap
        used=len(raw)
        fragments=read(raw)
        sessions=as_sessions(fragments)
    assert used<=cap
    return sessions,fragments,original,used

def select(sessions,question,mode,dense=None,hybrid=None):
    if mode not in MODES: raise ValueError(mode)
    if len(sessions)<=10:return list(range(len(sessions)))
    if mode=="BM25":return rank(sessions,question)
    if mode=="Fusion":return route(sessions,question,hybrid)[1]
    import numpy as np
    v=dense([s.text() for s in sessions]+[question])
    return sorted(np.argsort(v[:-1]@v[-1])[::-1][:10].tolist())

def evaluate(items,policy,budget,mode,dense=None,hybrid=None):
    full=used=0
    retained=[]; recovered=[]
    for item in items:
        history=observed_history(item)
        store,frags,n,u=snapshot(history,policy,budget)
        full+=n;used+=u
        ix=select(store,item["question"],mode,dense,hybrid)
        scores=coverage(item,history,frags,[store[i].index for i in ix])
        r=scores["annotated_turn_text_retrieved"]
        if r is not None:
            recovered.append(r)
            retained.append(scores["annotated_turn_text_retained"])
    import statistics
    return dict(n=len(items),eligible=len(recovered),saved_pct=100*(1-used/full) if full else None,
                retained_pct=100*statistics.mean(retained) if retained else None,
                recovered_pct=100*statistics.mean(recovered) if recovered else None)

def cli():
    import argparse
    parser=argparse.ArgumentParser(description="Aggregate retrieval scores from a local LongMemEval JSON array")
    parser.add_argument("input",type=Path)
    parser.add_argument("--policy",choices=POLICIES,default="Core")
    parser.add_argument("--budget",type=int,choices=[25,50,75],default=50)
    parser.add_argument("--mode",choices=MODES,default="BM25")
    parser.add_argument("--model",type=Path,help="Local directory with MiniLM F32 safetensors and tokenizer.json")
    parser.add_argument("--subset",type=Path,help="Optional private JSON array of question identifiers")
    args=parser.parse_args()
    items=json.loads(args.input.read_bytes())
    if args.subset:
        ids=json.loads(args.subset.read_bytes())
        if len(set(ids))!=len(ids):raise ValueError("Duplicate identifier")
        sel={x["question_id"]:x for x in items}
        items=[sel[i] for i in ids]
    if args.mode!="BM25" and not args.model:parser.error("--model is required for vector search")
    dense=Encoder(args.model,256) if args.mode=="MiniLM" else None
    hybrid=Encoder(args.model,64) if args.mode=="Fusion" else None
    print(json.dumps(evaluate(items,args.policy,args.budget,args.mode,dense,hybrid),indent=2))

if __name__=="__main__":cli()
