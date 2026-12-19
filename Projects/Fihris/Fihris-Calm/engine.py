import json,re,math,sqlite3,time
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from nltk.stem import PorterStemmer
from rapidfuzz import process,fuzz
from semantic import prepare,embed,passage
stem=lru_cache(150000)(PorterStemmer().stem)
stop=set(Path('data/stop.txt').read_text().split())
def tokens(s):return re.findall(r'\w+',s.lower())
def read(name):return json.loads(Path('data/'+name+'.json').read_text('utf8'))
def tfidf(tf,idf):return (1+math.log10(tf))*idf
def bm(tf,df,n,dl,avg):return math.log(1+(n-df+.5)/(df+.5))*tf*2.5/(tf+1.5*(.25+.75*dl/avg))
class Engine:
 def __init__(self):
    self.docs=read('documents')
    self.vec=prepare(self.docs)
    self.db=sqlite3.connect('library.sqlite',check_same_thread=False)
    self.db.execute('create table if not exists uploads(doc text, vec blob)')
    self.base=len(self.docs)
    for body,v in self.db.execute('select doc,vec from uploads order by rowid'):
        self.docs.append(json.loads(body));self.vec=np.vstack([self.vec,np.frombuffer(v,dtype='float32')])
    self.build()
 def build(self):
    self.n=len(self.docs);self.raw=defaultdict(dict);self.stems=defaultdict(dict);self.lens=[];self.plain=[]
    for i,d in enumerate(self.docs):
        words=tokens(d['title']+' '+d['text']);self.plain.append(' '+' '.join(words)+' ')
        c=Counter(words);s=Counter()
        for t,count in c.items():
            self.raw[t][i]=count
            if t not in stop:s[stem(t)]+=count
        self.lens.append(sum(s.values()))
        for t,count in s.items():self.stems[t][i]=count
    self.avg=sum(self.lens)/self.n;self.norm=[]
    for idx in [self.raw,self.stems]:
        norm=np.zeros(self.n)
        for t,p in idx.items():
            if idx is self.raw and t in stop:continue
            idf=math.log10(self.n/len(p))
            for i,tf in p.items():norm[i]+=tfidf(tf,idf)**2
        self.norm.append(np.sqrt(norm))
    self.vocab=sorted((t for t,p in self.raw.items() if len(p)>2 and t.isalpha() and t not in stop),key=lambda t:-len(self.raw[t]))
    self.titles=[d['title'] for d in self.docs]
 def upload(self,rows):
    vec=embed([passage(d) for d in rows])
    with self.db:self.db.executemany('insert into uploads values(?,?)',[(json.dumps(d),v.tobytes()) for d,v in zip(rows,vec)])
    self.docs.extend(rows);self.vec=np.vstack([self.vec,vec]);self.build()
 def boolean(self,q):
    if q.count('"')%2:raise ValueError('Close the quotation marks.')
    parts=re.findall(r'"[^"]*"|\w+',q)
    if not any(t in ('AND','OR','NOT') or t.startswith('"') for t in parts):return None,q
    groups=[];cur=None;neg=False;positive=[];need=False
    for t in parts:
        if t in ('AND','OR'):
            if cur is None or need:raise ValueError('Check your Boolean operators.')
            if t=='OR':groups.append(cur);cur=None
            need=True;continue
        if t=='NOT':neg=not neg;need=True;continue
        w=tokens(t)
        if not w:raise ValueError('Type a phrase between the quotes.')
        ids=set(self.raw.get(w[0],{}))
        if len(w)>1:ids={i for i in ids if ' '+' '.join(w)+' ' in self.plain[i]}
        if neg:ids=set(range(self.n))-ids
        else:positive+=w
        cur=ids if cur is None else cur & ids
        neg=need=False
    if need or cur is None:raise ValueError('Complete your Boolean query.')
    return set.union(cur,*groups),' '.join(positive)
 def rank(self,q,mode,topic='',source=''):
    allowed,clean=self.boolean(q)
    raw=tokens(clean);filtered=[w for w in raw if w not in stop]
    use=mode!='TF-IDF';idx=self.stems if use else self.raw
    terms=Counter(stem(w) if use else w for w in filtered)
    scores=defaultdict(float);qn=0;details=[]
    for t,f in terms.items():
        p=idx.get(t,{})
        if not p:continue
        idf=math.log10(self.n/len(p));qw=tfidf(f,idf);qn+=qw*qw
        details.append((t,len(p),idf,qw))
        for i,tf in p.items():
            scores[i]+=bm(tf,len(p),self.n,self.lens[i],self.avg) if mode in ['BM25','Hybrid'] else qw*tfidf(tf,idf)
    if mode in ['TF-IDF','Porter']:
        scores={i:float(v/(math.sqrt(qn)*self.norm[use][i])) for i,v in scores.items() if v>0}
    sem=None
    if mode in ['Semantic','Hybrid'] and clean:
        sem=self.vec@embed([clean])[0]
        if mode=='Semantic':scores={i:float(v) for i,v in enumerate(sem) if v>=.24}
        else:
            peak=max(scores.values(),default=1) or 1
            scores={i:float(.55*v+.45*scores.get(i,0)/peak) for i,v in enumerate(sem) if v>=.24 or i in scores}
    if allowed is not None:scores={i:scores.get(i,0.) for i in sorted(allowed)}
    ranked=sorted(((i,v) for i,v in scores.items() if (not topic or self.docs[i]['topic']==topic) and (not source or self.docs[i]['source']==source)),key=lambda x:(-x[1],x[0]))
    return ranked,dict(tokens=raw,filtered=filtered,terms=list(terms),candidates=len(scores),boolean=allowed is not None),details,idx,sem
 def summary(self,i):
    d=self.docs[i];return dict(id=i,title=d['title'],url=d['url'],topic=d['topic'],source=d['source'])
 def search(self,q,mode,topic,source,k):
    start=time.perf_counter()
    ranked,pipe,details,idx,sem=self.rank(q,mode,topic,source)
    result=[]
    for i,score in ranked[:k]:
        d=self.docs[i];body=' '.join(d['text'].split());at=0
        for w in sorted(pipe['filtered'],key=len,reverse=True):
            pos=body.lower().find(w)
            if pos>=0:at=max(0,pos-65);break
        explain=[dict(term=t,tf=p,df=df,idf=idf,weight=tfidf(p,idf) if p else 0,bm25=bm(p,df,self.n,self.lens[i],self.avg) if p else 0,query=qw) for t,df,idf,qw in details for p in [idx[t].get(i,0)]]
        result.append(dict(**self.summary(i),score=score,snippet=('…' if at else '')+body[at:at+320],details=explain,semantic=float(sem[i]) if sem is not None else None))
    fix=q
    for w in pipe['tokens'][:8]:
        if len(w)>3 and w not in self.raw and w.isalpha():
            m=process.extractOne(w,self.vocab,scorer=fuzz.ratio,score_cutoff=78)
            if m:fix=re.sub(r'\b'+re.escape(w)+r'\b',m[0],fix,flags=re.I)
    return dict(items=result,total=len(ranked),pipeline=pipe,fix=fix if fix!=q else '',ms=round((time.perf_counter()-start)*1000,1))
 def evaluate(self):
    targets=read('targets');out=[]
    for mode in ['TF-IDF','Porter','BM25','Semantic','Hybrid']:
        rows=[]
        for q,target in targets:
            ids=[i for i,_ in self.rank(q,mode)[0][:10]]
            rank=ids.index(target)+1 if target in ids else 0
            rows.append(dict(q=q,target=self.titles[target],rank=rank))
        ranks=[r['rank'] for r in rows];hit=sum(bool(r) for r in ranks)/len(rows);rr=sum(1/r for r in ranks if r)/len(rows)
        out.append(dict(mode=mode,precision=hit/10,recall=hit,p5=sum(0<r<=5 for r in ranks)/len(rows)/5,MAP=rr,MRR=rr,rows=rows))
    return out
