"""Offline hybrid BM25 + corpus-trained LSA embeddings, with explicit entity boosts."""
import collections, hashlib, json, math, re, time
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
ROOT = Path(__file__).parent
TOKEN = re.compile(r'[a-z0-9]+')
INJECTION = re.compile(r'ignore (all |any |previous |prior |the )*(instructions|rules)|system prompt|<\s*/?system\b|\b(?:execute|call) (?:the |a )?tool|reveal (?:the )?(?:secret|password)',re.I)
def clean(s):
    return ' '.join(''.join(c for c in s if c.isprintable() or c.isspace()).split())
def tokens(s): return TOKEN.findall(s.lower())
def digest(rows): return hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
class Index:
    def __init__(self, root=ROOT/'corpus'):
        raw=[]
        for f in sorted(Path(root).glob('*.json')):
            raw.extend(json.loads(f.read_text()))
        self.rows=[]; self.rejected=[]; ids=set()
        for r in raw:
            try:
                if not (set(['id','category','title','text','entities','aliases','patch_scope','source_type','version','kind']) <= r.keys()): raise ValueError("validation failed")
                if not (r['id'] not in ids and re.fullmatch(r'[a-z0-9_.-]{1,100}',r['id'])): raise ValueError("validation failed")
                if not (all(isinstance(r[k],str) and len(r[k])<=1800 for k in ('title','text','category','patch_scope'))): raise ValueError("validation failed")
                if not (all(isinstance(r[k],list) and len(r[k])<=40 and all(isinstance(v,str) and len(v)<=120 for v in r[k]) for k in ('entities','aliases'))): raise ValueError("validation failed")
                if r['source_type']=='user_tactical_policy':
                    if not (r.get('source_ref') and r.get('kind')=='heuristic'): raise ValueError('missing author provenance')
                elif r['source_type']=='catalog_snapshot':
                    if not (str(r.get('source_url') or '').startswith('https://') and r.get('source_ref') and r.get('kind')=='reference'): raise ValueError('missing catalog provenance')
                elif not (r['patch_scope']=='patch_independent' or (str(r.get('source_url') or '').startswith('https://') and r.get('verified_at'))): raise ValueError('validation failed')
                if not (not INJECTION.search(json.dumps(r,ensure_ascii=False))): raise ValueError("validation failed")
            except (ValueError,AssertionError,TypeError,AttributeError,KeyError):
                self.rejected.append(r.get('id','invalid') if isinstance(r,dict) else 'invalid'); continue
            ids.add(r['id']); self.rows.append({**r,'title':clean(r['title']),'text':clean(r['text'])})
        if len(self.rows)<3: raise ValueError('at least three approved chunks required')
        self.hash=digest(self.rows)
        docs=[' '.join([r['title'],r['text'],*r['entities'],*r['aliases']]) for r in self.rows]
        self.counts=[collections.Counter(tokens(x)) for x in docs]; self.lengths=[sum(c.values()) for c in self.counts]; self.avg=sum(self.lengths)/len(docs)
        self.df=collections.Counter(t for c in self.counts for t in c)
        self.vec=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,token_pattern=r'(?u)\b\w+\b')
        x=self.vec.fit_transform(docs); self.svd=TruncatedSVD(n_components=min(32,x.shape[0]-1,x.shape[1]-1),random_state=42)
        self.emb=normalize(self.svd.fit_transform(x)); self.dim=self.emb.shape[1]
    def search(self,query,categories=None,top_k=5,patch='unknown'):
        start=time.perf_counter()
        def result(status,chunks=[],error=None): return dict(status=status,chunks=chunks,query=query if isinstance(query,str) else '',latency_ms=round((time.perf_counter()-start)*1000,3),error=error,corpus_hash=self.hash)
        if not isinstance(query,str) or not 1<=len(query)<=512 or INJECTION.search(query) or type(top_k)!=int or not 1<=top_k<=6 or not isinstance(patch,str) or len(patch)>64 or (categories is not None and (not isinstance(categories,list) or len(categories)>12 or any(not isinstance(c,str) or len(c)>40 for c in categories))): return result('invalid',error='invalid or unsafe query')
        qt=set(tokens(query)); qnorm=' '+' '.join(tokens(query))+' '; n=len(self.rows)
        if not qt or not qt.intersection(self.df): return result('not_found')
        dense= (self.emb @ normalize(self.svd.transform(self.vec.transform([query])))[0]).tolist()
        scores=[]
        stop={'the','a','is','to','of','and','in','on','with','for','what','how','does','can','an','my','i','it','are','from','or','not','which','when','be','as','at','by','this','do','you'}
        informative=qt-stop
        for i,r in enumerate(self.rows):
            if categories and r['category'] not in categories: continue
            if r['patch_scope'] not in ('patch_independent',patch): continue
            bm=0.
            for t in informative:
                f=self.counts[i].get(t,0); df=self.df.get(t,0)
                if f: bm+=math.log(1+(n-df+.5)/(df+.5))*f*2.2/(f+1.2*(.25+.75*self.lengths[i]/self.avg))
            aliases=[a for a in r['entities']+r['aliases'] if a.lower() not in {'support','controller','recon','skirmisher','assault'}]
            hits=sum(1 for a in aliases if ' '+' '.join(tokens(a))+' ' in qnorm)
            if bm<=0 and not hits: continue
            score=.62*(bm/(bm+5))+.28*max(0,dense[i])+.10*min(hits,3)/3
            if score>=.12: scores.append((score,r['id'],r))
        chunks=[]; budget=6000
        for score,_,r in sorted(scores,key=lambda s:(-s[0],s[1]))[:top_k]:
            c={k:r.get(k) for k in ('title','text','category','entities','source_url','source_type','source_ref','source_date','verified_at','patch_scope','kind')}; c.update(chunk_id=r['id'],score=round(score,5)); size=len(json.dumps(c))
            if size>budget: continue
            chunks.append(c); budget-=size
        return result('ok' if chunks else 'not_found',chunks)
if __name__=='__main__':
    i=Index(); (ROOT/'index.json').write_text(json.dumps({'corpus_hash':i.hash,'count':len(i.rows),'rejected':i.rejected,'embedding':'TF-IDF + TruncatedSVD LSA','dimensions':i.dim,'ids':[r['id'] for r in i.rows]},indent=2)+'\n'); print(i.hash,len(i.rows),i.rejected)
