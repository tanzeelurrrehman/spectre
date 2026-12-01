import json,time,random,urllib.request,urllib.error
from .mcp_server import TOOL,VERSION
class ProtocolError(Exception): pass
class KnowledgeClient:
    def __init__(self,url='http://127.0.0.1:8765/mcp',timeout=2,trace=lambda *a,**k:None):
        self.url=url; self.timeout=timeout; self.trace=trace; self.seq=0; self.failures=0; self.open_until=0; self.ready=False
    def rpc(self,method,params=None,notification=False):
        self.seq+=1; q={'jsonrpc':'2.0','method':method,'params':params or {}}
        if not notification:q['id']=self.seq
        t=time.monotonic(); req=urllib.request.Request(self.url,json.dumps(q).encode(),{'Content-Type':'application/json','Accept':'application/json, text/event-stream','MCP-Protocol-Version':VERSION})
        try:
            with urllib.request.urlopen(req,timeout=self.timeout) as r: b=r.read(200001)
            if len(b)>200000: raise ProtocolError('oversize response')
            if notification: return
            out=json.loads(b)
            if out.get('id')!=self.seq or out.get('jsonrpc')!='2.0' or 'error' in out: raise ProtocolError('invalid RPC response')
            self.trace('mcp_rpc',method=method,request_id=self.seq,ms=round((time.monotonic()-t)*1000,2)); return out['result']
        except Exception as e:
            self.trace('mcp_error',method=method,error=type(e).__name__,request_id=self.seq); raise
    def connect(self):
        r=self.rpc('initialize',{'protocolVersion':VERSION,'capabilities':{},'clientInfo':{'name':'spectre','version':'1.0'}})
        if r['protocolVersion']!=VERSION: raise ProtocolError('protocol mismatch')
        self.rpc('notifications/initialized',notification=True)
        if self.rpc('tools/list')['tools']!=[TOOL]: raise ProtocolError('unexpected tool metadata')
        self.ready=True
    def search(self,query,**kwargs):
        def unavailable(reason): return {'status':'unavailable','chunks':[],'query':query,'latency_ms':None,'error':reason}
        if time.monotonic()<self.open_until: self.trace('circuit_open'); return unavailable('circuit open')
        for attempt in range(3):
            try:
                if not self.ready:self.connect()
                r=self.rpc('tools/call',{'name':TOOL['name'],'arguments':{'query':query,**kwargs}})
                out=json.loads(r['content'][0]['text'])
                if not (out['status'] in ('ok','not_found','invalid','unavailable') and isinstance(out['chunks'],list) and len(out['chunks'])<=6): raise ValueError('retrieval response')
                from .retrieval import INJECTION
                for c in out['chunks']:
                    if not (isinstance(c,dict) and all(isinstance(c[k],str) for k in ('chunk_id','title','text','patch_scope')) and not INJECTION.search(json.dumps(c))): raise ValueError("validation failed")
                    if not (c['patch_scope'] in ('patch_independent',kwargs.get('patch','unknown'))): raise ValueError("validation failed")
                self.failures=0; self.trace('retrieved',status=out['status'],ids=[c['chunk_id'] for c in out['chunks']],corpus_hash=out.get('corpus_hash')); return out
            except urllib.error.HTTPError as e:
                if e.code not in (408,429,500,502,503,504): return unavailable('permanent HTTP error')
            except (OSError,urllib.error.URLError): pass
            except Exception: return unavailable('protocol or trust validation failure')
            self.ready=False; self.failures+=1; self.trace('retry_failure',attempt=attempt+1)
            if self.failures>=3: self.open_until=time.monotonic()+30; self.trace('circuit_open'); break
            if attempt<2: time.sleep(.1*2**attempt+random.uniform(0,.03))
        return unavailable('transport failure')
