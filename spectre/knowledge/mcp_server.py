"""Minimal MCP 2025-03-26 stateless Streamable HTTP server, JSON response mode.
No SDK dependency. The separate client uses initialize, initialized, tools/list, tools/call.
"""
import argparse,json,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from .retrieval import Index
VERSION='2025-03-26'
TOOL={'name':'search_apex_knowledge','description':'Read-only retrieval from a patch-scoped local Apex corpus.','inputSchema':{'type':'object','properties':{'query':{'type':'string','maxLength':512},'categories':{'type':'array','items':{'type':'string'}},'top_k':{'type':'integer','minimum':1,'maximum':6},'patch':{'type':'string'}},'required':['query'],'additionalProperties':False},'annotations':{'readOnlyHint':True,'destructiveHint':False,'idempotentHint':True,'openWorldHint':False}}
class Handler(BaseHTTPRequestHandler):
    def send(self,code,data=None):
        b=json.dumps(data).encode() if data is not None else b''; self.send_response(code); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(b))); self.end_headers()
        try: self.wfile.write(b)
        except (BrokenPipeError,ConnectionResetError): pass
    def do_GET(self): self.send(405)
    def do_DELETE(self): self.send(405)
    def do_POST(self):
        if self.path!='/mcp': return self.send(404)
        if self.headers.get('Origin') or self.headers.get('Host','').split(':')[0] not in ('127.0.0.1','localhost'): return self.send(403)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=16000: raise ValueError('request size')
            q=json.loads(self.rfile.read(size))
            if not isinstance(q,dict) or q.get('jsonrpc')!='2.0': raise ValueError('RPC envelope')
            m=q['method']; p=q.get('params',{})
            if not isinstance(p,dict): raise ValueError('RPC parameters')
        except Exception: return self.send(400)
        if 'id' not in q: return self.send(202)
        def reply(result): return self.send(200,{'jsonrpc':'2.0','id':q['id'],'result':result})
        def err(code,msg): return self.send(200,{'jsonrpc':'2.0','id':q['id'],'error':{'code':code,'message':msg}})
        if m=='initialize': return reply({'protocolVersion':VERSION,'capabilities':{'tools':{}},'serverInfo':{'name':'spectre-knowledge','version':'1.0'}})
        if m=='ping': return reply({})
        if m=='tools/list': return reply({'tools':[TOOL]})
        if m!='tools/call': return err(-32601,'method not found')
        if p.get('name')!=TOOL['name']: return err(-32602,'tool denied')
        a=p.get('arguments',{}); allowed={'query','categories','top_k','patch'}
        if not isinstance(a,dict) or 'query' not in a or set(a)-allowed: return err(-32602,'invalid arguments')
        if self.server.delay: time.sleep(self.server.delay)
        out=self.server.index.search(**a)
        return reply({'content':[{'type':'text','text':json.dumps(out)}],'isError':out['status'] in ('invalid','unavailable')})
def serve(port=8765,delay=0):
    s=ThreadingHTTPServer(('127.0.0.1',port),Handler); s.index=Index(); s.delay=delay; print(f'MCP ready 127.0.0.1:{port}/mcp; {len(s.index.rows)} chunks',flush=True); s.serve_forever()
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--port',type=int,default=8765); p.add_argument('--delay',type=float,default=0); a=p.parse_args(); serve(a.port,a.delay)
