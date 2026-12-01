import argparse,datetime,json,time,uuid,os
from pathlib import Path
from .contracts import evidence,finalize_report,require,finite
from .agents import EvidenceAgent,TacticalAgent
from .knowledge.client import KnowledgeClient
from .llm_client import LocalModel
ROOT=Path(__file__).parent
class Trace:
    def __init__(self): self.rows=[]
    def __call__(self,event,**kwargs): self.rows.append(dict(ts=datetime.datetime.now(datetime.timezone.utc).isoformat(),event=event,**kwargs))
def run(segment,client,visual=None,tactical=None,trace=None,inject=False,semantic=True,policy=None,mode_override=None,batch_config=None):
    trace=trace or Trace(); seg=segment.get('segment_id','unknown'); start=segment.get('start_s',0); end=segment.get('end_s',0); t=time.monotonic(); k={'status':'not_attempted','chunks':[]}; h=None; agent=None; candidate=None
    mode='fixture_replay' if visual is None and tactical is None else 'model' if visual and tactical else 'mixed'
    mode=mode_override or ('batched_model' if batch_config is not None else mode)
    trace('run_start',mode=mode,segment_id=seg,patch=segment.get('patch','unknown'))
    def failed(err): return dict(schema_version='1.0',segment_id=seg,status='failed',summary='Coaching withheld: boundary validation or execution failed.',events=[],recommendations=[],uncertainties=['No validated tactical report'],errors=[err])
    try:
        require(isinstance(seg,str) and 0<len(seg)<=100 and finite(start) and finite(end) and 0<=start<=end and end-start<=(3600 if batch_config is not None else 120),'segment bounds')
        if batch_config is None:
            require(len(json.dumps(segment))<=128000,'segment input budget')
            h=evidence(EvidenceAgent(visual).run(segment),seg,start,end)
        else:
            from .batched import perceive
            require(visual is not None and tactical is not None,'batched mode requires both model stages')
            h=perceive(segment,visual,trace=trace,**batch_config)
        trace('evidence_validated',observations=len(h['observations']),status=h['status'])
        require(h['status']!='failed','evidence agent failed')
        agent=TacticalAgent(client,tactical,policy)
        r,k=agent.run(h,segment.get('patch','unknown'),inject); candidate=json.loads(json.dumps(r))
        trace('tactical_candidate',status=r.get('status'),summary=str(r.get('summary',''))[:500])
        r=finalize_report(r,h,k['chunks'],start,end,semantic)
        if k['status']!='ok':
            if r['status']=='ok':r['status']='partial'
            r['uncertainties']=list(dict.fromkeys(['Knowledge retrieval incomplete']+r['uncertainties']))[:64]
        trace('report_validated',status=r['status'],semantic_notes=[e for e in r['errors'] if e.startswith('Semantic ')])
    except KeyboardInterrupt:
        if agent is not None and agent.last_retrieval is not None:k=agent.last_retrieval
        trace('run_cancelled',reason='operator interrupt');r=failed('Operator cancelled inference; completed evidence retained')
    except Exception as e:
        if agent is not None and agent.last_retrieval is not None: k=agent.last_retrieval
        msg=f'{type(e).__name__}: {str(e)[:300]}' if type(e).__name__ in ('ContractError','ValueError','TimeoutError','JSONDecodeError') else type(e).__name__; trace('boundary_rejected',reason=msg); r=failed(msg)
    return {'mode':mode,'evidence':h,'retrieval':k,'report':r,'candidate_report':candidate,'raw_candidate':getattr(agent,'last_raw_candidate',None),'elapsed_ms':round((time.monotonic()-t)*1000,2),'trace':trace.rows}
def persist(out,path):
    path.mkdir(parents=True,exist_ok=False)
    for key in ('report','evidence','retrieval','candidate_report','raw_candidate'):
        if key in out:(path/(key+'.json')).write_text(json.dumps(out[key],indent=2)+'\n')
    (path/'trace.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in out['trace']))
    (path/'metrics.json').write_text(json.dumps({k:out[k] for k in ('mode','elapsed_ms')},indent=2)+'\n')
def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,required=True); p.add_argument('--mode',choices=['fixture','model'],required=True); p.add_argument('--mcp',default='http://127.0.0.1:8765/mcp'); p.add_argument('--endpoint',default=os.getenv('SPECTRE_ENDPOINT','http://127.0.0.1:8080/v1')); p.add_argument('--model',default=os.getenv('SPECTRE_MODEL')); p.add_argument('--tactical-model'); p.add_argument('--tactical-endpoint'); p.add_argument('--max-tokens',type=int,default=32768); p.add_argument('--timeout',type=float,default=1800); p.add_argument('--visual-max-tokens',type=int); p.add_argument('--tactical-max-tokens',type=int); p.add_argument('--visual-timeout',type=float); p.add_argument('--tactical-timeout',type=float); p.add_argument('--out',type=Path); p.add_argument('--policy',type=Path,default=ROOT/'knowledge'/'user_policy.json'); a=p.parse_args()
    s=json.loads(a.input.read_text()); tr=Trace(); c=KnowledgeClient(a.mcp,trace=tr); v=t=None
    if a.mode=='model':
        if not a.model:p.error('--model required in model mode')
        v=LocalModel(a.endpoint,a.model,a.visual_timeout if a.visual_timeout is not None else a.timeout,a.visual_max_tokens if a.visual_max_tokens is not None else a.max_tokens); t=LocalModel(a.tactical_endpoint or a.endpoint,a.tactical_model or a.model,a.tactical_timeout if a.tactical_timeout is not None else a.timeout,a.tactical_max_tokens if a.tactical_max_tokens is not None else a.max_tokens)
    policy=json.loads(a.policy.read_text()); require(isinstance(policy,list) and len(json.dumps(policy))<=24000,'policy budget')
    out=run(s,c,v,t,tr,policy=policy); path=a.out or ROOT.parent/'runs'/uuid.uuid4().hex[:12]; persist(out,path); print(json.dumps({'mode':out['mode'],'status':out['report']['status'],'report':str(path/'report.json')},indent=2)); return 1 if out['report']['status']=='failed' else 0
if __name__=='__main__': raise SystemExit(main())
