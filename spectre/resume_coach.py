"""Reprocess a saved visual model candidate, then execute real MCP and tactical inference.
This is a replay of recorded visual inference, not a new end-to-end video run.
"""
import argparse,json,os,uuid
from pathlib import Path
from .orchestrator import run,persist,Trace
from .knowledge.client import KnowledgeClient
from .llm_client import LocalModel
from .contracts import require
ROOT=Path(__file__).resolve().parent
class RecordedVisual:
    def __init__(self, candidate):self.candidate=candidate
    def generate(self, system,data,frames=(),**kwargs):return self.candidate

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--segment',required=True,type=Path);p.add_argument('--visual-candidate',required=True,type=Path)
    p.add_argument('--model',default=os.getenv('SPECTRE_MODEL'));p.add_argument('--endpoint',default=os.getenv('SPECTRE_ENDPOINT','http://127.0.0.1:8080/v1'));p.add_argument('--mcp',default='http://127.0.0.1:8765/mcp')
    p.add_argument('--max-tokens',type=int,default=8192);p.add_argument('--timeout',type=float,default=3600);p.add_argument('--out',type=Path);a=p.parse_args()
    if not a.model:p.error('set SPECTRE_MODEL or --model')
    s=json.loads(a.segment.read_text());body=json.loads(a.visual_candidate.read_text());meta=json.loads(a.visual_candidate.with_name('metadata.json').read_text())
    require(meta.get('stage')=='evidence' and meta.get('completed') is True and meta.get('finish_reason')=='stop','visual candidate must be completed evidence')
    require(meta.get('segment_id')==s.get('segment_id'),'candidate segment ID mismatch')
    policy=json.loads((ROOT/'knowledge/user_policy.json').read_text());tr=Trace();tr('visual_replay_source',segment=str(a.segment),candidate=str(a.visual_candidate),source_model=meta.get('model'),warning='operator must verify both files came from the same run; segment IDs alone are not globally unique')
    model=LocalModel(a.endpoint,a.model,a.timeout,a.max_tokens)
    out=run(s,KnowledgeClient(a.mcp,trace=tr),RecordedVisual(body),model,tr,policy=policy,mode_override='recorded_visual_live_tactical')
    path=a.out or ROOT.parent/'runs'/('resumed_'+uuid.uuid4().hex[:12]);persist(out,path);print(json.dumps({'status':out['report']['status'],'mode':out['mode'],'report':str(path/'report.json')},indent=2));return int(out['report']['status']=='failed')
if __name__=='__main__':raise SystemExit(main())
