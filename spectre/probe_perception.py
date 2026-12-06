"""Run one previously saved Agent A window with full perception and compact state; never modify the source run."""
import argparse
import json
import os
from pathlib import Path
from .agents import EvidenceAgent
from .llm_client import LocalModel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--batch',required=True,type=int)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--profile',choices=('full','legacy'),default='full',help='legacy is an alias for full; focused is removed')
    p.add_argument('--model',default=os.getenv('SPECTRE_MODEL'))
    p.add_argument('--endpoint',default=os.getenv('SPECTRE_ENDPOINT','http://127.0.0.1:8080/v1'))
    p.add_argument('--timeout',type=float,default=3600)
    p.add_argument('--max-tokens',type=int,default=4096)
    p.add_argument('--without-previous',action='store_true',help='Probe current images without previous visual context; not the original initial request.')
    p.add_argument('--previous-segment',type=Path,help='Optional saved prior segment JSON to seed verified overlap.')
    p.add_argument('--previous-handoff',type=Path,help='Optional saved prior validated evidence JSON to seed verified overlap.')
    a=p.parse_args()
    if bool(a.previous_segment)!=bool(a.previous_handoff):p.error('provide both previous-segment and previous-handoff')
    if a.without_previous and a.previous_segment:p.error('cannot seed a previous window with --without-previous')
    if not a.model:p.error('set SPECTRE_MODEL or --model')
    if not a.run.is_dir():p.error('source run missing')
    matches=list(a.run.rglob(f'batch_{a.batch:04d}/segment.json'))
    if len(matches)!=1:p.error(f'expected one saved batch segment, found {len(matches)}')
    source=matches[0]; segment=json.loads(source.read_text())
    prev=None if a.without_previous else json.loads(source.with_name('previous_visual.json').read_text())
    for f in segment['frames']:
        if not Path(f['path']).is_file():p.error('image missing: '+f['path'])
    if a.out.resolve().is_relative_to(a.run.resolve()):p.error('output must be outside source run')
    a.out.mkdir(parents=True,exist_ok=False)
    def save(name,obj): (a.out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    os.environ['SPECTRE_EVIDENCE_THINKING']='off'
    os.environ['SPECTRE_EVIDENCE_OUTPUT_CAP']=str(a.max_tokens)
    os.environ['SPECTRE_DEBUG_DIR']=str(a.out.resolve()/'model_debug')
    save('source.json',{'source_segment':str(source.resolve()),'batch':a.batch,'profile':'full','model':a.model,'images':len(segment['frames']),'previous_visual':not a.without_previous,'max_tokens':a.max_tokens})
    model=LocalModel(a.endpoint,a.model,a.timeout,a.max_tokens);agent=EvidenceAgent(model)
    if a.previous_segment:
        from .contracts import evidence
        ps=json.loads(a.previous_segment.read_text()); ph=json.loads(a.previous_handoff.read_text())
        ph=evidence(ph,ps['segment_id'],ps['start_s'],ps['end_s'])
        agent.temporal_memory.commit(ps,ph)
    try:
        h=agent.run(segment,previous_visual=prev)
        save('evidence.json',h)
        result={'status':h['status'],'visual_observations':sum(o['source']=='video_frame' for o in h['observations']),'observations':len(h['observations']),'out':str(a.out)}
    except Exception as exc:
        result={'status':'failed','error':f'{type(exc).__name__}: {exc}','out':str(a.out)}
    finally:
        save('attempts.json',agent.last_attempts)
        if agent.last_candidate is not None:save('raw_visual.json',agent.last_candidate)
    save('result.json',result);print(json.dumps(result,indent=2))
    return int(result['status']=='failed')

if __name__=='__main__':raise SystemExit(main())
