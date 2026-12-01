"""One-command short segment runner. Start llama.cpp and MCP separately."""
import argparse, json, os, subprocess, sys, uuid, math
from pathlib import Path
from spectre.hud_input import prepare
from spectre.batched import windows
from spectre.orchestrator import Trace,run,persist
from spectre.knowledge.client import KnowledgeClient
from spectre.llm_client import LocalModel
ROOT=Path(__file__).resolve().parent.parent

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--video',type=Path,required=True);p.add_argument('--start',type=float,required=True);p.add_argument('--duration',type=float,default=10);p.add_argument('--frames',type=int,help='legacy single-pass frame count (1–64); omit for batched sampling');p.add_argument('--width',type=int,default=1920);p.add_argument('--patch',default='unknown');g=p.add_mutually_exclusive_group(required=True);g.add_argument('--hud',type=Path);g.add_argument('--extract',action='store_true');p.add_argument('--model',default=os.getenv('SPECTRE_MODEL'));p.add_argument('--endpoint',default=os.getenv('SPECTRE_ENDPOINT','http://127.0.0.1:8080/v1'));p.add_argument('--tactical-model');p.add_argument('--tactical-endpoint');p.add_argument('--mcp',default='http://127.0.0.1:8765/mcp');p.add_argument('--max-tokens',type=int,default=32768);p.add_argument('--timeout',type=float,default=1800);p.add_argument('--visual-max-tokens',type=int);p.add_argument('--tactical-max-tokens',type=int);p.add_argument('--visual-timeout',type=float);p.add_argument('--tactical-timeout',type=float);p.add_argument('--out',type=Path);p.add_argument('--fps',type=float,help='batched sampling FPS (default 2)');p.add_argument('--batch-size',type=int,default=16);p.add_argument('--overlap',type=int,default=4);p.add_argument('--no-previous-context',action='store_true');p.add_argument('--context-size',type=int,default=131072,help='tactical server context capacity for batched runs');a=p.parse_args()
    if not a.model:p.error('set SPECTRE_MODEL or --model to exact server ID')
    batched=a.frames is None
    if not (math.isfinite(a.start) and math.isfinite(a.duration) and a.start>=0 and 0<a.duration<=(3600 if batched else 120)):p.error('invalid segment bounds')
    if not batched and (a.fps is not None or not 1<=a.frames<=64 or a.no_previous_context or a.batch_size!=16 or a.overlap!=4):p.error('--frames selects legacy single pass; do not combine with batching options')
    rate=(2.0 if a.fps is None else a.fps) if batched else None
    if batched:
        if not math.isfinite(rate) or not 0<rate<=10:p.error('FPS must be in (0,10]')
        try:plan=list(windows(math.ceil(a.duration*rate),a.batch_size,a.overlap))
        except ValueError as exc:p.error(str(exc))
        if a.context_size<=1024+(a.tactical_max_tokens if a.tactical_max_tokens is not None else a.max_tokens):p.error('tactical context too small for requested generation budget')
        print(f'[sampling] {rate:g} FPS; {plan[-1][1]} unique images; {len(plan)} batches; {sum(b-a for a,b in plan)} total image inputs',flush=True)
    path=a.out or ROOT/'runs'/('gameplay_'+uuid.uuid4().hex[:12]);path.mkdir(parents=True,exist_ok=False)
    hud=a.hud
    if a.extract:
        hud=path/'hud.json';subprocess.run([sys.executable,str(ROOT/'spectre'/'hud_extract.py'),'--video',str(a.video),'--output',str(hud),'--start',str(a.start),'--end',str(a.start+a.duration)]+(['--sample-fps',str(rate)] if batched else []),check=True)
    s=prepare(a.video,hud,a.start,a.duration,a.frames,path/'input',a.patch,a.width,sampling_fps=rate);tr=Trace();c=KnowledgeClient(a.mcp,trace=tr)
    policy=json.loads((ROOT/'spectre/knowledge/user_policy.json').read_text());
    if not isinstance(policy,list) or len(json.dumps(policy))>24000:raise ValueError('policy budget')
    v=LocalModel(a.endpoint,a.model,a.visual_timeout if a.visual_timeout is not None else a.timeout,a.visual_max_tokens if a.visual_max_tokens is not None else a.max_tokens);t=LocalModel(a.tactical_endpoint or a.endpoint,a.tactical_model or a.model,a.tactical_timeout if a.tactical_timeout is not None else a.timeout,a.tactical_max_tokens if a.tactical_max_tokens is not None else a.max_tokens)
    if batched:t.text_context_limit=a.context_size
    config=dict(directory=path/'batches',size=a.batch_size,overlap=a.overlap,carry=not a.no_previous_context) if batched else None
    out=run(s,c,v,t,tr,policy=policy,batch_config=config);persist(out,path/'result');print(json.dumps({'status':out['report']['status'],'report':str(path/'result/report.json')},indent=2));return int(out['report']['status']=='failed')
if __name__=='__main__':raise SystemExit(main())
