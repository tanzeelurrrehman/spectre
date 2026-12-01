"""Optional real-model evaluation of prepared image segments; human review required."""
import argparse,json,datetime,os
from pathlib import Path
from spectre.llm_client import LocalModel
from spectre.orchestrator import Trace,run,persist
from spectre.knowledge.client import KnowledgeClient

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,action='append',required=True,help='Repeat for prepared segment.json files with actual images');p.add_argument('--model',default=os.getenv('SPECTRE_MODEL'));p.add_argument('--endpoint',default='http://127.0.0.1:8080/v1');p.add_argument('--mcp',default='http://127.0.0.1:8765/mcp');p.add_argument('--max-tokens',type=int,default=32768);p.add_argument('--timeout',type=float,default=1800);a=p.parse_args()
    if not a.model:p.error('set SPECTRE_MODEL or --model')
    m=LocalModel(a.endpoint,a.model,a.timeout,a.max_tokens);root=Path(__file__).resolve().parents[2]/'runs'/('model_eval_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));root.mkdir(parents=True);rows=[]
    policy=json.loads((Path(__file__).resolve().parents[1]/'knowledge/user_policy.json').read_text())
    for i,source in enumerate(a.input,1):
        s=json.loads(source.read_text());tr=Trace();c=KnowledgeClient(a.mcp,trace=tr);o=run(s,c,m,m,tr,policy=policy);persist(o,root/f'case_{i:03d}');rows.append({'input':str(source),'status':o['report']['status'],'requires_human_semantic_review':True});print(source,o['report']['status'],flush=True)
    (root/'review.json').write_text(json.dumps(rows,indent=2)+'\n');print('Review reports manually; statuses do not establish correctness:',root)
    return int(any(x['status']=='failed' for x in rows))
if __name__=='__main__':raise SystemExit(main())
