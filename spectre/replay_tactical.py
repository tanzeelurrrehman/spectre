"""Replay Agent B only from an existing gameplay run, using frozen evidence and RAG."""
import argparse
import json
import os
from pathlib import Path
from .agents import T_PROMPT, T_SCHEMA, tactical_body
from .contracts import evidence, finalize_report, require
from .evidence_compact import build_tactical_data
from .evidence_columnar import run_column_count
from .llm_client import LocalModel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True,help='gameplay run directory (contains input/ and result/)')
    p.add_argument('--format',choices=['full','compact','columnar'],default='compact')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',default=os.getenv('SPECTRE_MODEL'))
    p.add_argument('--endpoint',default=os.getenv('SPECTRE_ENDPOINT','http://127.0.0.1:8080/v1'))
    p.add_argument('--max-tokens',type=int,default=20000)
    p.add_argument('--timeout',type=float,default=3600)
    p.add_argument('--context-size',type=int,default=131072,help='tactical server context capacity for batched replay')
    p.add_argument('--policy',type=Path,default=Path(__file__).parent/'knowledge/user_policy.json')
    p.add_argument('--refresh-retrieval',action='store_true',help='Use current MCP corpus instead of original retrieval snapshot')
    p.add_argument('--mcp',default='http://127.0.0.1:8765/mcp')
    a=p.parse_args()
    if not a.model:p.error('set SPECTRE_MODEL or --model')
    s=json.loads((a.run/'input/segment.json').read_text())
    h=json.loads((a.run/'result/evidence.json').read_text())
    k=json.loads((a.run/'result/retrieval.json').read_text())
    policy=json.loads(a.policy.read_text())
    require(isinstance(policy,list),'policy must be a list')
    if 'sampling_fps' in s:
        from .batched import aggregate_contract
        aggregate_contract(h,s)
    else:evidence(h,s['segment_id'],s['start_s'],s['end_s'])
    require(h['status']!='failed' and isinstance(k.get('chunks'),list) and k.get('status')!='not_attempted','completed evidence and retrieval required')
    if a.refresh_retrieval:
        from .agents import retrieve_for_model
        from .knowledge.client import KnowledgeClient
        from .knowledge.retrieval import Index
        k=retrieve_for_model(KnowledgeClient(a.mcp),h,s.get('patch','unknown'))
        require(k['status']=='ok' and k.get('corpus_hash')==Index().hash,'Current MCP corpus unavailable or stale; restart MCP before replay')
    data=build_tactical_data(h,k,policy,s.get('patch','unknown'),a.format)
    a.out.mkdir(parents=True,exist_ok=False)
    def save(name,obj): (a.out/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
    save('input.json',data)
    save('retrieval.json',k)
    save('source.json',{'run':str(a.run.resolve()),'format_requested':a.format,'exact_rle_columns':run_column_count(data['evidence']),'format_actual':'columnar' if 'hud_columns' in data['evidence'] else ('compact' if 'hud_observations' in data['evidence'] else 'full'),'policy':str(a.policy.resolve()),'model':a.model,'note':('Evidence reused; retrieval refreshed via MCP; current policy; no VLM call.' if a.refresh_retrieval else 'Evidence and retrieval reused exactly; policy loaded from current file. No VLM or MCP call.'),'corpus_hash':k.get('corpus_hash')})
    model=LocalModel(a.endpoint,a.model,a.timeout,a.max_tokens)
    if 'sampling_fps' in s:model.text_context_limit=a.context_size
    raw=model.generate(T_PROMPT,data,schema=T_SCHEMA,stage='tactical')
    save('raw_candidate.json',raw)
    r=tactical_body(raw,h,k)
    save('candidate_report.json',r)
    try:
        r=finalize_report(r,h,k['chunks'],s['start_s'],s['end_s'],True)
        if k['status']!='ok':
            if r['status']=='ok':r['status']='partial'
            r['uncertainties']=list(dict.fromkeys(['Knowledge retrieval incomplete']+r['uncertainties']))[:64]
    except ValueError as exc:
        r=dict(schema_version='1.0',segment_id=h['segment_id'],status='failed',summary='Coaching withheld: boundary validation failed.',events=[],recommendations=[],uncertainties=['No validated tactical report'],errors=[str(exc)])
    save('report.json',r)
    print(json.dumps({'status':r['status'],'report':str(a.out/'report.json')},indent=2))
    return int(r['status']=='failed')

if __name__=='__main__':raise SystemExit(main())
