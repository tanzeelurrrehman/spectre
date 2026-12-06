"""Compare evidence representations on one saved run. No inference or MCP requests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request
from .agents import T_PROMPT
from .evidence_compact import build_tactical_data, canonical, unpack_evidence
from .evidence_columnar import run_column_count


def measure(run, policy_path, endpoint=None, context_size=262144, generation_budget=20000):
    s = json.loads((run/'input/segment.json').read_text())
    h = json.loads((run/'result/evidence.json').read_text())
    k = json.loads((run/'result/retrieval.json').read_text())
    policy = json.loads(policy_path.read_text())
    def digest(obj): return hashlib.sha256(canonical(obj).encode('utf-8')).hexdigest()
    def count(text):
        url = endpoint.rstrip('/').removesuffix('/v1') + '/tokenize'
        headers = {'Content-Type':'application/json'}
        if os.getenv('SPECTRE_API_KEY'): headers['Authorization']='Bearer '+os.environ['SPECTRE_API_KEY']
        req = urllib.request.Request(url,json.dumps({'content':text,'add_special':False}).encode(),headers)
        with urllib.request.urlopen(req, timeout=120) as r: tokens = json.load(r)['tokens']
        if not isinstance(tokens,list): raise ValueError('invalid tokenizer response')
        return len(tokens)
    result = {'run':str(run.resolve()),'observations':len(h['observations']),
              'hud_observations':sum(o.get('source')=='hud_extractor' for o in h['observations']),
              'evidence_sha256':digest(h),'retrieval_sha256':digest(k),'policy_sha256':digest(policy),
              'context_size':context_size,'generation_budget':generation_budget,'formats':{}}
    system_tokens = count(T_PROMPT) if endpoint else None
    for mode in ('full','compact','columnar_legacy','columnar'):
        data = build_tactical_data(h,k,policy,s.get('patch','unknown'),
                                   'columnar' if mode=='columnar_legacy' else mode,
                                   rle=(mode=='columnar'))
        if canonical(unpack_evidence(data['evidence'])) != canonical(h): raise ValueError('round-trip failed')
        if data['retrieved_untrusted_data'] != k['chunks'] or data['user_tactical_policy'] != policy: raise ValueError('knowledge changed')
        text = json.dumps(data,ensure_ascii=False)
        actual = 'columnar' if 'hud_columns' in data['evidence'] else 'compact' if 'hud_observations' in data['evidence'] else 'full'
        m = {'format_actual':actual,'json_bytes':len(text.encode('utf-8')),'roundtrip':'ok','exact_rle_columns':run_column_count(data['evidence'])}
        if endpoint:
            m['text_tokens'] = system_tokens+count(text)
            m['required_context'] = m['text_tokens']+1024+generation_budget
            m['fits_context'] = m['required_context']<=context_size
        result['formats'][mode] = m
    full,compact,columnar = (result['formats'][mode] for mode in ('full','compact','columnar'))
    for m in result['formats'].values():
        m['byte_reduction_vs_full_pct'] = round(100*(1-m['json_bytes']/full['json_bytes']),2)
    columnar['byte_reduction_vs_compact_pct'] = round(100*(1-columnar['json_bytes']/compact['json_bytes']),2)
    legacy = result['formats']['columnar_legacy']
    columnar['byte_reduction_vs_legacy_columnar_pct'] = round(100*(1-columnar['json_bytes']/legacy['json_bytes']),2)
    if endpoint:
        columnar['token_reduction_vs_legacy_columnar_pct'] = round(100*(1-columnar['text_tokens']/legacy['text_tokens']),2)
        columnar['token_reduction_vs_compact_pct'] = round(100*(1-columnar['text_tokens']/compact['text_tokens']),2)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--policy',type=Path,default=Path(__file__).parent/'knowledge/user_policy.json')
    p.add_argument('--tokenize',action='store_true',help='Use llama.cpp /tokenize only; no model generation')
    p.add_argument('--endpoint',default=os.getenv('SPECTRE_ENDPOINT','http://127.0.0.1:8080/v1'))
    p.add_argument('--context-size',type=int,default=262144)
    p.add_argument('--max-tokens',type=int,default=20000)
    a = p.parse_args()
    print(json.dumps(measure(a.run,a.policy,a.endpoint if a.tokenize else None,a.context_size,a.max_tokens),indent=2))

if __name__=='__main__': main()
