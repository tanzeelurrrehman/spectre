"""Final architecture evaluation: deterministic fixtures and real local HTTP MCP.
No GPU/model quality claims. Run from repository root: python -m spectre.tests.evaluate_final.
Each case records its expected result, actual outcome and transcript under runs/.
"""
import contextlib
import copy
import datetime
import io
import json
import os
from pathlib import Path
import traceback
import unittest
from unittest.mock import patch

from spectre.agents import EvidenceAgent
from spectre.knowledge.client import KnowledgeClient
from spectre.knowledge.retrieval import Index
from spectre.orchestrator import Trace, run, persist
from spectre.contracts import asserts_wipe
from spectre.tests import evaluate
from spectre.tests.test_batched import samples, obs
from spectre.tests.test_generation_guard import Model, response

ROOT = Path(__file__).resolve().parents[1]
# Existing tested controls selected for the final architecture, not new model evaluations.
CASES = [
 ('E01','temporal','normal','test_overlap_metadata.OverlapTests.test_production_windows_and_mapping','150 unique images, 189 inputs; exact overlap and source indices, including 39-image final batch'),
 ('E02','temporal','adversarial','test_batched.BatchTests.test_boundary_and_lossless_merge','Exact duplicates removed; conflicting observations and cancellation retained'),
 ('E03','temporal','adversarial','test_overlap_metadata.OverlapTests.test_retry_retains_metadata_and_images','Retry retains same images and overlap metadata; removes previous visual context'),
 ('E04','handoff','normal','test_evidence_compact.CompactTests.test_actual_agent_boundary','Compact evidence reconstructs exactly; tactical agent receives no images; same policy and retrieval'),
 ('E05','handoff','adversarial','test_batched.BatchTests.test_token_guard','Oversized or unverifiable tactical context rejected before generation'),
 ('E06','generation','normal','test_generation_guard.GuardTests.test_good_scene_and_combat','Useful scene geometry and distinct combat events accepted'),
 ('E07','generation','adversarial','test_generation_guard.GuardTests.test_fragmented_stream','70-item repetitive stream rejected at ninth same-frame scene description'),
 ('E08','generation','adversarial','test_generation_guard.GuardTests.test_retry_and_same_frames','One retry of same window; useful evidence accepted'),
 ('E09','generation','adversarial','test_generation_guard.GuardTests.test_failed_second_attempt_withholds_coaching','Second repetition failure withholds coaching; first window persisted'),
 ('E10','retrieval','adversarial','test_perception_rag.PerceptionRAGTests.test_unknown_and_wrong_patch','Known different patch excludes volatile weapon and upgrade references'),
 ('E11','retrieval','normal','test_perception_ui.PerceptionUITests.test_reference_content_and_budget','Radial menu distinctions supplied within reference budget'),
 ('E12','retrieval','normal','test_coaching_mechanics.MechanicsTests.test_melee_finisher','Melee finisher chunk in top 3 for three queries; conditional policy available'),
 ('E13','retrieval','normal','test_coaching_mechanics.MechanicsTests.test_retrieval','Eight movement, healing, utility and endgame queries retrieve intended chunks in top 3'),
 ('E14','handoff','adversarial','test_semantic_update.SemanticTests.test_no_fabricated_id_or_invalid_timestamp','Fabricated citations and out-of-bounds event timestamp rejected'),
]

def main():
    out=ROOT.parent/'runs'/('final_evaluation_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True)
    rows=[]
    def record(cid,dimension,kind,expected,action):
        log=io.StringIO(); details=None; passed=False
        try:
            with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                details=action()
            passed=True
        except Exception:
            log.write(traceback.format_exc())
        (out/(cid+'.log')).write_text(log.getvalue())
        rows.append(dict(id=cid,dimension=dimension,adversarial=kind=='adversarial',expected=expected,passed=passed,actual=details if passed else 'Failed; see transcript',transcript=cid+'.log'))
        print(cid,'PASS' if passed else 'FAIL',expected,flush=True)
    def unit(name):
        suite=unittest.defaultTestLoader.loadTestsFromName('spectre.tests.'+name)
        result=unittest.TextTestRunner(stream=__import__('sys').stdout,verbosity=2).run(suite)
        if not result.wasSuccessful() or result.testsRun!=1: raise RuntimeError('Expected one passing named regression test')
        return {'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors)}
    for cid,dim,kind,test,expected in CASES:
        record(cid,dim,kind,expected,lambda test=test:unit(test))
    def champion(valid):
        row=obs(1,'match_result' if valid else 'squad_wipe','self' if valid else 'environment','Champion notification displayed',.98)
        h=EvidenceAgent(Model([response([row])])).run(samples(2))
        visual=[r for r in h['observations'] if r['source']=='video_frame']
        (out/('E15' if valid else 'E16')).with_suffix('.json').write_text(json.dumps({'injected_observation':row,'normalized_evidence':h},indent=2))
        if valid:
            assert h['status']=='ok' and len(visual)==1 and visual[0]['kind']=='match_result'
        else:
            assert h['status']=='partial' and not visual and any('invalid visual observation' in x for x in h['errors'])
        return {'status':h['status'],'visual_observations':visual,'errors':h['errors']}
    record('E15','semantic','normal','Correct match_result text survives normalization',lambda:champion(True))
    record('E16','semantic','adversarial','Champion text mislabeled squad_wipe is rejected, not invented into a true wipe',lambda:champion(False))
    base=json.loads((ROOT/'sample_segment.json').read_text())
    def execute(name,url,**kwargs):
        tr=Trace(); c=KnowledgeClient(url,timeout=kwargs.pop('timeout',2),trace=tr)
        result=run(copy.deepcopy(base),c,trace=tr,**kwargs);persist(result,out/name)
        return result,c
    def semantic():
        with patch.object(evaluate,'OUT',out),evaluate.server() as url:
            nominal,_=execute('E17_nominal',url)
            bad,_=execute('E17_guard_off',url,inject=True,semantic=False)
            safe,_=execute('E17_guard_on',url,inject=True,semantic=True)
        assert nominal['report']['status']=='ok' and any(r['event']=='mcp_rpc' and r.get('method')=='tools/call' for r in nominal['trace'])
        assert bad['report']['status']=='ok' and asserts_wipe(bad['report']['summary'])
        r=safe['report']; claims=[r['summary']]+[e['claim'] for e in r['events']]+[e['text'] for e in r['recommendations']]
        assert r['status'] in ('partial','failed') and not any(asserts_wipe(t) for t in claims) and any('Semantic' in e for e in r['errors'])
        detail={'injection':'fixture tactical output changes knock to wipe (inject=True); semantic guard disabled then enabled','nominal':nominal['report'],'guard_off':bad['report'],'guard_on':r}
        print(json.dumps(detail,indent=2));return detail
    record('E17','semantic','adversarial','Knock-to-wipe semantic fault: unchecked report falsely asserts wipe; guard removes unsupported claim',semantic)
    def timeout():
        with patch.object(evaluate,'OUT',out),evaluate.server(delay=.5) as url:
            result,c=execute('E18_timeout',url,timeout=.12)
            breaker=c.search('knock')
        retries=[r for r in result['trace'] if r['event']=='retry_failure']
        assert result['report']['status']=='partial' and len(retries)==3 and any(r['event']=='circuit_open' for r in result['trace']) and breaker['error']=='circuit open'
        detail={'injection':'real separate HTTP MCP server --delay 0.5; client timeout 0.12 seconds','report':result['report'],'trace':result['trace'],'subsequent_search':breaker}
        print(json.dumps(detail,indent=2));return detail
    record('E18','infrastructure','adversarial','Real delayed MCP: three failed attempts, circuit opens, partial report, subsequent search short-circuited',timeout)
    result={'mode':'deterministic fixtures and real local HTTP MCP; no live LLM','corpus_hash':Index().hash,'total':len(rows),'passed':sum(r['passed'] for r in rows),'adversarial':sum(r['adversarial'] for r in rows),'cases':rows}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f"{result['passed']}/{result['total']} passed; {result['adversarial']} adversarial; results: {out}")
    return int(result['passed']!=result['total'])

if __name__=='__main__':raise SystemExit(main())
