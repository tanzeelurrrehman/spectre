import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from spectre.contracts import report,finalize_report,ContractError,asserts_wipe
from spectre.orchestrator import run,persist
from spectre.revalidate_tactical import main as revalidate
from spectre.replay_tactical import main as replay


def obs(id,kind,t,value=True,confidence=.95):
    return dict(evidence_id=id,kind=kind,subject='enemy',timestamp_s=t,value=value,confidence=confidence,source='operator_label',frame_index=None)


def evidence_rows(wipes=1):
    return dict(schema_version='1.0',segment_id='input',status='ok',unknowns=[],errors=[],observations=[obs('knock','enemy_knocked',2),obs('hp','health',3,5)]+[obs(f'wipe{i}','squad_wipe',8+i) for i in range(wipes)])


def candidate():
    return dict(schema_version='1.0',segment_id='input',status='ok',summary='A squad wipe followed the fight.',events=[dict(claim='The push led to a squad wipe.',timestamp_s=2,evidence_ids=['knock'],confidence=.92),dict(claim='Health low.',timestamp_s=3,evidence_ids=['hp'],confidence=.9)],recommendations=[dict(text='Use cover.',evidence_ids=['hp'],knowledge_chunk_ids=['heal'],confidence=.9)],uncertainties=[],errors=[])

K=[{'chunk_id':'heal','text':'Heal behind cover.'}]

class SemanticTests(unittest.TestCase):
    def test_single_wipe_citation_repair(self):
        c=candidate();h=evidence_rows();before=copy.deepcopy((c,h,K));self.assertRaisesRegex(ContractError,'wipe citation',report,c,h,K,0,10)
        r=finalize_report(c,h,K,0,10);self.assertEqual(r['status'],'partial');self.assertEqual(r['events'][0]['evidence_ids'],['knock','wipe0']);self.assertEqual(r['events'][0]['timestamp_s'],2);self.assertEqual(r['events'][0]['claim'],c['events'][0]['claim']);self.assertEqual(r['recommendations'],c['recommendations']);self.assertIn('causal attribution not independently validated',r['errors'][0]);self.assertEqual((c,h,K),before);report(r,h,K,0,10)
    def test_no_wipe_retains_other_items(self):
        r=finalize_report(candidate(),evidence_rows(0),K,0,10);self.assertEqual(r['status'],'partial');self.assertEqual([e['claim'] for e in r['events']],['Health low.']);self.assertEqual(len(r['recommendations']),1);self.assertFalse(asserts_wipe(r['summary']));report(r,evidence_rows(0),K,0,10)
    def test_multiple_or_conflicting_or_earlier_wipe(self):
        conflicting=evidence_rows();conflicting['observations'].append(obs('negative','squad_wipe',7,False))
        earlier=evidence_rows();earlier['observations'][-1]['timestamp_s']=1
        for h in (evidence_rows(2),conflicting,earlier):
            r=finalize_report(candidate(),h,K,0,10);self.assertEqual(r['status'],'partial');self.assertEqual(len(r['events']),1);self.assertFalse(asserts_wipe(r['summary']))
    def test_unknown_low_confidence_wipe_not_promoted(self):
        for value,confidence in [(True,.69),(False,.99),(None,.99)]:
            h=evidence_rows();h['observations'][-1].update(value=value,confidence=confidence);r=finalize_report(candidate(),h,K,0,10);self.assertEqual(len(r['events']),1)
    def test_correct_citation_unchanged(self):
        c=candidate();c['events'][0]['evidence_ids'].append('wipe0');self.assertEqual(finalize_report(c,evidence_rows(),K,0,10),c)
    def test_all_unsupported_failed(self):
        c=candidate();c['events']=c['events'][:1];c['recommendations']=[];r=finalize_report(c,evidence_rows(0),K,0,10);self.assertEqual(r['status'],'failed');self.assertFalse(r['events']);self.assertFalse(asserts_wipe(r['summary']))
    def test_no_fabricated_id_or_invalid_timestamp(self):
        c=candidate();c['events'][0]['evidence_ids']=['fake'];self.assertRaises(ContractError,finalize_report,c,evidence_rows(),K,0,10)
        c=candidate();c['events'][0]['timestamp_s']=1;self.assertRaises(ContractError,finalize_report,c,evidence_rows(),K,0,10)
        c=candidate();c['recommendations'][0]['knowledge_chunk_ids']=['fake'];self.assertRaises(ContractError,finalize_report,c,evidence_rows(),K,0,10)
    def test_recommendation_wipe_not_auto_repaired(self):
        c=candidate();c['recommendations'][0]['text']='Following the squad wipe, heal.';r=finalize_report(c,evidence_rows(),K,0,10);self.assertFalse(r['recommendations']);self.assertEqual(len(r['events']),2);self.assertTrue(any('recommendations[1]' in e for e in r['errors']))
    def test_negated_or_unconfirmed_wipe(self):
        c=candidate();c['summary']='Squad wipe status unknown.';c['events'][0]['claim']='Squad wipe status unknown.';r=finalize_report(c,evidence_rows(0),K,0,10);self.assertEqual(r,c)
    def test_guard_disabled_unchanged(self):
        c=candidate();self.assertEqual(finalize_report(c,evidence_rows(0),K,0,10,False),c)
    def test_live_orchestration_retains_candidate_and_raw(self):
        h=evidence_rows();c=candidate();k={'status':'ok','chunks':K};s={'segment_id':'input','start_s':0,'end_s':10,'observations':h['observations']}
        raw={key:c[key] for key in ('status','summary','events','recommendations','uncertainties','errors')}
        class Model:
            def generate(self,*a,**kw):return raw
        with patch('spectre.agents.retrieve_for_model',return_value=k):out=run(s,None,tactical=Model())
        self.assertEqual(out['report']['status'],'partial');self.assertEqual(out['candidate_report'],c);self.assertEqual(out['raw_candidate'],raw)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'result';persist(out,p);self.assertEqual(json.loads((p/'candidate_report.json').read_text()),c);self.assertEqual(json.loads((p/'raw_candidate.json').read_text()),raw)
    def test_replay_and_offline_revalidation(self):
        h=evidence_rows();c=candidate();raw={key:c[key] for key in ('status','summary','events','recommendations','uncertainties','errors')}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);src=p/'run';(src/'input').mkdir(parents=True);(src/'result').mkdir()
            for f,v in [('input/segment.json',{'segment_id':'input','start_s':0,'end_s':10}),('result/evidence.json',h),('result/retrieval.json',{'status':'ok','chunks':K})]: (src/f).write_text(json.dumps(v))
            policy=p/'policy.json';policy.write_text('[]');out=p/'replay';offline=p/'offline'
            with patch('sys.argv',['replay','--run',str(src),'--out',str(out),'--model','mock','--policy',str(policy)]),patch('spectre.replay_tactical.LocalModel.generate',return_value=raw):self.assertEqual(replay(),0)
            self.assertEqual(json.loads((out/'candidate_report.json').read_text()),c);self.assertEqual(json.loads((out/'raw_candidate.json').read_text()),raw)
            with patch('sys.argv',['revalidate','--run',str(src),'--candidate',str(out/'candidate_report.json'),'--out',str(offline)]):self.assertEqual(revalidate(),0)
            self.assertEqual(json.loads((out/'report.json').read_text()),json.loads((offline/'report.json').read_text()))

if __name__=='__main__':unittest.main()
