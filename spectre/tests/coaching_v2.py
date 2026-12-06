"""Regression tests: mock model responses + real separate-process MCP; no real VLM."""
import copy,json,tempfile,unittest
from pathlib import Path
from spectre.agents import EvidenceAgent,tactical_body,retrieve_for_model,LEGENDS
from spectre.contracts import report,ContractError
from spectre.knowledge.client import KnowledgeClient
from spectre.knowledge.retrieval import Index
from spectre.orchestrator import run,Trace
from spectre.tests import evaluate

class MockVisual:
    def __init__(self,rows):self.rows=rows;self.data=None
    def generate(self,prompt,data,frames,**kwargs):
        self.data=data
        return {'schema_version':'wrong','segment_id':'wrong','status':'ok','observations':self.rows,'unknowns':[],'errors':[]}

class MockTactical:
    def generate(self,prompt,data,**kwargs):
        from spectre.evidence_compact import unpack_evidence
        h=unpack_evidence(data['evidence']); obs=h['observations']; self.data=data
        e=next(o for o in obs if o['kind']=='enemy_knocked')
        hp=next(o for o in obs if o['kind']=='health' and o['subject']=='self')
        k=next(c for c in data['retrieved_untrusted_data'] if c['chunk_id']=='coach.fight.heal.v1')
        return {'status':'ok','summary':'An enemy was knocked; squad wipe status undetermined.', 'events':[{'claim':'Enemy knocked','evidence_ids':[e['evidence_id']],'confidence':.8}], 'recommendations':[{'text':'If protected from enemy angles, heal behind cover before re-exposing.','evidence_ids':[hp['evidence_id']],'knowledge_chunk_ids':[k['chunk_id']],'confidence':.8},{'text':'Health is low; do not assume a safe window.','evidence_ids':[hp['evidence_id']],'knowledge_chunk_ids':[],'confidence':.8}], 'uncertainties':[],'errors':[]}

def segment():
    return {'segment_id':'input','start_s':540.,'end_s':550.,'patch':'unknown','frames':[{'path':'not_read_by_mock.jpg','frame_index':32400,'timestamp_s':540.}], 'hud':[{'timestamp_s':540.,'frame_index':32400,'screen':'gameplay','screen_confidence':.95,'field_confidence':{'self.legend':.91,'self.health':.91,'self.shield':.92,'teammate1.legend':.92,'teammate1.health':.91},'self':{'legend':'wattson','health':5,'shield':{'current':None}},'teammate1':{'legend':'banglore','health':100,'shield':{'current':75}},'teammate2':{'legend':None,'health':None,'shield':None}}]}

def visual_rows():return [{'frame':1,'kind':'enemy_knocked','subject':'enemy_1','value':True,'confidence':.9},{'frame':1,'kind':'player_downed','subject':'teammate1','value':True,'confidence':.85},{'frame':1,'kind':'cover','subject':'environment','value':'visible wall beside player','confidence':.8}]

class CoachingTests(unittest.TestCase):
    def test_deterministic_hud(self):
        m=MockVisual(visual_rows()+[{'frame':1,'kind':'health','subject':'self','value':99,'confidence':.99}]);h=EvidenceAgent(m).run(segment());o=h['observations']
        self.assertNotIn('hud',m.data); self.assertEqual(len(LEGENDS),28)
        self.assertEqual(h['segment_id'],'input')
        self.assertEqual([v['value'] for v in o if v['kind']=='health' and v['subject']=='self'],[5])
        self.assertEqual([v['value'] for v in o if v['kind']=='legend' and v['subject']=='teammate1'],['Bangalore'])
        self.assertEqual([v['value'] for v in o if v['kind']=='health' and v['subject']=='teammate1'],[None])
        self.assertEqual([v['value'] for v in o if v['kind']=='shield' and v['subject']=='self'],[None])
    def test_bad_frame_isolated(self):
        h=EvidenceAgent(MockVisual(visual_rows()+[{'frame':99,'kind':'enemy_knocked','subject':'enemy','value':True,'confidence':.8}])).run(segment())
        self.assertEqual(h['status'],'partial');self.assertTrue(h['errors']);self.assertTrue(any(o['kind']=='cover' for o in h['observations']))
    def test_empty_knowledge_and_uncertainty_regression(self):
        h=EvidenceAgent(MockVisual(visual_rows())).run(segment());obs=h['observations'];hp=next(o for o in obs if o['kind']=='health' and o['subject']=='self')
        raw={'status':'ok','summary':'Two enemies knocked. Squad wipe status undetermined.','events':[],'recommendations':[{'text':'Health is critical.','evidence_ids':[hp['evidence_id']],'knowledge_chunk_ids':[],'confidence':.9}],'uncertainties':[],'errors':[]}
        k={'status':'ok','chunks':[]};r=tactical_body(raw,h,k);self.assertEqual(report(r,h,[],540,550)['status'],'ok')
        bad=copy.deepcopy(r);bad['recommendations'][0]['knowledge_chunk_ids']=['fake'];self.assertRaises(ContractError,report,bad,h,[],540,550)
        bad=copy.deepcopy(r);bad['summary']='Health unknown; squad wiped.';self.assertRaises(ContractError,report,bad,h,[],540,550)
        raw['recommendations'].append({'text':'Bad reference','evidence_ids':['fake'],'knowledge_chunk_ids':[],'confidence':.9});r=tactical_body(raw,h,k);self.assertEqual(r['status'],'partial');self.assertEqual(len(r['recommendations']),1)
    def test_retrieval_cases(self):
        index=Index();self.assertEqual(len(index.rows),json.loads((Path(__file__).resolve().parents[1]/'knowledge/manifest.json').read_text())['count']);self.assertFalse(index.rejected)
        cases=[('low health heal cover Wattson','coaching_tactics','unknown','coach.fight.heal.v1'),('downed teammate revive fences','coaching_tactics','unknown','coach.fight.revive.v1'),('ring zone rotation','coaching_macro','unknown','coach.macro.zone.v1'),('post fight armor swap revive heal','coaching_macro','unknown','coach.macro.reset.v1'),('vertical frag grenade backpack','coaching_inventory','unknown','coach.inventory.grenades.v1'),('Wattson Energized Healer','coaching_legend','cipher-2026-11','coach.upgrade.wattson.v1'),('Hemlok CAR AR 2x Bruiser','coaching_loadout','cipher-2026-11','coach.loadout.ar_car.v1')]
        for q,c,p,expected in cases:
            with self.subTest(q=q):self.assertIn(expected,[x['chunk_id'] for x in index.search(q,categories=[c],patch=p,top_k=3)['chunks']])
        self.assertEqual(index.search('Wattson Energized Healer',categories=['coaching_legend'],patch='unknown')['status'],'not_found')
    def test_model_boundary_and_real_http(self):
        with tempfile.TemporaryDirectory() as d:
            old=evaluate.OUT;evaluate.OUT=Path(d)
            try:
                with evaluate.server() as url:
                    tr=Trace();m=MockTactical();out=run(segment(),KnowledgeClient(url,trace=tr),MockVisual(visual_rows()),m,tr,policy=['Founder doctrine'])
                    self.assertIn(out['report']['status'],('ok','partial'),out['report'])
                    self.assertEqual(len(out['report']['recommendations']),2)
                    self.assertGreaterEqual(sum(x['event']=='mcp_rpc' and x.get('method')=='tools/call' for x in out['trace']),3)
                    self.assertTrue(any(x['category']=='coaching_tactics' for x in out['retrieval']['chunks']))
                    self.assertTrue(any(x['category']=='combat_rules' for x in out['retrieval']['chunks']))
                    self.assertTrue(all(c['patch_scope']=='patch_independent' for c in out['retrieval']['chunks']))
                    self.assertEqual(m.data['user_tactical_policy'],['Founder doctrine'])
            finally:evaluate.OUT=old
if __name__=='__main__':unittest.main(verbosity=2)
