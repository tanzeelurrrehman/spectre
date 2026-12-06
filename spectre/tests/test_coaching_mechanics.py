import json, unittest
from spectre.knowledge.retrieval import Index, ROOT

class MechanicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.index=Index()
    def test_count_and_provenance(self):
        self.assertEqual(len(self.index.rows),json.loads((ROOT/'manifest.json').read_text())['count'])
        self.assertFalse(self.index.rejected)
        rows=json.loads((ROOT/'corpus/coaching_mechanics.json').read_text())
        self.assertEqual(len(rows),9)
        for r in rows:
            self.assertEqual(r['source_type'],'user_tactical_policy')
            self.assertEqual(r['patch_scope'],'patch_independent')
            self.assertEqual(r['kind'],'heuristic')
            self.assertIn('2026-11-30',r['source_ref'])
    def test_retrieval(self):
        cases=[('holster slide jump dead slide melee','tactics','fight.holster_movement'),('bunny hop mantle jump superglide','tactics','fight.advanced_movement'),('reload cancel ammo magazine counter','tactics','fight.reload_cancel'),('cancel grenade throw holster','tactics','fight.grenade_cancel'),('utility create separation drill knuckle cluster','tactics','fight.utility_space'),('cancel battery heal enemy grapple weapon draw','tactics','fight.heal_interrupt'),('retreat disengage pursuit Wattson Alter ultimate escape','tactics','fight.retreat_feasibility'),('final three squads defensible attack final squad','macro','macro.final_three')]
        for q,cat,key in cases:
            with self.subTest(key=key):
                out=self.index.search(q,['coaching_'+cat],top_k=3)
                self.assertIn('coach.'+key+'.v1',[c['chunk_id'] for c in out['chunks']])
    def test_melee_finisher(self):
        for q in ('melee finisher instead of reload one shot enemy', 'empty magazine punch low health enemy close range', 'melee weapon readiness reload retaliation'):
            with self.subTest(q=q):
                out=self.index.search(q,['coaching_tactics'],top_k=3,patch='unknown')
                self.assertIn('coach.fight.melee_finisher.v1',[c['chunk_id'] for c in out['chunks']])
        r=next(r for r in self.index.rows if r['id']=='coach.fight.melee_finisher.v1')
        for term in ('within melee reach','sufficiently low','retaliation','Do not infer exact enemy HP','conditional option'):
            self.assertIn(term,r['text'])
        policy=' '.join(json.loads((ROOT/'user_policy.json').read_text()))
        self.assertIn('melee can be a legitimate faster finisher',policy)
        self.assertIn('A melee transition alone proves neither an attack nor a mistake',policy)
    def test_policy(self):
        text=' '.join(json.loads((ROOT/'user_policy.json').read_text())).lower()
        for term in ('weapon draw time','no fixed seconds','viable escape route','three squads','temporal order'):
            self.assertIn(term,text)
    def test_fresh_replay_real_mcp(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from spectre.tests import evaluate
        from spectre.tests.test_semantic_update import evidence_rows
        from spectre.replay_tactical import main
        h=evidence_rows();h['observations'].append(dict(evidence_id='move',kind='player_action',subject='self',timestamp_s=4,value='Holstered weapon for slide jump; dead slide possible',confidence=.9,source='operator_label',frame_index=None))
        raw=dict(status='ok',summary='Movement purpose uncertain.',events=[],recommendations=[],uncertainties=['Exact movement unknown'],errors=[])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);src=p/'run';(src/'input').mkdir(parents=True);(src/'result').mkdir()
            for f,v in [('input/segment.json',{'segment_id':'input','start_s':0,'end_s':10}),('result/evidence.json',h),('result/retrieval.json',{'status':'ok','chunks':[],'corpus_hash':'old'})]: (src/f).write_text(json.dumps(v))
            before=(src/'result/retrieval.json').read_bytes();out=p/'new'
            with patch.object(evaluate,'OUT',p),evaluate.server() as url,patch('sys.argv',['replay','--run',str(src),'--out',str(out),'--model','mock','--refresh-retrieval','--mcp',url]),patch('spectre.replay_tactical.LocalModel.generate',return_value=raw):
                self.assertEqual(main(),0)
            k=json.loads((out/'retrieval.json').read_text());self.assertEqual(k['corpus_hash'],self.index.hash)
            self.assertIn('coach.fight.holster_movement.v1',[c['chunk_id'] for c in k['chunks']])
            self.assertEqual((src/'result/retrieval.json').read_bytes(),before)
