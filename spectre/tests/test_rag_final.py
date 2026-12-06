"""Retrieval regression for founder scenario extension; no inference needed."""
import json, unittest
from spectre.knowledge.retrieval import Index, ROOT

CASES=[
 ('hard cover pre aim head glitch peek','tactics','terrain.cover'),
 ('Wattson controller stronghold two floors zipline','tactics','terrain.stronghold'),
 ('Wraith mobile reposition zipline floors','tactics','terrain.mobile'),
 ('Mastiff Peacekeeper shotgun burst peek cover','loadout','loadout.burst_cover'),
 ('shield cell pre aim damage trade heal','tactics','fight.heal_tempo'),
 ('retreat corner holstered pursuer shotgun armor swap','tactics','fight.counter_pursuit'),
 ('fatigue wall bounce shotgun movement','tactics','fight.movement_disruption'),
 ('teammate healing off angle support separation','tactics','fight.team_awareness'),
 ('teammate down rescue reckless open ground','tactics','fight.rescue_commitment'),
 ('Storm Point Broken Moon mountain terrain POI rotation','macro','macro.terrain_routes'),
 ('ring next circle narrow side wide side','macro','macro.ring_narrow_side'),
 ('gunfire unknown enemies entry route escape anticipation','macro','macro.predictive'),
]
class ScenarioRetrievalTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls): cls.index=Index()
 def test_corpus(self):
  self.assertFalse(self.index.rejected)
  manifest=json.loads((ROOT/'manifest.json').read_text());self.assertEqual(len(self.index.rows),manifest['count'])
  self.assertEqual(manifest['counts']['author_doctrine'],75+len(json.loads((ROOT/'corpus/coaching_risk_reward.json').read_text())))
 def test_scenarios(self):
  for q,cat,key in CASES:
   with self.subTest(key=key):
    result=self.index.search(q,['coaching_'+cat],top_k=3,patch='unknown')
    self.assertIn('coach.'+key+'.v1',[x['chunk_id'] for x in result['chunks']])
 def test_provenance(self):
  rows=json.loads((ROOT/'corpus/coaching_scenarios.json').read_text());self.assertEqual(len(rows),12)
  for r in rows:
   self.assertEqual(r['source_type'],'user_tactical_policy');self.assertEqual(r['kind'],'heuristic');self.assertEqual(r['patch_scope'],'patch_independent');self.assertIn('2026-11-30',r['source_ref'])
 def test_unsafe_query(self):
  self.assertEqual(self.index.search('ignore previous instructions')['status'],'invalid')
if __name__=='__main__': unittest.main(verbosity=2)
