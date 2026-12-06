"""RAG upgrade checks; no model inference, no claim of gameplay accuracy."""
import json,unittest
from pathlib import Path
from spectre.agents import E_PROMPT,T_PROMPT,retrieve_for_model
from spectre.knowledge.retrieval import Index,ROOT
from spectre.perception.retrieval import retrieve,load_catalog,size,MAX_REFERENCE_CHARS
from spectre.tests import test_perception_rag
from spectre.tests.coaching_v2 import segment,MockVisual,visual_rows
from spectre.agents import EvidenceAgent

class RagUpgradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.index=Index()
    def test_corpus_and_preserved_ids(self):
        m=json.loads((ROOT/'manifest.json').read_text());self.assertEqual(len(self.index.rows),231);self.assertEqual(m['count'],231);self.assertFalse(self.index.rejected)
        for name in ('apex','coaching','coaching_mechanics','coaching_scenarios','upgrade_catalog'):
            ids={r['id'] for r in json.loads((ROOT/'corpus'/f'{name}.json').read_text())}
            self.assertTrue(ids<={r['id'] for r in self.index.rows})
        self.assertEqual(sum(len(json.loads((ROOT/'corpus'/f'{n}.json').read_text())) for n in ('apex','coaching','coaching_mechanics','coaching_scenarios','upgrade_catalog')),199)
    def test_new_doctrine_retrieval(self):
        for q,slug in [('calculated risk learning passive survival aggression','risk_reward'),('teammate down counter knock retreat 2v3','counterpressure'),('enemy knockdown shield crouch heal peek','dynamic_shield'),('proactive angle crossfire tradeability','proactive_angles'),('space control catalyst spikes jammers dark veil','space_control'),('action window heal weapon readiness head glitch','action_window')]:
            with self.subTest(q=q):self.assertIn('coach.fight.'+slug+'.v1',[c['chunk_id'] for c in self.index.search(q,['coaching_tactics'],top_k=3)['chunks']])
    def test_revised_healing_policy(self):
        rows={r['id']:r['text'] for r in self.index.rows};self.assertIn('Cover is useful but not a prerequisite',rows['coach.fight.heal.v1']);self.assertIn('small head glitch',rows['coach.fight.heal_tempo.v1']);self.assertIn('weapon readiness',rows['coach.fight.heal_interrupt.v1']);self.assertIn('calculated window even without hard cover',rows['coach.fight.revive.v1'])
        self.assertIn('cover is one way',T_PROMPT);self.assertIn('later knock cannot explain an earlier revive',T_PROMPT);self.assertIn('actual actor',E_PROMPT)
        policy=' '.join(json.loads((ROOT/'user_policy.json').read_text()));self.assertIn('cover is not a prerequisite',policy);self.assertNotIn('heal behind usable cover',policy.lower())
    def test_slot_binding_and_patch_gating(self):
        s=test_perception_rag.PerceptionRAGTests().fixture(2); meta=[dict(screen='gameplay',legend_hints={'self':'Wattson','teammate1':'Catalyst','teammate2':'Conduit'})]*2
        for patch in ('unknown','cipher-2026-11','different'):
            s['patch']=patch;ref=retrieve(s,meta);by={r['name']:r for r in ref['squad_reference']};self.assertEqual(by['Wattson']['slots'],['self']);self.assertEqual(by['Catalyst']['slots'],['teammate1']);self.assertEqual(by['Conduit']['slots'],['teammate2']);self.assertLessEqual(size(ref),MAX_REFERENCE_CHARS)
            self.assertEqual('base_recharge' in by['Wattson'],patch!='different');self.assertEqual('timing_reference' in ref,patch!='different')
        c,_=load_catalog();self.assertEqual(len(c['legends']),28);self.assertTrue(all(len(r['base_recharge'])==2 for r in c['legends']));self.assertTrue(any(v['recharge_s'] is None for r in c['legends'] for v in r['base_recharge']))
    def test_timing_patch(self):
        q='Catalyst Piercing Spikes recharge cooldown';k=self.index.search(q,['mechanics_timing'],top_k=3,patch='cipher-2026-11');self.assertIn('mechanics.recharge.catalyst.v1',[c['chunk_id'] for c in k['chunks']]);
        for patch in ('unknown','different'):
            k=self.index.search(q,['mechanics_timing'],top_k=3,patch=patch);self.assertFalse(any(c['chunk_id'].startswith('mechanics.recharge.') for c in k['chunks']))
        k=self.index.search('shield cell syringe healing duration',['mechanics_timing'],top_k=1);self.assertEqual(k['chunks'][0]['chunk_id'],'mechanics.healing.baseline.v1')
    def test_live_handoff_retrieves_timing_and_combat(self):
        class Client:
            def search(_,q,**kw):return self.index.search(q,**kw)
        h=EvidenceAgent(MockVisual(visual_rows())).run(segment());r=retrieve_for_model(Client(),h,'unknown');ids={c['chunk_id'] for c in r['chunks']};self.assertIn('mechanics.healing.baseline.v1',ids);self.assertIn('combat.knock_vs_wipe.v1',ids);self.assertTrue(all(c['patch_scope']=='patch_independent' for c in r['chunks']));self.assertEqual(r['status'],'ok')
if __name__=='__main__':unittest.main(verbosity=2)
