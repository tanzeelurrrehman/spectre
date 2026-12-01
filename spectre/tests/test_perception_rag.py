import copy,os,unittest
from unittest.mock import patch
from spectre.perception.retrieval import load_catalog,retrieve,size,MAX_REFERENCE_CHARS,attach_reference
from spectre.agents import EvidenceAgent,LEGENDS,WEAPONS
from spectre.tests.test_batched import samples,Visual

class PerceptionRAGTests(unittest.TestCase):
    def fixture(self,n=50):
        s=samples(n)
        names={'self':'wattson','teammate1':'catalyst','teammate2':'conduit'}
        for r in s['hud']:
            r['screen']='gameplay';r['field_confidence']={slot+'.legend':.95 for slot in names}
            for slot,name in names.items():r[slot]={'legend':name}
        return s
    def reference(self,s):
        m=Visual();EvidenceAgent(m).run(s);return m.calls[0]['perception_reference']
    def test_catalog(self):
        c,_=load_catalog();self.assertEqual({r['name'] for r in c['legends']},set(LEGENDS))
        self.assertTrue(all(len(r['upgrade_candidates'])==4 and 'tier_status' not in r for r in c['legends']))
        self.assertTrue(all(r['sources'] for group in ('core','legends','weapons') for r in c[group]))
        self.assertEqual(sum(len(r['ammo'].split(';')) for r in c['weapons']),len(WEAPONS))
    def test_scope(self):
        ref=self.reference(self.fixture());self.assertEqual([r['name'] for r in ref['squad_reference']],['Wattson','Catalyst','Conduit']);self.assertEqual(len(ref['weapons']),8);self.assertEqual(len(ref['core']),7);self.assertLessEqual(size(ref),MAX_REFERENCE_CHARS)
        self.assertIn('NOT bullet or sight blockers',str(ref));self.assertNotIn('coach.',str(ref));self.assertNotIn('user_tactical_policy',str(ref))
    def test_all_legend_combinations_fit(self):
        # Test longest profiles together and every legend in self slot.
        c,_=load_catalog();longest=sorted(c['legends'],key=lambda x:len(str(x['upgrade_candidates']))+len(x['abilities']),reverse=True)[:3]
        for row in c['legends']:
            s=self.fixture(2)
            for f in s['hud']:
                for slot,r in zip(('self','teammate1','teammate2'),[row,*longest[:2]]):f[slot]['legend']=r['name']
            ref=self.reference(s);self.assertIn(row['name'],[r['name'] for r in ref['squad_reference']]);self.assertEqual(len(ref['weapons']),8);self.assertLessEqual(size(ref),MAX_REFERENCE_CHARS)
    def test_unknown_and_wrong_patch(self):
        s=self.fixture(2);s['patch']='another-patch';ref=self.reference(s);self.assertEqual(ref['patch_status'],'different');self.assertFalse(ref['weapons']);self.assertTrue(all('upgrade_candidates' not in r for r in ref['squad_reference']))
        s['patch']='unknown';ref=self.reference(s);self.assertEqual(ref['patch_status'],'unverified')
    def test_ambiguous_identity(self):
        s=self.fixture(4);s['hud'][0]['self']['legend']='wraith';s['hud'][1]['self']['legend']='wraith';ref=self.reference(s);self.assertNotIn('Wattson',[r['name'] for r in ref['squad_reference']]);self.assertNotIn('Wraith',[r['name'] for r in ref['squad_reference']])
    def test_disabled_baseline(self):
        with patch.dict(os.environ,{'SPECTRE_PERCEPTION_RAG':'0'}):
            m=Visual();EvidenceAgent(m).run(self.fixture(2));self.assertNotIn('perception_reference',m.calls[0])
    def test_unavailable_baseline(self):
        with patch('spectre.perception.retrieval.load_catalog',side_effect=OSError):
            m=Visual();EvidenceAgent(m).run(self.fixture(2));self.assertNotIn('perception_reference',m.calls[0])
    def test_not_evidence(self):
        s=self.fixture(2);a=Visual();b=Visual();h=EvidenceAgent(a).run(s)
        with patch.dict(os.environ,{'SPECTRE_PERCEPTION_RAG':'0'}):other=EvidenceAgent(b).run(s)
        self.assertEqual(h,other);self.assertTrue(all(o['source'] in ('video_frame','hud_extractor') for o in h['observations']))
if __name__=='__main__':unittest.main(verbosity=2)
