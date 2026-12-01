import unittest
from unittest.mock import patch
from spectre.perception.retrieval import load_catalog,retrieve,size,MAX_REFERENCE_CHARS,attach_reference

class PerceptionUITests(unittest.TestCase):
    def test_reference_content_and_budget(self):
        c,_=load_catalog()
        # Bound every possible squad combination by the three longest profiles.
        fields=('id','name','class_hint','abilities','upgrade_candidates')
        lengths=sorted((size({k:r[k] for k in fields}) for r in c['legends']),reverse=True)
        for patch_id in ('unknown',c['snapshot'],'another-patch'):
            ref=retrieve({'patch':patch_id},[])
            hud=next(r['text'] for r in ref['core'] if r['id']=='perception.core.hud')
            for term in ('ping wheel','emote/quip wheel','health wheel','ordnance wheel','not circle shape','does not prove selection'):
                self.assertIn(term,hud)
            self.assertLessEqual(size(ref)+sum(lengths[:3])+2,MAX_REFERENCE_CHARS)
            if patch_id!='another-patch':self.assertEqual(len(ref['weapons']),8)
    def test_prompt_and_fallback(self):
        data={}
        with patch.dict('os.environ',{'SPECTRE_PERCEPTION_RAG':'1'}):
            prompt=attach_reference('baseline',data,{},[])
        self.assertIn('unidentified radial menu',prompt)
        self.assertIn('ui_menu',prompt)
        self.assertIn('perception_reference',data)
        with patch.dict('os.environ',{'SPECTRE_PERCEPTION_RAG':'0'}):
            data={};self.assertEqual(attach_reference('baseline',data,{},[]),'baseline');self.assertFalse(data)
if __name__=='__main__':unittest.main()
