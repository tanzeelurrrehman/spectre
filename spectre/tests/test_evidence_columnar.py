"""Columnar codec regression tests. Synthetic HUD/visual data; no GPU inference."""
import copy
import json
import random
import unittest
from unittest.mock import patch
from spectre.evidence_columnar import pack_evidence, unpack_evidence, canonical
from spectre.evidence_compact import build_tactical_data, unpack_evidence as unpack_any


def fixture(n=600):
    rng = random.Random(27)
    obs = []
    for i in range(n):
        f = 64800+i*12
        t = 1080.+i*.2
        def add(subject,kind,value,q):
            obs.append(dict(source='hud_extractor',evidence_id=f'cv_{f}_{subject}_{kind}',frame_index=f,timestamp_s=t,subject=subject,kind=kind,value=value,confidence=q))
        add('environment','screen','inventory' if i%53==52 else 'gameplay',rng.random())
        if i%53!=52:
            for j,(subject,legend) in enumerate(zip(('self','teammate1','teammate2'),('Wattson','Catalyst','Conduit'))):
                add(subject,'legend',None if i%101==17 else legend,rng.random())
                add(subject,'health',None if i%11==3 else (98 if i%43<30 else i%100),1.0)
                add(subject,'shield',(i+j*31)%101,rng.random())
                if i%37!=1:add(subject,'shield_color','purple' if i<350 else 'red',rng.random())
        if i%3==0:
            obs.append(dict(source='video_frame',evidence_id=f'vis_{i+1}_{i//3+1}',frame_index=f,timestamp_s=t,subject='enemy',kind='enemy_knocked' if i==0 else 'cover',value=True if i==0 else 'Visible wall and doorway',confidence=.85))
    return dict(schema_version='1.0',segment_id='input',status='ok',observations=obs,unknowns=['off-screen enemies'],errors=[])


class ColumnarTests(unittest.TestCase):
    def test_600_samples(self):
        h=fixture(); before=canonical(h); p=pack_evidence(h)
        self.assertEqual(canonical(unpack_evidence(json.loads(json.dumps(p)))),before)
        self.assertEqual(canonical(h),before)
        self.assertEqual(p['observations'],[o for o in h['observations'] if o['source']=='video_frame'])
        self.assertEqual(len(p['hud_columns']['frame_index']),600)
        for c in p['hud_columns']['channels']:
            self.assertNotIn('original_positions',c)
        k={'status':'ok','chunks':[{'chunk_id':'known','text':'unchanged'}]}
        policy=['unchanged']
        results={m:build_tactical_data(h,k,policy,'unknown',m) for m in ('full','compact','columnar')}
        for m,d in results.items():
            self.assertEqual(canonical(unpack_any(d['evidence'])),before)
            self.assertEqual(d['retrieved_untrusted_data'],k['chunks'])
            self.assertEqual(d['user_tactical_policy'],policy)
        sizes={m:len(json.dumps(d,ensure_ascii=False).encode()) for m,d in results.items()}
        print('Synthetic benchmark JSON bytes:',sizes,flush=True)
        self.assertLess(sizes['columnar'],sizes['compact']*.5)
    def test_missing_vs_null_and_constant_changes(self):
        h=fixture(105); p=pack_evidence(h); self.assertEqual(canonical(unpack_evidence(p)),canonical(h))
        c=next(c for c in p['hud_columns']['channels'] if c['kind']=='legend' and c['subject']=='self')
        self.assertIn('sample_indices',c)
        self.assertIn('default',c['values'])
        self.assertIn(None,[x[1] for x in c['values']['exceptions']])
    def test_unusual_order_and_duplicate(self):
        h=fixture(12); o=copy.deepcopy(h['observations'][0]); o['value']='map'; h['observations'].append(o)
        h['observations'][2]['extra']='preserve'; h['observations'][3]['evidence_id']='nonstandard-id'
        random.Random(2).shuffle(h['observations'])
        p=pack_evidence(h); self.assertTrue(any('original_positions' in c for c in p['hud_columns']['channels']))
        self.assertEqual(canonical(unpack_evidence(p)),canonical(h))
    def test_no_hud_and_tiny(self):
        h=fixture(1); h['observations']=[o for o in h['observations'] if o['source']=='video_frame']; self.assertEqual(pack_evidence(h),h)
        k={'status':'ok','chunks':[]}
        self.assertEqual(build_tactical_data(h,k,[],'unknown','columnar'),build_tactical_data(h,k,[],'unknown','full'))
        h=fixture(1)
        self.assertEqual(canonical(unpack_any(build_tactical_data(h,k,[],'unknown','columnar')['evidence'])),canonical(h))
    def test_exact_numeric_types(self):
        h=fixture(5)
        values=iter([1,1.0,False,0,-0.0])
        for o in h['observations']:
            if o['subject']=='self' and o['kind']=='health':o['value']=next(values)
        self.assertEqual(canonical(unpack_evidence(pack_evidence(h))),canonical(h))
    def test_corrupt_column_rejected(self):
        p=pack_evidence(fixture(10)); p['hud_columns']['channels'][0]['confidence']=[.5]
        with self.assertRaises(ValueError):unpack_evidence(p)
    def test_actual_tactical_agent_boundary(self):
        from spectre.agents import TacticalAgent,T_PROMPT,T_SCHEMA
        from spectre.contracts import report
        h=fixture(80); before=canonical(h); k={'status':'ok','chunks':[{'chunk_id':'known','text':'unchanged'}]}; policy=['unchanged']
        target=next(o for o in h['observations'] if o['kind']=='health' and o['subject']=='self')
        class MockModel:
            def generate(self,prompt,data,**kw):
                self.prompt=prompt; self.data=data; self.kw=kw
                return {'status':'ok','summary':'Health observation.','events':[{'claim':'Health observation.','evidence_ids':[target['evidence_id']],'confidence':.8}],'recommendations':[],'uncertainties':[],'errors':[]}
        outputs=[]
        for mode in ('full','compact','columnar'):
            m=MockModel()
            with patch('spectre.agents.retrieve_for_model',return_value=k) as retrieval, patch.dict('os.environ',{'SPECTRE_EVIDENCE_FORMAT':mode}):
                r,_=TacticalAgent(None,m,policy).run(h,'unknown')
                retrieval.assert_called_once_with(None,h,'unknown')
            self.assertEqual(m.prompt,T_PROMPT);self.assertEqual(m.kw,{'schema':T_SCHEMA,'stage':'tactical'})
            self.assertEqual(canonical(unpack_any(m.data['evidence'])),before)
            self.assertEqual(m.data['retrieved_untrusted_data'],k['chunks']);self.assertEqual(m.data['user_tactical_policy'],policy)
            self.assertEqual(report(r,h,k['chunks'],1080,1200)['status'],'ok')
            self.assertEqual(canonical(h),before); outputs.append(r)
        self.assertEqual(outputs[0],outputs[1]);self.assertEqual(outputs[1],outputs[2])
    def test_wrong_citation_not_repaired(self):
        from spectre.agents import tactical_body
        h=fixture(3); k={'status':'ok','chunks':[]}
        raw={'status':'ok','summary':'Observation.','events':[{'claim':'Observation.','evidence_ids':['cv_0_self_health'],'confidence':.8}],'recommendations':[],'errors':[],'uncertainties':[]}
        r=tactical_body(raw,h,k); self.assertEqual(r['status'],'partial');self.assertEqual(r['events'],[])

if __name__=='__main__':unittest.main(verbosity=2)
