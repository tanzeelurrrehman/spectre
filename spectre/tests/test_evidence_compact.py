import copy,json,unittest
from unittest.mock import patch
from spectre.evidence_compact import pack_evidence,unpack_evidence,canonical,build_tactical_data
from spectre.agents import EvidenceAgent,TacticalAgent,T_PROMPT,T_SCHEMA
from spectre.contracts import evidence,report
from spectre.tests.coaching_v2 import MockVisual,segment

class CompactTests(unittest.TestCase):
    def make(self,n):
        s=segment(); f=s['frames'][0]; r=s['hud'][0];s['end_s']=570.
        s['frames']=[dict(f,frame_index=32400+i*28,timestamp_s=540+i*.46) for i in range(n)]
        s['hud']=[dict(copy.deepcopy(r),frame_index=f['frame_index'],timestamp_s=f['timestamp_s']) for f in s['frames']]
        for i,row in enumerate(s['hud']):
            row['self']['health']=(None if i%5==0 else i%100)
            row['self']['shield']={'current':i%75,'color_hint':'blue'}
            row['field_confidence']['self.health']=.56+i%4*.1
            if i%13==0:row['screen']='deathbox'
        v=[dict(frame=1,kind='enemy_knocked',subject='enemy',value=True,confidence=.91),dict(frame=n,kind='squad_wipe',subject='enemy',value=True,confidence=.89)]
        return EvidenceAgent(MockVisual(v)).run(s)
    def test_roundtrip_64(self):
        h=self.make(64); p=pack_evidence(h)
        self.assertEqual(canonical(h),canonical(unpack_evidence(json.loads(json.dumps(p)))))
        self.assertEqual(p['observations'],[o for o in h['observations'] if o['source']!='hud_extractor'])
        self.assertEqual(len(p['hud_observations']['rows'])+len(p['observations']),len(h['observations']))
        self.assertLess(len(json.dumps(p)),len(json.dumps(h))*.72)
        evidence(unpack_evidence(p),'input',540,570)
    def test_extra_fields_and_no_cv(self):
        h=self.make(2); h['observations'][0]['extra']='keep me'; p=pack_evidence(h)
        self.assertEqual(canonical(h),canonical(unpack_evidence(p)))
        h['observations']=[o for o in h['observations'] if o['source']!='hud_extractor']; self.assertEqual(pack_evidence(h),h)
    def test_actual_agent_boundary(self):
        h=self.make(64); before=canonical(h); k={'status':'ok','chunks':[{'chunk_id':'test','text':'unaltered knowledge'}]}; policy=['unaltered policy']
        class Model:
            def generate(self,prompt,data,**kw):
                self.prompt=prompt;self.data=data;self.kw=kw
                return {'status':'ok','summary':'Enemy knocked.','events':[{'claim':'Enemy knocked','confidence':.8,'evidence_ids':['vis_1_1']}], 'recommendations':[{'text':'Use cover.','confidence':.8,'evidence_ids':['cv_32428_self_health'],'knowledge_chunk_ids':['test']}],'uncertainties':[],'errors':[]}
        outputs=[]
        for mode in ('full','compact'):
            m=Model(); agent=TacticalAgent(None,m,policy)
            with patch('spectre.agents.retrieve_for_model',return_value=k) as retrieval,patch.dict('os.environ',{'SPECTRE_EVIDENCE_FORMAT':mode}):
                r,got=agent.run(h,'unknown'); retrieval.assert_called_once_with(None,h,'unknown')
            self.assertEqual(m.prompt,T_PROMPT);self.assertEqual(m.kw,{'schema':T_SCHEMA,'stage':'tactical'})
            self.assertEqual(canonical(unpack_evidence(m.data['evidence'])),before)
            self.assertEqual(m.data['retrieved_untrusted_data'],k['chunks']);self.assertEqual(m.data['user_tactical_policy'],policy)
            self.assertEqual(report(r,h,k['chunks'],540,570)['status'],'ok');self.assertEqual(canonical(h),before)
            outputs.append(r)
        self.assertEqual(outputs[0],outputs[1])
    def test_fallback(self):
        h={'observations':[]}; k={'status':'ok','chunks':[]}; self.assertEqual(build_tactical_data(h,k,[],'unknown','compact'),build_tactical_data(h,k,[],'unknown','full'))
if __name__=='__main__':unittest.main(verbosity=2)
