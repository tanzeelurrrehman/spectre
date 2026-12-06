"""Local integration tests: require real installed contracts and generation guard."""
import os, unittest
from unittest.mock import patch
from spectre.agents import EvidenceAgent
from spectre.perception.generation_guard import EvidenceGenerationError,validate_observations
from spectre.tests.test_perception_recovery import Model,result,observation

class StatefulPerceptionIntegration(unittest.TestCase):
    def fixture(self,start=0,batch=1,n=50,overlap=0):
        slots={'self':'Wattson','teammate1':'Catalyst','teammate2':'Conduit'}
        frames=[{'frame_index':100+i,'timestamp_s':10+i/5,'path':f'fake_{i}.png'} for i in range(start,start+n)]
        hud=[]
        for f in frames:
            row={**f,'screen':'gameplay','screen_confidence':.98,'field_confidence':{k+'.legend':.95 for k in slots}}
            row.update({k:{'legend':v,'health':90,'shield':{'current':80}} for k,v in slots.items()});hud.append(row)
        return {'segment_id':f'test_{batch}','start_s':frames[0]['timestamp_s'],'end_s':frames[-1]['timestamp_s'],'patch':'unknown','frames':frames,'hud':hud,'batch_metadata':{'batch_number':batch,'current_images':n,'overlap_with_previous':overlap,'overlapping_image_range':[1,overlap] if overlap else None,'new_image_range':[overlap+1,n],'global_sample_range':[start+1,start+n]}}
    def test_normal_full_reference_and_state(self):
        s=self.fixture();m=Model([result(1,37,50),result(1,50)]);agent=EvidenceAgent(m)
        with patch.dict(os.environ,{'SPECTRE_PERCEPTION_RAG':'1'}):
            agent.run(s);h=agent.run(self.fixture(37,2,overlap=13))
        prompt,data,paths,kw=m.calls[1];self.assertIn('OBITUARIES / KILL FEED',prompt);self.assertIn('TEMPORAL STATE',prompt);self.assertNotIn('previous_batch_visual_context',data);self.assertEqual(len(paths),50);self.assertEqual(data['batch_metadata']['overlapping_image_range'],[1,13]);self.assertTrue(all('upgrade_candidates' in x for x in data['perception_reference']['squad_reference']));self.assertEqual(h['status'],'ok');self.assertTrue(data['historical_state']['rows']);self.assertTrue(all(r[1]<137 for r in data['historical_state']['rows']))
    def test_actual_guard_recovery_and_original_timestamps(self):
        loop=result();loop['observations']=[observation(1,'duplicate')]*3
        with self.assertRaises(EvidenceGenerationError):validate_observations(loop)
        m=Model([result(1,37,50),loop,loop,result(1,18),result(1,19)]);agent=EvidenceAgent(m)
        with patch.dict(os.environ,{'SPECTRE_PERCEPTION_RAG':'1'}):
            agent.run(self.fixture());h=agent.run(self.fixture(37,2,overlap=13))
        self.assertEqual([len(c[2]) for c in m.calls],[50,50,37,18,19]);v=[o for o in h['observations'] if o['source']=='video_frame'];self.assertEqual([o['frame_index'] for o in v],[150,167,168,186]);self.assertEqual([o['timestamp_s'] for o in v],[20,23.4,23.6,27.2]);self.assertEqual(len({o['evidence_id'] for o in h['observations']}),len(h['observations']));self.assertEqual(agent.last_attempts[-1]['merge_status'],'accepted');self.assertTrue(all(o['value']!='duplicate' for o in v));self.assertEqual(len(m.calls[2][1]['historical_state']['rows']),1)
        self.assertEqual(m.calls[2][1]['historical_state']['rows'][0][1],149)
    def test_overlap_cv_mask_retained_without_copying_visual(self):
        first=result(1,50);first['observations'].insert(1,observation(45,True,'player_downed','teammate1'))
        loop=result();loop['observations']=[observation(1,'duplicate')]*3
        m=Model([first,loop,result(1,37)]);agent=EvidenceAgent(m)
        with patch.dict(os.environ,{'SPECTRE_PERCEPTION_RAG':'1'}):
            agent.run(self.fixture());h=agent.run(self.fixture(37,2,overlap=13))
        rows=[o for o in h['observations'] if o['frame_index']==144 and o['subject']=='teammate1']
        self.assertTrue(any(o['kind']=='health' and o['value'] is None for o in rows))
        self.assertTrue(any(o['kind']=='shield' and o['value'] is None for o in rows))
        self.assertFalse(any(o['source']=='video_frame' for o in rows))
    def test_recreated_agent_shares_model_scoped_state(self):
        loop=result();loop['observations']=[observation(1,'duplicate')]*3
        m=Model([result(1,37,50),loop,result(1,37)])
        with patch.dict(os.environ,{'SPECTRE_PERCEPTION_RAG':'1'}):
            EvidenceAgent(m).run(self.fixture());h=EvidenceAgent(m).run(self.fixture(37,2,overlap=13))
        self.assertEqual([len(c[2]) for c in m.calls],[50,50,37]);self.assertEqual(h['status'],'ok')
    def test_failed_split_does_not_commit(self):
        loop=result();loop['observations']=[observation(1,'duplicate')]*3
        m=Model([result(1,37,50),loop,loop,result(1,18),loop]);agent=EvidenceAgent(m)
        with patch.dict(os.environ,{'SPECTRE_PERCEPTION_RAG':'1'}):
            agent.run(self.fixture());old=list(agent.temporal_memory.rows)
            with self.assertRaises(ValueError):agent.run(self.fixture(37,2,overlap=13))
        self.assertEqual(agent.temporal_memory.rows,old)

if __name__=='__main__':unittest.main(verbosity=2)
