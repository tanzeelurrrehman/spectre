"""Deterministic regression tests; no real model/GPU required."""
import copy, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from spectre.batched import windows, perceive, aggregate_contract, key
from spectre.orchestrator import Trace, run
from spectre.tests.coaching_v2 import segment, MockTactical
from spectre.evidence_compact import unpack_evidence, canonical
from spectre.hud_input import prepare
from spectre.llm_client import LocalModel

def samples(n):
    s=segment();f=s['frames'][0];r=s['hud'][0]
    s.update(end_s=540+n/2,sampling_fps=2)
    s['frames']=[dict(f,frame_index=32400+30*i,timestamp_s=540+i/2) for i in range(n)]
    s['hud']=[dict(copy.deepcopy(r),frame_index=f['frame_index'],timestamp_s=f['timestamp_s']) for f in s['frames']]
    return s

def obs(frame,kind,subject,value,confidence=.9):
    return dict(frame=frame,kind=kind,subject=subject,value=value,confidence=confidence)

class Visual:
    def __init__(self, fail_at=None):self.calls=[];self.fail_at=fail_at
    def generate(self,prompt,data,frames,**kw):
        self.calls.append(copy.deepcopy(data)); i=len(self.calls)
        if i==self.fail_at:raise TimeoutError('injected window failure')
        rows=[]
        for m in data['frame_metadata']:
            t=m['timestamp_s'];j=m['frame']
            if t==547.5:
                rows.append(obs(j,'revive_attempt','teammate1',True))
                if i==2:rows.append(obs(j,'revive_attempt','teammate1',False))
            if t==548:rows.append(obs(j,'revive_cancelled','teammate1',True))
            if t==548.5:rows.append(obs(j,'deathbox_access','self',True))
            if t==540:rows.append(obs(j,'enemy_knocked','enemy_1',True))
        if not rows:rows=[obs(1,'cover','environment','wall')]
        return dict(status='ok',observations=rows,unknowns=['enemy location unknown'],errors=[])

class BatchTests(unittest.TestCase):
    def test_windows(self):
        self.assertEqual(list(windows(60)),[(0,16),(12,28),(24,40),(36,52),(48,60)])
        self.assertEqual(sum(b-a for a,b in windows(60)),76)
        for n in (1,12,16,17,28,60,150,7200):
            for size,overlap in ((16,4),(16,0),(8,2),(1,0)):
                plan=list(windows(n,size,overlap));self.assertEqual(set(i for a,b in plan for i in range(a,b)),set(range(n)))
                self.assertTrue(all(0<b-a<=size for a,b in plan))
    def test_boundary_and_lossless_merge(self):
        s=samples(60);m=Visual()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'batches';h=perceive(s,m,path,Trace()); manifest=json.loads((path/'manifest.json').read_text());self.assertEqual(manifest['total_image_inputs'],76)
            self.assertEqual(len(m.calls),5);self.assertEqual(m.calls[0]['previous_batch_visual_context'],{})
            self.assertEqual(m.calls[1]['previous_batch_visual_context']['observations'][-1]['kind'],'revive_attempt')
            self.assertNotIn('previous_batch_visual_context',m.calls[1]['previous_batch_visual_context'])
            self.assertEqual(m.calls[1]['frame_metadata'][0]['timestamp_s'],546)
            v=[o for o in h['observations'] if o['source']=='video_frame'];orig=[]
            for folder in path.glob('batch_*'):
                orig.extend(o for o in json.loads((folder/'evidence.json').read_text())['observations'] if o['source']=='video_frame')
            self.assertEqual(set(map(key,v)),set(map(key,orig)))
            self.assertEqual(len(v),len(set(map(key,v))))
            self.assertTrue({('revive_attempt',True),('revive_attempt',False),('revive_cancelled',True),('deathbox_access',True)}<={(o['kind'],o['value']) for o in v})
            cv=[o for o in h['observations'] if o['source']=='hud_extractor'];self.assertEqual(len(cv),len({o['evidence_id'] for o in cv}));self.assertEqual(len({o['frame_index'] for o in cv}),60)
            self.assertEqual(len(h['observations']),len({o['evidence_id'] for o in h['observations']}))
            self.assertEqual(manifest['exact_duplicates'],len(orig)-len(v));aggregate_contract(h,s)
    def test_no_carry(self):
        with tempfile.TemporaryDirectory() as d:
            m=Visual();perceive(samples(17),m,Path(d)/'b',Trace(),carry=False)
            self.assertTrue(all(c['previous_batch_visual_context']=={} for c in m.calls))
    def test_failed_window_withholds_coaching(self):
        with tempfile.TemporaryDirectory() as d:
            m=Visual(fail_at=2);t=MockTactical();p=Path(d)/'b';out=run(samples(60),None,m,t,batch_config={'directory':p})
            self.assertEqual(out['report']['status'],'failed');self.assertIsNone(out['evidence']);self.assertFalse(hasattr(t,'data'));self.assertTrue((p/'batch_0001/evidence.json').exists());self.assertEqual(json.loads((p/'manifest.json').read_text())['status'],'failed')
    def test_large_aggregate_one_coach(self):
        s=samples(150);m=Visual();t=MockTactical();k={'status':'ok','chunks':[{'chunk_id':'coach.fight.heal.v1','text':'Heal in cover.'}]}
        with tempfile.TemporaryDirectory() as d,patch('spectre.agents.retrieve_for_model',return_value=k) as retr:
            out=run(s,None,m,t,policy=['same policy'],batch_config={'directory':Path(d)/'b'});self.assertEqual(out['mode'],'batched_model');self.assertIn(out['report']['status'],('ok','partial'),out['report']);self.assertGreater(len(out['evidence']['observations']),1280);self.assertEqual(canonical(unpack_evidence(t.data['evidence'])),canonical(out['evidence']));retr.assert_called_once();self.assertEqual(t.data['retrieved_untrusted_data'],k['chunks'])
    def test_exact_sampling_and_missing_hud(self):
        import cv2,numpy as np
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);video=p/'test.avi';writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),30,(320,240));self.assertTrue(writer.isOpened())
            for i in range(90):writer.write(np.full((240,320,3),i,dtype=np.uint8))
            writer.release();data={'metadata':{'video_name':video.name,'video_fps':30,'resolution':[320,240]},'timeline':[{'frame_index':i,'timestamp':i/30,'screen':'gameplay','screen_confidence':.9} for i in range(0,90,15)]};hud=p/'hud.json';hud.write_text(json.dumps(data));s=prepare(video,hud,0,3,None,p/'input',width=320,sampling_fps=2);self.assertEqual([f['frame_index'] for f in s['frames']],list(range(0,90,15)));self.assertEqual([f['timestamp_s'] for f in s['frames']],[i/2 for i in range(6)])
            data['timeline'].pop(2);hud.write_text(json.dumps(data));self.assertRaisesRegex(ValueError,'missing 1 exact',prepare,video,hud,0,3,None,p/'missing',width=320,sampling_fps=2)
    def test_token_guard(self):
        import io
        m=LocalModel('http://localhost:8080/v1','mock',max_tokens=20);m.text_context_limit=1060
        def fake(req,timeout):
            self.assertEqual(req.full_url,'http://localhost:8080/tokenize');return io.BytesIO(b'{"tokens":[1,2,3,4,5,6,7,8,9,10]}')
        with patch('spectre.llm_client.urllib.request.urlopen',side_effect=fake) as mock:
            self.assertRaisesRegex(ValueError,'exceeds configured context',m.check_text_context,'system','user');self.assertEqual(mock.call_count,2)
            m.text_context_limit=2000;m.check_text_context('system','user')
        with patch('spectre.llm_client.urllib.request.urlopen',side_effect=OSError):self.assertRaisesRegex(ValueError,'Cannot verify tactical context',m.check_text_context,'system','user')

if __name__=='__main__':unittest.main(verbosity=2)
