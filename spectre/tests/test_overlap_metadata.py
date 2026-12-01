"""Verify actual model-facing metadata and unchanged evidence behavior."""
import json,tempfile,unittest
from pathlib import Path
from spectre.agents import EvidenceAgent
from spectre.batched import perceive,windows,window_metadata
from spectre.orchestrator import Trace
from spectre.tests.test_batched import samples,Visual
from spectre.tests.test_generation_guard import Model,good,loop

class OverlapTests(unittest.TestCase):
    def test_production_windows_and_mapping(self):
        s=samples(150);s.update(sampling_fps=5,start_s=1485,end_s=1515)
        for i,(f,h) in enumerate(zip(s['frames'],s['hud'])):
            f['timestamp_s']=h['timestamp_s']=1485+i/5
        m=Visual()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'b';perceive(s,m,p,Trace(),size=50,overlap=13)
            expected=[([1,50],0,None,[1,50]),([38,87],13,[1,13],[14,50]),([75,124],13,[1,13],[14,50]),([112,150],13,[1,13],[14,39])]
            man=json.loads((p/'manifest.json').read_text())
            self.assertEqual(man['total_image_inputs'],189)
            for i,(call,(r,n,over,new)) in enumerate(zip(m.calls,expected),1):
                b=call['batch_metadata'];self.assertEqual(b['batch_number'],i);self.assertEqual(b['total_batches'],4);self.assertEqual(b['sampling_fps'],5)
                self.assertEqual((b['global_sample_range'],b['overlap_with_previous'],b['overlapping_image_range'],b['new_image_range']),(r,n,over,new))
                self.assertEqual(b['current_images'],r[1]-r[0]+1);self.assertEqual(b['overlap_timestamp_span_s'],2.4 if n else None)
                self.assertEqual([f['source_frame_index'] for f in call['frame_metadata']],[f['frame_index'] for f in s['frames'][r[0]-1:r[1]]])
                self.assertEqual(b,man['batches'][i-1]['batch_metadata']);self.assertEqual(b,json.loads((p/f'batch_{i:04d}/segment.json').read_text())['batch_metadata'])
    def test_zero_overlap_and_single_window(self):
        s=samples(5)
        for size in (2,8):
            plan=list(windows(5,size,0))
            for i,(a,b) in enumerate(plan,1):
                m=window_metadata(plan,i,s['frames'])
                self.assertEqual(m['overlap_with_previous'],0);self.assertIsNone(m['overlapping_image_range']);self.assertIsNone(m['overlap_timestamp_span_s']);self.assertEqual(m['new_image_range'],[1,b-a]);self.assertIsNone(m['sampling_fps'])
    def test_overlap_when_carry_disabled(self):
        m=Visual()
        with tempfile.TemporaryDirectory() as d:
            perceive(samples(17),m,Path(d)/'b',Trace(),carry=False)
            self.assertEqual(m.calls[1]['previous_batch_visual_context'],{});self.assertEqual(m.calls[1]['batch_metadata']['overlap_with_previous'],4)
    def test_retry_retains_metadata_and_images(self):
        m=Model([good(),loop(),good()]);s=samples(3)
        with tempfile.TemporaryDirectory() as d:
            perceive(s,m,Path(d)/'b',Trace(),size=2,overlap=1)
        first,retry=m.calls[1:];self.assertEqual(first[1]['batch_metadata'],retry[1]['batch_metadata']);self.assertEqual(first[1]['frame_metadata'],retry[1]['frame_metadata']);self.assertEqual(first[2],retry[2]);self.assertNotIn('previous_batch_visual_context',retry[1]);self.assertIn('Do not skip overlap images',retry[0]);self.assertIn('RECOVERY',retry[0])
    def test_unbatched_unchanged(self):
        m=Model([good()]);EvidenceAgent(m).run(samples(2));self.assertNotIn('batch_metadata',m.calls[0][1]);self.assertNotIn('source_frame_index',m.calls[0][1]['frame_metadata'][0])
if __name__=='__main__':unittest.main()
