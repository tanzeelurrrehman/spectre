"""Regression tests for actual log-derived failure shapes, mocked SSE, real retrieval in v2 suite."""
import io,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from spectre.agents import EvidenceAgent, tactical_body, T_SCHEMA
from spectre.llm_client import LocalModel
from spectre.tests.coaching_v2 import MockVisual,segment
from spectre.test_boundary_fix import sse
from spectre.orchestrator import run,Trace
from spectre.resume_coach import RecordedVisual

class V3Tests(unittest.TestCase):
    def test_log_shape_normalized(self):
        s=segment();s['frames'].append(dict(path='other.jpg',frame_index=32520,timestamp_s=542.))
        rows=[dict(frame=1,kind='self_shield',subject='self',value=66,confidence=1),dict(frame=1,kind='teammate_downed',subject='teammate1',value=True,confidence=1),dict(frame=1,kind='enemy_knocked',subject='enemy',value='isq_st',confidence=1),dict(frame=2,kind='enemy_knocked',subject='enemy',value='Seer2156',confidence=1)]
        h=EvidenceAgent(MockVisual(rows)).run(s)
        self.assertEqual(h['status'],'ok');self.assertEqual(sum(o['kind']=='enemy_knocked' and o['value'] is True for o in h['observations']),2)
        self.assertEqual([o['value'] for o in h['observations'] if o['kind']=='knock_notification_label'],['isq_st','Seer2156'])
        self.assertFalse(any(o['kind']=='self_shield' for o in h['observations']))
        self.assertEqual([o['value'] for o in h['observations'] if o['kind']=='health' and o['subject']=='teammate1'],[None])
    def test_uncertain_knock_not_promoted(self):
        h=EvidenceAgent(MockVisual([dict(frame=1,kind='enemy_knocked',subject='enemy',value='not confirmed',confidence=.5)])).run(segment())
        self.assertFalse(any(o['kind']=='enemy_knocked' and o['value'] is True for o in h['observations']));self.assertEqual(h['status'],'partial')
    def test_non_thinking_requested(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'SPECTRE_DEBUG_DIR':d,'SPECTRE_TACTICAL_THINKING':'off'}),patch('urllib.request.urlopen',return_value=sse({'status':'ok'})) as call:
            LocalModel('http://localhost/v1','test').generate('system',{},schema=T_SCHEMA,stage='tactical')
            payload=json.loads(call.call_args.args[0].data);self.assertEqual(payload['chat_template_kwargs'],{'enable_thinking':False});self.assertEqual(payload['temperature'],.7)
    def test_guard(self):
        chunk={'choices':[{'delta':{'reasoning_content':'wait '*20}}]}; stream=io.BytesIO(('data: '+json.dumps(chunk)+'\n\n').encode())
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'SPECTRE_DEBUG_DIR':d,'SPECTRE_TACTICAL_REASONING_MAX_CHARS':'40'}),patch('urllib.request.urlopen',return_value=stream):
            with self.assertRaisesRegex(TimeoutError,'reasoning guard'):LocalModel('http://localhost/v1','test').generate('system',{},stage='tactical')
            self.assertIn('reasoning guard',json.loads(next(Path(d).glob('*/metadata.json')).read_text())['error'])
    def test_cancel_preserves_evidence(self):
        class CancelClient:
            def search(self,*args,**kwargs):raise KeyboardInterrupt
        raw={'status':'ok','observations':[dict(frame=1,kind='enemy_knocked',subject='enemy',value='isq_st',confidence=1)],'unknowns':[],'errors':[]}
        out=run(segment(),CancelClient(),RecordedVisual(raw),object(),Trace(),mode_override='recorded_visual_live_tactical')
        self.assertEqual(out['mode'],'recorded_visual_live_tactical');self.assertIsNotNone(out['evidence']);self.assertEqual(out['report']['status'],'failed');self.assertTrue(any(r['event']=='run_cancelled' for r in out['trace']))
if __name__=='__main__':unittest.main(verbosity=2)
