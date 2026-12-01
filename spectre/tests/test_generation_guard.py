import io,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from spectre.perception.generation_guard import StreamingObservationGuard,EvidenceGenerationError,validate_observations
from spectre.agents import EvidenceAgent
from spectre.llm_client import LocalModel
from spectre.batched import perceive
from spectre.orchestrator import Trace,run
from spectre.tests.test_batched import samples,obs
from spectre.test_boundary_fix import sse


def response(rows):
    return dict(status='ok',observations=rows,unknowns=[],errors=[])

def loop():
    return response([obs(1,'environment','cover',f'Metal property {i}') for i in range(70)])

def good():
    return response([obs(1,'environment','environment',v) for v in ('wall','door','zipline','stair')] + [obs(1,'weapon_switch','self','Mastiff'),obs(1,'enemy_knocked','enemy_1',True),obs(2,'enemy_knocked','enemy_2',True)])

class Model:
    def __init__(self,results):self.results=iter(results);self.calls=[];self.last_metadata=None
    def generate(self,prompt,data,frames,**kw):
        self.calls.append((prompt,data,frames));self.last_metadata={'call':len(self.calls)};r=next(self.results)
        if isinstance(r,BaseException):raise r
        return r

class GuardTests(unittest.TestCase):
    def test_good_scene_and_combat(self):
        validate_observations(good())
        # Repeated state at different timestamps is not a same-frame loop.
        validate_observations(response([obs(i,'environment','cover','wall') for i in range(1,51)]))
    def test_fragmented_stream(self):
        g=StreamingObservationGuard();s=json.dumps(loop());consumed=0
        with self.assertRaisesRegex(EvidenceGenerationError,'scene descriptions'):
            for c in s:
                consumed+=1;g.feed(c)
        self.assertLess(consumed,len(s)//3)
        self.assertEqual(g.guard.scenes[1],9)
    def test_repeat_and_total(self):
        with self.assertRaisesRegex(EvidenceGenerationError,'identical'):
            validate_observations(response([obs(1,'weapon_switch','self','Mastiff')]*3))
        with self.assertRaisesRegex(EvidenceGenerationError,'>16'):
            validate_observations(response([obs(1,'action','self',str(i)) for i in range(17)]))
    def test_retry_and_same_frames(self):
        m=Model([loop(),good()]);a=EvidenceAgent(m);h=a.run(samples(2),previous_visual={'observations':[]})
        self.assertEqual(h['status'],'ok');self.assertEqual(len(m.calls),2);self.assertEqual(m.calls[0][2],m.calls[1][2]);self.assertIn('previous_batch_visual_context',m.calls[0][1]);self.assertNotIn('previous_batch_visual_context',m.calls[1][1]);self.assertIn('RECOVERY',m.calls[1][0]);self.assertEqual([x['status'] for x in a.last_attempts],['rejected','accepted']);self.assertFalse(any('Metal' in str(x['value']) for x in h['observations']))
    def test_exhausted_retry(self):
        m=Model([loop(),loop()]);a=EvidenceAgent(m)
        with self.assertRaisesRegex(ValueError,'after one retry'):a.run(samples(2))
        self.assertEqual(len(m.calls),2);self.assertIsNone(a.last_candidate)
    def test_batch_manifest_and_previous_preserved(self):
        m=Model([good(),loop(),good()]);s=samples(4)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'b';perceive(s,m,p,Trace(),size=2,overlap=0);manifest=json.loads((p/'manifest.json').read_text());self.assertEqual(len(manifest['batches'][0]['generation_attempts']),1);self.assertEqual(len(manifest['batches'][1]['generation_attempts']),2);self.assertTrue((p/'batch_0001/evidence.json').exists())
    def test_failed_second_attempt_withholds_coaching(self):
        m=Model([good(),loop(),loop()]);s=samples(4)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'b';out=run(s,None,m,object(),batch_config={'directory':p,'size':2,'overlap':0})
            self.assertEqual(out['report']['status'],'failed');self.assertIn('after one retry',out['report']['errors'][0]);self.assertTrue((p/'batch_0001/evidence.json').exists());manifest=json.loads((p/'manifest.json').read_text());self.assertEqual(manifest['status'],'failed');self.assertEqual(len(manifest['batches'][1]['generation_attempts']),2)
    def test_no_retry_for_timeout_or_cancel(self):
        for exc in (TimeoutError('transport'),KeyboardInterrupt()):
            m=Model([exc]);a=EvidenceAgent(m)
            with self.assertRaises(type(exc)):a.run(samples(2))
            self.assertEqual(len(m.calls),1)
    def test_live_adapter_guard_and_tactical_unchanged(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'SPECTRE_DEBUG_DIR':d,'SPECTRE_EVIDENCE_THINKING':'off','SPECTRE_EVIDENCE_OUTPUT_CAP':'4096'}):
            model=LocalModel('http://localhost/v1','test',max_tokens=20000)
            with patch('urllib.request.urlopen',return_value=sse(loop())) as call:
                with self.assertRaises(EvidenceGenerationError):model.generate('system',{},stage='evidence')
                self.assertEqual(json.loads(call.call_args.args[0].data)['max_tokens'],4096)
            self.assertIn('repetition guard',model.last_metadata['error']);self.assertTrue((Path(model.last_metadata['diagnostics'])/'final.txt').exists())
            with patch('urllib.request.urlopen',return_value=sse(loop())) as call:
                self.assertEqual(model.generate('system',{},stage='tactical'),loop());self.assertEqual(json.loads(call.call_args.args[0].data)['max_tokens'],20000)
    def test_length_retryable(self):
        chunk={'choices':[{'delta':{'content':'{"observations":['},'finish_reason':'length'}]}
        stream=io.BytesIO(('data: '+json.dumps(chunk)+'\n\ndata: [DONE]\n').encode())
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'SPECTRE_DEBUG_DIR':d}),patch('urllib.request.urlopen',return_value=stream):
            with self.assertRaisesRegex(EvidenceGenerationError,'output token limit'):LocalModel('http://localhost/v1','test').generate('system',{},stage='evidence')

if __name__=='__main__':unittest.main()
