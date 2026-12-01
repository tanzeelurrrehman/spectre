"""Exercise the streaming adapter and envelope ownership without model weights."""
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from .agents import E_SCHEMA, envelope, EvidenceAgent
from .contracts import ContractError, evidence
from .llm_client import LocalModel


def sse(body, finish='stop'):
    chunks = [dict(choices=[dict(index=0, delta={'reasoning_content':'checking'})]),
              dict(choices=[dict(index=0, delta={'content':json.dumps(body)}, finish_reason=finish)]),
              dict(choices=[], usage={'completion_tokens':12})]
    return io.BytesIO((''.join('data: '+json.dumps(c)+'\n\n' for c in chunks)+'data: [DONE]\n\n').encode())


class BoundaryTests(unittest.TestCase):
    def test_model_body_and_stream(self):
        body = dict(status='ok', observations=[dict(frame=1, kind='enemy_knocked', subject='enemy', value=True, confidence=.8)], unknowns=[], errors=[])
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {'SPECTRE_DEBUG_DIR':temp,'SPECTRE_SCHEMA':'1'}), patch('urllib.request.urlopen', return_value=sse(body)) as call:
            img=Path(temp)/'frame.jpg';img.write_bytes(b'test')
            seg=dict(segment_id='input',start_s=540.,end_s=550.,frames=[dict(path=str(img),timestamp_s=540.,frame_index=32400)])
            result=EvidenceAgent(LocalModel('http://localhost:8080/v1','test')).run(seg)
            self.assertEqual(evidence(result,'input',540,550)['schema_version'],'1.0')
            self.assertEqual(result['observations'][0]['frame_index'],32400)
            self.assertEqual(result['observations'][0]['source'],'video_frame')
            payload=json.loads(call.call_args.args[0].data)
            self.assertEqual(payload['response_format']['schema'],E_SCHEMA)
            self.assertTrue(payload['stream'])
            self.assertEqual(json.loads(next(Path(temp).glob('*/final.txt')).read_text()),body)
            self.assertEqual(json.loads(next(Path(temp).glob('*/metadata.json')).read_text())['usage']['completion_tokens'],12)
    def test_application_owns_envelope(self):
        result=envelope(dict(status='ok',observations=[],unknowns=[],errors=[],segment_id='wrong'),'input',E_SCHEMA)
        self.assertEqual(result['segment_id'],'input')
    def test_truncation_saved_and_rejected(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {'SPECTRE_DEBUG_DIR':temp}), patch('urllib.request.urlopen', return_value=sse({'status':'ok'},'length')):
            with self.assertRaises(ValueError):
                LocalModel('http://localhost/v1','test').generate('system',{},schema=E_SCHEMA)
            self.assertTrue(next(Path(temp).glob('*/final.txt')).is_file())

if __name__=='__main__': unittest.main()
