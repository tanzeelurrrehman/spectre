"""Exact encoding regressions: actual package boundary, no model/GPU required."""
import copy
import json
import random
import unittest
from unittest.mock import patch
from spectre.evidence_columnar import (canonical, decode, encode_runs, pack_evidence,
    select_temporal_encoding, run_column_count, wire_bytes)
from spectre.evidence_compact import build_tactical_data, unpack_evidence
from spectre.tests.test_evidence_columnar import fixture
from spectre.contracts import report

K = {'status':'ok','chunks':[{'chunk_id':'test','text':'unchanged RAG'}]}
POLICY = ['unchanged doctrine']


def stable_fixture():
    h = fixture(600)
    for o in h['observations']:
        if o['source'] == 'hud_extractor' and o['kind'] in ('health','shield') and o['value'] is not None:
            index = (o['frame_index']-64800)//12
            o['value'] = [98,75,52,25,0,100][index//100]
            o['confidence'] = [.99,.95,.99][index//200]
    return h


class TemporalEncodingTests(unittest.TestCase):
    def test_numeric_types_nested_values(self):
        values = [1,1,1.0,1.0,False,False,0,0,-0.0,-0.0,None,None,{'a':[1,False]}, {'a':[1,False]}, 'é', 'é']
        enc=encode_runs(values)
        self.assertEqual(canonical(decode(json.loads(json.dumps(enc)),len(values))),canonical(values))
        self.assertEqual(len(enc['runs']),8)
        self.assertEqual(decode(encode_runs([]),0),[])

    def test_invalid_runs(self):
        for col in ({'runs':[[0,1,1],[2,4,2]]}, {'runs':[[0,2,1],[1,4,2]]},
                    {'runs':[[0,5,1]]}, {'runs':[[0,2,1]]}, {'runs':[[False,4,1]]},
                    {'runs':[[0,0,1]]}, {'runs':'bad'}, {'runs':[[0,4]]}):
            with self.subTest(col=col),self.assertRaises(ValueError):decode(col,4)

    def check_wire(self,h):
        before=canonical(h)
        old=build_tactical_data(h,K,POLICY,'unknown','columnar',rle=False)
        new=build_tactical_data(h,K,POLICY,'unknown','columnar',rle=True)
        for data in (old,new):
            decoded=unpack_evidence(json.loads(json.dumps(data,ensure_ascii=False))['evidence'])
            self.assertEqual(canonical(decoded),before)
            self.assertEqual(data['retrieved_untrusted_data'],K['chunks'])
            self.assertEqual(data['user_tactical_policy'],POLICY)
        self.assertLessEqual(wire_bytes(new),wire_bytes(old))
        self.assertEqual(canonical(h),before)
        return old,new

    def test_600_sample_piecewise(self):
        h=stable_fixture();old,new=self.check_wire(h)
        self.assertGreater(run_column_count(new['evidence']),0)
        self.assertLess(wire_bytes(new),wire_bytes(old))
        self.assertEqual(new['evidence']['observations'],old['evidence']['observations'])
        for key in ('frame_index','timestamp_s'):
            self.assertEqual(new['evidence']['hud_columns'][key],old['evidence']['hud_columns'][key])
        print('Piecewise 600-sample fixture:',len(h['observations']),'observations;',wire_bytes(old),'->',wire_bytes(new),'bytes')

    def test_original_600_sample_fixture(self):
        h=fixture(600);old,new=self.check_wire(h)
        print('Existing 600-sample fixture:',len(h['observations']),'observations;',wire_bytes(old),'->',wire_bytes(new),'bytes')

    def test_missing_extra_duplicate_shuffled(self):
        h=stable_fixture();h['observations']=h['observations'][::2]
        h['observations'][0]['extra']={'unmodified':True};h['observations'][1]['evidence_id']='nonstandard'
        h['observations'].append(copy.deepcopy(h['observations'][10]))
        random.Random(4).shuffle(h['observations']);self.check_wire(h)

    def test_no_gain(self):
        h=fixture(3);old,new=self.check_wire(h);self.assertEqual(old,new)

    def test_fallback_on_roundtrip_error(self):
        h=stable_fixture();old=build_tactical_data(h,K,POLICY,'unknown','columnar',rle=False)
        with patch('spectre.evidence_columnar.select_temporal_encoding',side_effect=ValueError('injected')):
            new=build_tactical_data(h,K,POLICY,'unknown','columnar',rle=True)
        self.assertEqual(new,old)

    def test_default_and_off_switch(self):
        h=stable_fixture()
        with patch.dict('os.environ',{'SPECTRE_EVIDENCE_FORMAT':'columnar','SPECTRE_COLUMNAR_RLE':'1'}):
            self.assertGreater(run_column_count(build_tactical_data(h,K,POLICY,'unknown')['evidence']),0)
        with patch.dict('os.environ',{'SPECTRE_EVIDENCE_FORMAT':'columnar','SPECTRE_COLUMNAR_RLE':'0'}):
            self.assertEqual(run_column_count(build_tactical_data(h,K,POLICY,'unknown')['evidence']),0)

    def test_live_boundary_valid_citation(self):
        from spectre.agents import TacticalAgent
        h=stable_fixture();target=next(o for o in h['observations'] if o['kind']=='health' and o['subject']=='self')
        class Model:
            def generate(self,prompt,data,**kwargs):
                self.data=data
                return {'status':'ok','summary':'Health observation','events':[{'claim':'Health observation','evidence_ids':[target['evidence_id']],'confidence':.8}],'recommendations':[],'errors':[],'uncertainties':[]}
        m=Model()
        with patch('spectre.agents.retrieve_for_model',return_value=K),patch.dict('os.environ',{'SPECTRE_EVIDENCE_FORMAT':'columnar','SPECTRE_COLUMNAR_RLE':'1'}):
            r,_=TacticalAgent(None,m,POLICY).run(h,'unknown')
        self.assertGreater(run_column_count(m.data['evidence']),0)
        self.assertEqual(canonical(unpack_evidence(m.data['evidence'])),canonical(h))
        self.assertEqual(report(r,h,K['chunks'],1080,1200)['status'],'ok')

    def test_replay_and_measure_same_wire(self):
        import tempfile
        from pathlib import Path
        from spectre.measure_evidence import measure
        from spectre.replay_tactical import main
        h=stable_fixture(); target=next(o for o in h['observations'] if o['kind']=='health' and o['subject']=='self')
        class Model:
            def __init__(self,*args):pass
            def generate(self,prompt,data,**kw):
                self.__class__.data=data
                return {'status':'ok','summary':'Health observation','events':[{'claim':'Health observation','evidence_ids':[target['evidence_id']],'confidence':.8}],'recommendations':[],'errors':[],'uncertainties':[]}
        with tempfile.TemporaryDirectory() as d:
            r=Path(d)/'run'; (r/'input').mkdir(parents=True);(r/'result').mkdir()
            (r/'input/segment.json').write_text(json.dumps({'segment_id':'input','start_s':1080,'end_s':1200,'sampling_fps':5}))
            (r/'result/evidence.json').write_text(json.dumps(h));(r/'result/retrieval.json').write_text(json.dumps(K))
            policy=Path(d)/'policy.json';policy.write_text(json.dumps(POLICY));out=Path(d)/'replay'
            with patch('spectre.replay_tactical.LocalModel',Model),patch('sys.argv',['replay','--run',str(r),'--out',str(out),'--format','columnar','--model','mock','--policy',str(policy)]),patch.dict('os.environ',{'SPECTRE_COLUMNAR_RLE':'1'}):
                self.assertEqual(main(),0)
            data=json.loads((out/'input.json').read_text());self.assertEqual(data,Model.data)
            self.assertEqual(canonical(unpack_evidence(data['evidence'])),canonical(h))
            self.assertGreater(json.loads((out/'source.json').read_text())['exact_rle_columns'],0)
            metrics=measure(r,policy)
            self.assertEqual(metrics['formats']['columnar']['json_bytes'],wire_bytes(data))
            self.assertGreater(metrics['formats']['columnar']['byte_reduction_vs_legacy_columnar_pct'],0)

if __name__=='__main__':unittest.main(verbosity=2)
