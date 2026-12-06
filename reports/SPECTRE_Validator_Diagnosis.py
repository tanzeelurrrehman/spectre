"""Reproduce the offline wipe-encoding diagnosis from the repository root.
Reads saved artifacts only. Does not call models/MCP or modify the run files.
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from spectre.contracts import asserts_wipe, finalize_report


def main():
    runs = Path('runs')
    base = runs / 'gameplay_0119041b41be'
    read = lambda path: json.loads(path.read_text())
    segment = read(base / 'input/segment.json')
    evidence = read(base / 'result/evidence.json')
    normalized = copy.deepcopy(evidence)
    obs = next(o for o in normalized['observations'] if o['evidence_id'] == 'vis_533_271')
    assert (obs['kind'], obs['subject'], obs['value'], obs['confidence']) == ('combat', 'enemy', 'squad_wipe', 1.0)
    obs.update(kind='squad_wipe', value=True)
    result = {'test': 'Normalize exactly one wipe observation in memory',
              'evidence_id': obs['evidence_id'], 'evidence_status': evidence['status'],
              'low_confidence_non_null': sum(o['confidence'] < .7 and o['value'] is not None for o in evidence['observations']),
              'cases': []}
    for label, path in [('End-to-end 35B', base / 'result'),
                        ('9B', runs / 'E11_qwen9b_live_rag29'),
                        ('4B', runs / 'E12_qwen4b_live_rag29'),
                        ('35B', runs / 'E13_qwen36_live_rag29')]:
        candidate = read(path / 'candidate_report.json')
        chunks = read(path / 'retrieval.json')['chunks']
        def check(h):
            return finalize_report(candidate, h, chunks, segment['start_s'], segment['end_s'])
        original, changed = check(evidence), check(normalized)
        assert original == read(path / 'report.json'), f'{label}: original report differs'
        def stats(r):
            return {'events': len(r['events']), 'recommendations': len(r['recommendations']), 'status': r['status'], 'errors': r['errors']}
        result['cases'].append({'model': label, 'original': stats(original), 'normalized': stats(changed)})
    phrase = 'lack of a confirmed squad wipe at that exact moment'
    result['negation_test'] = {'text': phrase, 'expected_assertion': False, 'actual_assertion': asserts_wipe(phrase)}
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
