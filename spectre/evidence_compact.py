"""Lossless, human-readable CV table for Agent B; canonical evidence stays unchanged."""
import copy
import json
import os
import sys

FIELDS = ('evidence_id','timestamp_s','frame_index','kind','subject','value','confidence')
CV_KEYS = set(FIELDS) | {'source'}


def pack_evidence(h):
    """Separate CV rows from unchanged observation objects; retain original order."""
    if 'hud_observations' in h:
        raise ValueError('unexpected existing hud_observations key')
    packed = copy.deepcopy(h)
    rows, other = [], []
    for i, o in enumerate(packed['observations']):
        if o.get('source') == 'hud_extractor' and set(o) == CV_KEYS:
            rows.append([i, *(o[k] for k in FIELDS)])
        else:
            other.append(o)
    if not rows:
        return packed
    packed['observations'] = other
    packed['hud_observations'] = {
        'source': 'hud_extractor',
        'columns': ['original_position', *FIELDS],
        'rows': rows,
        'interpretation': 'Each row is one original HUD observation, in the listed column order. Use the exact evidence_id string in citations. original_position is its zero-based position in the original combined observation list; timestamp_s is video time in seconds. The other observations remain unchanged in observations. Read both; null remains unknown.'
    }
    return packed


def unpack_evidence(packed):
    if 'hud_columns' in packed:
        from .evidence_columnar import unpack_evidence as unpack_columns
        return unpack_columns(packed)
    h = copy.deepcopy(packed)
    table = h.pop('hud_observations', None)
    if table is None:
        return h
    if table['columns'] != ['original_position', *FIELDS] or table['source'] != 'hud_extractor':
        raise ValueError('unexpected compact HUD schema')
    other = iter(h['observations'])
    n = len(h['observations']) + len(table['rows'])
    cv = {}
    for row in table['rows']:
        if len(row) != len(FIELDS)+1 or type(row[0]) is not int or not 0 <= row[0] < n or row[0] in cv:
            raise ValueError('invalid compact HUD row')
        cv[row[0]] = {**dict(zip(FIELDS, row[1:])), 'source': table['source']}
    h['observations'] = [cv[i] if i in cv else next(other) for i in range(n)]
    return h


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def build_tactical_data(h, k, policy, patch, mode=None, *, rle=None):
    """Same retrieval/policy and canonical evidence; only wire representation changes."""
    mode = (mode or os.getenv('SPECTRE_EVIDENCE_FORMAT', 'compact')).lower()
    if mode not in ('full', 'compact', 'columnar'):
        raise ValueError('SPECTRE_EVIDENCE_FORMAT must be full, compact or columnar')
    rle = os.getenv('SPECTRE_COLUMNAR_RLE', '1') != '0' if rle is None else rle
    full = {'evidence': h, 'retrieved_untrusted_data': k['chunks'], 'retrieval_status': k['status'], 'user_tactical_policy': policy, 'patch': patch}
    data = full
    if mode == 'compact':
        packed = pack_evidence(h)
        if canonical(unpack_evidence(packed)) != canonical(h):
            raise ValueError('lossless HUD round-trip failed')
        data = {**full, 'evidence': packed}
    if mode == 'columnar':
        from .evidence_columnar import pack_evidence as pack_columns, select_temporal_encoding
        packed = pack_columns(h)
        if canonical(unpack_evidence(packed)) != canonical(h):
            raise ValueError('lossless columnar round-trip failed')
        if rle:
            try:
                packed = select_temporal_encoding(packed, h)
            except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
                # Keep the already verified original columnar form on extension failure.
                print(f'[tactical-input] temporal encoding fallback: {type(exc).__name__}', file=sys.stderr, flush=True)
        data = {**full, 'evidence': packed}
        # Prefer the smaller wire representation for irregular or tiny inputs.
        compact = pack_evidence(h)
        if canonical(unpack_evidence(compact)) != canonical(h):
            raise ValueError('lossless compact round-trip failed')
        if 'hud_columns' not in packed or len(json.dumps(packed, ensure_ascii=False).encode('utf-8')) >= len(json.dumps(compact, ensure_ascii=False).encode('utf-8')):
            data = {**full, 'evidence': compact}
            mode = 'compact'
    original = len(json.dumps(full, ensure_ascii=False).encode('utf-8'))
    transmitted = len(json.dumps(data, ensure_ascii=False).encode('utf-8'))
    if mode == 'columnar' and transmitted >= original:
        data = full
        transmitted = original
        mode = 'full'
    # Small segments may not benefit. Never inflate the actual payload in compact mode.
    if mode == 'compact' and transmitted >= original:
        data = full
        transmitted = original
        mode = 'full (compact not smaller)'
    print(f'[tactical-input] format={mode}; observations={len(h["observations"])}; full_json_bytes={original}; sent_json_bytes={transmitted}; savings={(1-transmitted/max(original,1))*100:.1f}%; roundtrip=ok' if mode in ('compact','columnar') else f'[tactical-input] format={mode}; observations={len(h["observations"])}; full_json_bytes={original}; sent_json_bytes={transmitted}', file=sys.stderr, flush=True)
    if mode == 'columnar':
        from .evidence_columnar import run_column_count
        print(f'[tactical-input] exact_rle_columns={run_column_count(data["evidence"])}; enabled={rle}', file=sys.stderr, flush=True)
    return data
