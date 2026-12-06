"""Lossless HUD column encoding. No changes to perception or canonical evidence."""
import copy
import json
from collections import Counter

KEY = 'hud_columns'
FIELDS = {'source','evidence_id','timestamp_s','frame_index','subject','kind','value','confidence'}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def encode(values):
    # Compare serialized values: preserve e.g. 1 vs 1.0, False vs 0.
    keys = [canonical(v) for v in values]
    if not keys:
        return []
    key, count = Counter(keys).most_common(1)[0]
    default = values[keys.index(key)]
    sparse = {'default': default, 'exceptions': [[i,v] for i,v in enumerate(values) if keys[i] != key]}
    if count == len(values):
        return {'constant': default}
    return sparse if len(canonical(sparse)) < len(canonical(values)) else values


def decode(column, n):
    if isinstance(column, list):
        if len(column) != n: raise ValueError('column length mismatch')
        return column
    if not isinstance(column, dict): raise ValueError('invalid column encoding')
    if set(column) == {'runs'}:
        # Explicit local half-open intervals; no inferred timestamps or values.
        if not isinstance(column['runs'], list): raise ValueError('invalid runs')
        values = []
        for run in column['runs']:
            if not isinstance(run, list) or len(run) != 3: raise ValueError('invalid run')
            start, end, value = run
            if type(start) is not int or type(end) is not int or start != len(values) or not start < end <= n:
                raise ValueError('invalid run boundaries')
            values.extend([value] * (end-start))
        if len(values) != n: raise ValueError('incomplete run coverage')
        return values
    if set(column) == {'constant'}:
        return [column['constant']] * n
    if set(column) != {'default','exceptions'}: raise ValueError('invalid column encoding')
    values = [column['default']] * n
    seen = set()
    for i,v in column['exceptions']:
        if type(i) is not int or not 0 <= i < n or i in seen: raise ValueError('invalid exception index')
        seen.add(i); values[i] = v
    return values


def pack_evidence(h):
    if KEY in h or 'hud_observations' in h: raise ValueError('evidence already packed')
    result = copy.deepcopy(h)
    axes, axis_map, channels, other, positions = [], {}, {}, [], {}
    for pos,o in enumerate(result['observations']):
        if (o.get('source') != 'hud_extractor' or set(o) != FIELDS or
            type(o['frame_index']) is not int or not isinstance(o['subject'],str) or not isinstance(o['kind'],str) or
            o['evidence_id'] != f"cv_{o['frame_index']}_{o['subject']}_{o['kind']}"):
            other.append(o); continue
        axis = (o['frame_index'], canonical(o['timestamp_s']))
        if axis not in axis_map:
            axis_map[axis] = len(axes); axes.append((o['frame_index'],o['timestamp_s']))
        i = axis_map[axis]; key = (o['subject'],o['kind'])
        channel = channels.setdefault(key,{})
        if i in channel: # Preserve duplicate/conflicting records as ordinary observations.
            other.append(o); continue
        channel[i] = (o['value'],o['confidence']); positions[(key,i)] = pos
    if not channels: return result
    result['observations'] = other
    table = {'version':1,'frame_index':[a[0] for a in axes], 'timestamp_s':[a[1] for a in axes], 'channels':[],
        'interpretation': 'Read HUD columns and ordinary observations together. Shared frame_index and timestamp_s arrays are aligned by zero-based sample index. Each channel gives subject and kind. If sample_indices is omitted, its values/confidences align with all shared samples; otherwise they align with those listed sample indices in order. Arrays are literal; constant repeats for every present sample; default applies except at listed [local column index,value] exceptions. Missing samples have no observation; null is unknown, not zero. For each present sample, its exact existing evidence ID is cv_<source frame_index>_<subject>_<kind> (not the array index). Cite that ID or an explicit ordinary observation ID. Do not infer state during missing samples. Optional original_positions is reconstruction metadata only.'}
    result[KEY] = table
    for key, rows in channels.items():
        indices = sorted(rows)
        entry = {'subject':key[0],'kind':key[1], 'values':encode([rows[i][0] for i in indices]),'confidence':encode([rows[i][1] for i in indices])}
        if indices != list(range(len(axes))): entry['sample_indices'] = indices
        table['channels'].append(entry)
    # Normal pipeline is stable time sort of CV then visual records. For unusual order,
    # keep exact original positions, rather than altering evidence order.
    if canonical(unpack_evidence(result)) != canonical(h):
        for entry in table['channels']:
            key = (entry['subject'],entry['kind'])
            indices = entry.get('sample_indices',range(len(axes)))
            entry['original_positions'] = [positions[(key,i)] for i in indices]
    if canonical(unpack_evidence(result)) != canonical(h): raise ValueError('columnar round-trip failed')
    return result


def unpack_evidence(packed):
    h = copy.deepcopy(packed); table = h.pop(KEY,None)
    if table is None: return h
    if table['version'] != 1: raise ValueError('unknown columnar version')
    frames, times = table['frame_index'],table['timestamp_s']
    if len(frames) != len(times): raise ValueError('axis length mismatch')
    n = len(frames); records = []; positioned = {}; explicit = any('original_positions' in c for c in table['channels'])
    for c in table['channels']:
        indices = c.get('sample_indices',list(range(n)))
        if any(type(i) is not int or not 0 <= i < n for i in indices) or len(set(indices)) != len(indices): raise ValueError('invalid sample indices')
        values = decode(c['values'],len(indices)); conf = decode(c['confidence'],len(indices))
        if explicit and len(c['original_positions']) != len(indices): raise ValueError('position length mismatch')
        for j,(i,v,q) in enumerate(zip(indices,values,conf)):
            subject,kind = c['subject'],c['kind']
            o = dict(source='hud_extractor',evidence_id=f'cv_{frames[i]}_{subject}_{kind}',frame_index=frames[i],timestamp_s=times[i],subject=subject,kind=kind,value=v,confidence=q)
            records.append(o)
            if explicit:
                p = c['original_positions'][j]
                if type(p) is not int or p in positioned: raise ValueError('invalid original position')
                positioned[p] = o
    if explicit:
        total = len(records)+len(h['observations'])
        if any(not 0 <= p < total for p in positioned): raise ValueError('position out of range')
        other = iter(h['observations']); h['observations'] = [positioned[i] if i in positioned else next(other) for i in range(total)]
    else:
        h['observations'] = sorted(records+h['observations'],key=lambda o:o['timestamp_s'])
    return h


RLE_GUIDE = (' Runs are [start,end_exclusive,value] in local column indices, starting at zero. '
             'Every index from start through end_exclusive-1 has exactly that value. '
             'Map local indices through sample_indices when present; otherwise use the shared axes. '
             'Runs encode exact repeated observations, not interpolation or an event interval. '
             'Values and confidence columns may have different run boundaries.')


def wire_bytes(obj):
    # Match LocalModel.generate, including its JSON spacing and Unicode handling.
    return len(json.dumps(obj, ensure_ascii=False).encode('utf-8'))


def encode_runs(values):
    """Only consecutive canonical-equal JSON values can share a run."""
    runs = []
    previous = None
    for i, value in enumerate(values):
        key = canonical(value)
        if runs and key == previous:
            runs[-1][1] = i+1
        else:
            runs.append([i, i+1, value])
        previous = key
    return {'runs': runs}


def select_temporal_encoding(packed, original):
    """Optional extension to the verified legacy codec; never mutate inputs.

    Each channel independently chooses exact RLE only if smaller. The whole
    representation must also be smaller after the model-readable guide is added.
    A JSON wire round trip must reproduce the complete canonical handoff exactly.
    """
    if KEY not in packed:
        return packed
    candidate = copy.deepcopy(packed)
    table = candidate[KEY]
    changed = False
    for channel in table['channels']:
        n = len(channel.get('sample_indices', table['frame_index']))
        for field in ('values', 'confidence'):
            old = channel[field]
            new = encode_runs(decode(old, n))
            if wire_bytes(new) < wire_bytes(old):
                channel[field] = new
                changed = True
    if not changed:
        return packed
    table['interpretation'] += RLE_GUIDE
    if wire_bytes(candidate) >= wire_bytes(packed):
        return packed
    if canonical(unpack_evidence(json.loads(json.dumps(candidate, ensure_ascii=False)))) != canonical(original):
        raise ValueError('temporal columnar round-trip failed')
    return candidate


def run_column_count(packed):
    return sum(isinstance(c[field], dict) and 'runs' in c[field]
               for c in packed.get(KEY, {}).get('channels', [])
               for field in ('values', 'confidence'))
