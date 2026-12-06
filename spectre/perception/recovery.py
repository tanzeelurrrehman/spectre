"""Stateful Agent A: normal overlap, verified non-overlap recovery, bounded splitting."""
import copy, sys
from .temporal_state import compact_state, split_rows

MIN_SPLIT_IMAGES=16
RECOVERY='\nRECOVERY: The previous generation was rejected. Inspect only the supplied current images. Historical state remains context, not evidence. Use local image labels, advance chronologically, and do not repeat observations.'
SPLIT='\nRECOVERY SUBWINDOW: Use only local image labels. The supplied historical state may include accepted observations from an earlier subwindow. Do not copy them as new evidence. Report new or changed visible events, including contradictions and uncertain continuity.'

def generate_with_recovery(model,prompt,data,paths,schema,attempts,validate,rejection,*,history_rows=(),skip_overlap=0):
    count=len(paths)
    if not 0<=skip_overlap<count:raise ValueError('invalid overlap skip')
    total_cap=schema['properties']['observations']['maxItems']
    parent_meta=data['frame_metadata']
    def request(p,d,images,sc,mode,lo,hi):
        record={'attempt':len(attempts)+1,'recovery_mode':mode,'image_count':len(images),'parent_image_range':[lo+1,hi],
                'previous_visual':False,'state_rows':len(d['historical_state']['rows']),'state_as_of_s':d['historical_state']['as_of_s'],
                'skipped_overlap':skip_overlap if mode!='normal' else 0,'verified_overlap_available':skip_overlap}
        print(f"[evidence-state] mode={mode}; images={len(images)}; state_rows={record['state_rows']}; skipped_overlap={record['skipped_overlap']}; verified_overlap_available={skip_overlap}",file=sys.stderr,flush=True)
        try:
            body=model.generate(p,d,images,schema=sc,stage='evidence')
            validate(body)
            if not isinstance(body,dict) or body.get('status') not in ('ok','partial') or not isinstance(body.get('observations'),list):raise rejection('visual response has no usable status/observations')
            if len(body['observations'])>sc['properties']['observations']['maxItems']:raise rejection('response exceeds observation schema limit')
            for row in body['observations']:
                if not isinstance(row,dict) or type(row.get('frame')) is not int or not 1<=row['frame']<=len(images):raise rejection('response contains invalid local frame label')
            record['status']='accepted';return body
        except rejection as exc:
            record.update(status='rejected',reason=str(exc));raise
        except BaseException as exc:
            record.update(status='failed',reason=f'{type(exc).__name__}: {exc}');raise
        finally:
            record['model_metrics']=copy.deepcopy(getattr(model,'last_metadata',None));attempts.append(record)
    def window(lo,hi,rows):
        d={k:v for k,v in data.items() if k not in ('frame_metadata','interval_s','batch_metadata','historical_state','previous_batch_visual_context')}
        meta=[dict(m,frame=i+1) for i,m in enumerate(parent_meta[lo:hi])]
        d.update(frame_metadata=meta,interval_s=[meta[0]['timestamp_s'],meta[-1]['timestamp_s']],historical_state=compact_state(rows,meta[0]['timestamp_s'],meta[0]['source_frame_index']),
                 recovery_window={'parent_image_range':[lo+1,hi],'local_image_count':hi-lo,'verified_overlap_skipped':skip_overlap})
        # Rebuilt local metadata; never pass stale parent image ranges.
        parent=data.get('batch_metadata') or {}; g=parent.get('global_sample_range')
        d['batch_metadata']={'current_images':hi-lo,'overlap_with_previous':0 if skip_overlap or lo else min(parent.get('overlap_with_previous',0) or 0,hi-lo),
            'overlapping_image_range':None,'new_image_range':[1,hi-lo]}
        # On safe fallback with no verified coverage, preserve declared overlap in local metadata.
        overlap=parent.get('overlapping_image_range')
        if not skip_overlap and isinstance(overlap,(list,tuple)) and len(overlap)==2 and type(overlap[1])==int:
            local=max(0,min(hi,overlap[1])-lo)
            d['batch_metadata'].update(overlap_with_previous=local,overlapping_image_range=[1,local] if local else None,new_image_range=[local+1,hi-lo] if local<hi-lo else None)
        if isinstance(g,(list,tuple)) and len(g)==2 and type(g[0])==int:d['batch_metadata']['global_sample_range']=[g[0]+lo,g[0]+hi-1]
        if 'batch_number' in parent:d['batch_metadata']['batch_number']=parent['batch_number']
        sc=copy.deepcopy(schema);sc['properties']['observations']['maxItems']=max(1,total_cap*hi//count-total_cap*lo//count);sc['properties']['observations']['items']['properties']['frame']['maximum']=hi-lo
        return d,sc
    def merge(pieces):
        merged={'status':'partial' if any(b['status']=='partial' for _,b in pieces) else 'ok','observations':[],'unknowns':[],'errors':[]}
        for lo,b in pieces:
            merged['observations'].extend(dict(r,frame=r['frame']+lo) for r in b['observations'])
            for key in ('unknowns','errors'):
                for val in b.get(key,[]) if isinstance(b.get(key),list) else []:
                    if isinstance(val,str) and val not in merged[key]:merged[key].append(val)
        merged['observations'].sort(key=lambda r:r['frame'])
        try:validate(merged)
        except rejection as exc:
            attempts[-1].update(merge_status='rejected',merge_reason=str(exc));raise ValueError('merged recovery rejected: '+str(exc)) from exc
        attempts[-1]['merge_status']='accepted';return merged
    try:return request(prompt,data,paths,schema,'normal',0,count)
    except rejection as exc:print(f'[evidence-retry] {exc}; retrying {count-skip_overlap} images with compact state; verified overlap omitted={skip_overlap}',file=sys.stderr,flush=True)
    lo=skip_overlap;d,sc=window(lo,count,history_rows)
    try:
        b=request(prompt+RECOVERY,d,paths[lo:],sc,'state_no_overlap' if lo else 'state_retry_all',lo,count)
    except rejection as exc:
        if count-lo<MIN_SPLIT_IMAGES:raise ValueError('visual generation failed after state retry: '+str(exc)) from exc
        print(f'[evidence-retry] {exc}; splitting remaining {count-lo} images; state retained',file=sys.stderr,flush=True)
    else:return merge([(lo,b)])
    mid=lo+(count-lo)//2;pieces=[];rolling=list(history_rows)
    for start,end in ((lo,mid),(mid,count)):
        d,sc=window(start,end,rolling)
        try:b=request(prompt+SPLIT,d,paths[start:end],sc,'state_split',start,end)
        except rejection as exc:raise ValueError(f'visual generation failed during state split ({start+1}-{end}): {exc}') from exc
        pieces.append((start,b));rolling.extend(split_rows(b,d['frame_metadata']))
    return merge(pieces)
