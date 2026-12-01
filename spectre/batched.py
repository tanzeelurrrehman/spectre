"""Stateful sliding-window perception. Only exact duplicate visual records are merged."""
import json, sys, time
from pathlib import Path
from .agents import EvidenceAgent, detector_observations
from .contracts import evidence, require

MAX_SAMPLES=7200
# Explicit aggregate limits, separate from the legacy 64-frame contract.
MAX_OBSERVATIONS=MAX_SAMPLES*100
MAX_NOTES=MAX_SAMPLES*128

def save(path, obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def windows(n,size=16,overlap=4):
    require(type(n) is int and 1<=n<=MAX_SAMPLES and type(size) is int and 1<=size<=64 and type(overlap) is int and 0<=overlap<size,'invalid batch configuration')
    start=0
    while True:
        end=min(n,start+size)
        yield start,end
        if end==n:return
        start=end-overlap

def window_metadata(plan, number, frames, sampling_fps=None):
    """Describe actual overlap with the immediately preceding planned window.

    Image labels and global sample ordinals are 1-based, inclusive. Source
    frame indices remain original video indices. Timestamp span is not n/fps.
    """
    a,b=plan[number-1]
    shared=max(0,min(b,plan[number-2][1])-a) if number>1 else 0
    return {'batch_number':number,'total_batches':len(plan),
            'sampling_fps':sampling_fps,'current_images':b-a,
            'global_sample_range':[a+1,b],
            'overlap_with_previous':shared,
            'overlapping_image_range':[1,shared] if shared else None,
            'new_image_range':[shared+1,b-a] if b-a>shared else None,
            'overlap_timestamp_span_s':round(frames[a+shared-1]['timestamp_s']-frames[a]['timestamp_s'],6) if shared else None}

def key(o):
    return json.dumps({k:v for k,v in o.items() if k!='evidence_id'},sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))

def aggregate_contract(h,s):
    return evidence(h,s['segment_id'],s['start_s'],s['end_s'],observation_limit=MAX_OBSERVATIONS,note_limit=MAX_NOTES)

def perceive(s,model,directory,trace,*,size=16,overlap=4,carry=True):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=False)
    frames=s['frames']; hud=s['hud']; n=len(frames)
    require(len(hud)==n and all(f['frame_index']==r['frame_index'] and f['timestamp_s']==r['timestamp_s'] for f,r in zip(frames,hud)),'unaligned batch input')
    require(all(a['frame_index']<b['frame_index'] and a['timestamp_s']<b['timestamp_s'] for a,b in zip(frames,frames[1:])),'frames not strictly chronological')
    plan=list(windows(n,size,overlap)); ordinal={f['frame_index']:i for i,f in enumerate(frames,1)}
    manifest={'unique_frames':n,'total_image_inputs':sum(b-a for a,b in plan),'batch_size':size,'overlap':overlap,'sampling_fps':s.get('sampling_fps'),'carry_previous_visual':carry,'batches':[],'status':'running'}
    save(directory/'manifest.json',manifest)
    prior={}; all_visual=[]; aliases={}; seen={}; unknowns=[]; errors=[]; partial=False
    for number,(a,b) in enumerate(plan,1):
        folder=directory/f'batch_{number:04d}';folder.mkdir()
        batch={'segment_id':f'{s["segment_id"][:80]}_b{number:04d}','start_s':frames[a]['timestamp_s'],'end_s':frames[b-1]['timestamp_s'],'patch':s.get('patch','unknown'),'frames':frames[a:b],'hud':hud[a:b]}
        batch['batch_metadata']=window_metadata(plan,number,frames,s.get('sampling_fps'))
        # Previous normalized visual JSON only; current images and aligned HUD hints are unchanged.
        context=prior if carry else {}
        save(folder/'segment.json',batch);save(folder/'previous_visual.json',context)
        info={'batch':number,'first_sample':a+1,'last_sample':b,'images':b-a,'previous_visual_count':len(context.get('observations',[])),'status':'running','batch_metadata':batch['batch_metadata']}
        manifest['batches'].append(info);save(directory/'manifest.json',manifest)
        print(f'[batch] {number}/{len(plan)} samples {a+1}-{b} of {n}; previous visual observations={len(context.get('observations',[]))}',file=sys.stderr,flush=True)
        trace('batch_start',**info); started=time.monotonic(); agent=EvidenceAgent(model)
        try:
            h=agent.run(batch,previous_visual=context)
            save(folder/'evidence.json',h)
            require(h['status']!='failed',f'batch {number} evidence failed')
            current=[o for o in h['observations'] if o['source']=='video_frame']; prior={'status':h['status'],'observations':[],'unknowns':h['unknowns'],'errors':h['errors']}
            for o in current:
                k=key(o); old=o['evidence_id']
                if k not in seen:
                    new=f'vis_{ordinal[o["frame_index"]]}_{len(all_visual)+1}'
                    record={**o,'evidence_id':new};seen[k]=record;all_visual.append(record)
                record=seen[k];aliases[f'{number}:{old}']=record['evidence_id']
                prior['observations'].append(record)
            unknowns.extend(h['unknowns']); errors.extend(h['errors']);partial |= h['status']!='ok'
            info.update(status=h['status'],visual_count=len(current),elapsed_s=round(time.monotonic()-started,3));trace('batch_complete',**info)
        except BaseException as exc:
            info.update(status='failed',error=f'{type(exc).__name__}: {exc}',elapsed_s=round(time.monotonic()-started,3));manifest['status']='failed';trace('batch_failed',**info);raise
        finally:
            if agent.last_candidate is not None:save(folder/'raw_visual.json',agent.last_candidate)
            info['generation_attempts']=agent.last_attempts
            metrics=getattr(model,'last_metadata',None)
            if isinstance(metrics,dict):info['model_metrics']=metrics
            save(directory/'manifest.json',manifest);save(directory/'visual_id_map.json',aliases)
    # CV is created once, from each unique aligned sample, after visual merging. Existing invalid-bar rules unchanged.
    # Preserve distinct, contradictory, or different-confidence observations. Only exact duplicates collapse.
    cv=detector_observations(s,frames,all_visual)
    h=dict(schema_version='1.0',segment_id=s['segment_id'],status='partial' if partial else 'ok',observations=sorted(cv+all_visual,key=lambda o:o['timestamp_s']),unknowns=list(dict.fromkeys(unknowns+(['Enemy number labels are local to visual windows; matching or different labels across windows do not establish identity. Overlapping notifications may refer to one event.'] if len(plan)>1 else []))),errors=list(dict.fromkeys(errors)))
    aggregate_contract(h,s);save(directory/'aggregated_evidence.json',h)
    manifest.update(status='complete',visual_observations=len(all_visual),cv_observations=len(cv),exact_duplicates=sum(x['visual_count'] for x in manifest['batches'])-len(all_visual));save(directory/'manifest.json',manifest)
    return h
