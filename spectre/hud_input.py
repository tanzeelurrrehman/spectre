"""Convert an existing HUD timeline to a bounded segment with aligned original frames."""
import argparse,json,math
from pathlib import Path
import cv2

SQUAD=('self','teammate1','teammate2')

def prepare(video,hud,start,duration,frames,out,patch='unknown',width=1920,*,sampling_fps=None):
    video,hud,out=map(Path,(video,hud,out))
    if not (math.isfinite(start) and math.isfinite(duration) and 0<=start and 0<duration<=(3600 if sampling_fps is not None else 120) and 320<=width<=3840):raise ValueError('invalid segment bounds')
    if sampling_fps is None and not 1<=frames<=64:raise ValueError('invalid single-pass frame count')
    if sampling_fps is not None and not (math.isfinite(sampling_fps) and 0<sampling_fps<=10 and math.ceil(duration*sampling_fps)<=7200):raise ValueError('invalid sampling rate or >7200 samples')
    data=json.loads(hud.read_text()); meta=data.get('metadata',{}); timeline=data['timeline']; end=start+duration
    cap=cv2.VideoCapture(str(video))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not math.isfinite(fps) or fps<=0 or n<=0:raise ValueError('cannot open video')
        if end>n/fps+1e-6:raise ValueError('segment outside video')
        if meta.get('video_name') and meta['video_name']!=video.name:raise ValueError('HUD video name mismatch')
        if meta.get('video_fps') is not None and abs(meta['video_fps']-fps)>.01:raise ValueError('HUD video FPS mismatch')
        if meta.get('resolution') and meta['resolution']!=[int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]:raise ValueError('HUD video resolution mismatch')
        rows=[]
        for row in timeline:
            idx=row['frame_index']; ts=row['timestamp']
            if type(idx)!=int or idx<0 or idx>=n or type(ts) not in (int,float) or not math.isfinite(ts):raise ValueError('invalid timeline row')
            if abs(ts-idx/fps)>max(.002,.51/fps):raise ValueError('HUD timestamp/frame mismatch; check original video')
            if sampling_fps is not None or start<=idx/fps<end:rows.append(row)
        rows.sort(key=lambda x:x['frame_index'])
        if not rows:raise ValueError('no HUD observations in requested range')
        if len({r['frame_index'] for r in rows})!=len(rows):raise ValueError('duplicate frame indices')
        if min(r['frame_index']/fps for r in rows)-start>1 or end-max(r['frame_index']/fps for r in rows)>1:raise ValueError('HUD timeline does not cover requested interval; re-extract')
        # Uniform temporal sampling including endpoints; no unvalidated event-selection claim.
        if sampling_fps is None:
            m=min(frames,len(rows)); chosen=[rows[round(i*(len(rows)-1)/(m-1))] for i in range(m)] if m>1 else [rows[0]]
        else:
            if sampling_fps>fps:raise ValueError('sampling rate exceeds source FPS')
            # The extractor uses round(target * source FPS), not nearest 5-FPS HUD row.
            expected=[round((start+i/sampling_fps)*fps) for i in range(math.ceil(duration*sampling_fps))]
            if len(set(expected))!=len(expected) or any(not 0<=i<n or not start-.51/fps<=i/fps<end+.51/fps for i in expected):
                raise ValueError('sampling grid outside video/interval; choose valid start/end')
            by_index={r['frame_index']:r for r in rows}
            missing=[i for i in expected if i not in by_index]
            if missing:raise ValueError(f'HUD missing {len(missing)} exact sampled frames; use --extract at requested FPS')
            chosen=[by_index[i] for i in expected]
        out.mkdir(parents=True,exist_ok=False); images=[]; observations=[]
        for row in chosen:
            idx=row['frame_index']; ts=idx/fps
            if not cap.set(cv2.CAP_PROP_POS_FRAMES,idx):raise ValueError(f'cannot seek frame {idx}')
            ok,frame=cap.read()
            if not ok:raise ValueError(f'cannot read frame {idx}')
            h,w=frame.shape[:2]; scale=min(1,width/w)
            if scale<1:frame=cv2.resize(frame,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
            path=out/f'frame_{idx}.jpg'
            if not cv2.imwrite(str(path),frame,[cv2.IMWRITE_JPEG_QUALITY,85]):raise ValueError('image write failed')
            images.append({'path':str(path.resolve()),'timestamp_s':ts,'frame_index':idx})
            clean={'timestamp_s':ts,'frame_index':idx,'screen':row.get('screen','unknown'),'screen_confidence':row.get('screen_confidence'),'field_confidence':row.get('field_confidence',{})}
            for player in SQUAD:
                p=row.get(player,{}) if clean['screen']=='gameplay' else {}
                shield=p.get('shield')
                # Do not expose unconfirmed maximum as a fact. Keep raw data in the original timeline.
                if isinstance(shield,dict):
                    shield={'current':shield.get('current'),'color_hint':str(shield.get('type') or '').replace('Amped','') or None,'max_if_variant_confirmed':shield.get('max') if shield.get('variant_confirmed') is True else None}
                clean[player]={'legend':p.get('legend'),'health':p.get('health'),'shield':shield}
            observations.append(clean)
        s={'segment_id':out.name[:100],'start_s':start,'end_s':end,'patch':patch,'frames':images,'hud':observations}
        if sampling_fps is not None:
            s.update(sampling_fps=sampling_fps,requested_interval_s=[start,end],start_s=min(start,images[0]['timestamp_s']),end_s=max(end,images[-1]['timestamp_s']))
        elif len(json.dumps(s,allow_nan=False))>128000:raise ValueError('segment input budget exceeded')
        (out/'segment.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n');return s
    finally:cap.release()

def main():
    p=argparse.ArgumentParser();p.add_argument('--video',required=True,type=Path);p.add_argument('--hud',required=True,type=Path);p.add_argument('--start',required=True,type=float);p.add_argument('--duration',default=10,type=float);p.add_argument('--frames',default=6,type=int);p.add_argument('--width',default=1920,type=int);p.add_argument('--patch',default='unknown');p.add_argument('--out',required=True,type=Path);a=p.parse_args();prepare(a.video,a.hud,a.start,a.duration,a.frames,a.out,a.patch,a.width);print(a.out/'segment.json')
if __name__=='__main__':main()
