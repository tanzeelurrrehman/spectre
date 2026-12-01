"""Optional local video sampler; does not modify the original extractor."""
import argparse,json,math
from pathlib import Path
import cv2
p=argparse.ArgumentParser(); p.add_argument('video',type=Path); p.add_argument('--start',type=float,default=0); p.add_argument('--duration',type=float,default=10); p.add_argument('--frames',type=int,default=6); p.add_argument('--patch',default='unknown'); p.add_argument('--out',type=Path,required=True); p.add_argument('--hud',type=Path); a=p.parse_args()
if not 0<a.duration<=120 or not 1<=a.frames<=64 or a.start<0:p.error('invalid sampling bounds')
if a.hud:
    from spectre.hud_input import prepare
    prepare(a.video,a.hud,a.start,a.duration,a.frames,a.out,a.patch,width=1280)
    print(a.out/'segment.json');raise SystemExit(0)
a.out.mkdir(parents=True,exist_ok=False); cap=cv2.VideoCapture(str(a.video)); fps=cap.get(cv2.CAP_PROP_FPS)
if not cap.isOpened() or not math.isfinite(fps) or fps<=0: raise SystemExit('cannot open video')
rows=[]
for i in range(a.frames):
    pos=round((a.start+i*a.duration/a.frames)*fps); cap.set(cv2.CAP_PROP_POS_FRAMES,pos); ok,frame=cap.read()
    if not ok:continue
    h,w=frame.shape[:2]; scale=min(1,1280/w); frame=cv2.resize(frame,(round(w*scale),round(h*scale))) if scale<1 else frame
    f=a.out/f'frame_{pos}.jpg'; cv2.imwrite(str(f),frame,[cv2.IMWRITE_JPEG_QUALITY,85]); rows.append({'path':str(f.resolve()),'timestamp_s':pos/fps,'frame_index':pos})
cap.release()
if not rows:raise SystemExit('no frames sampled')
s={'segment_id':a.out.name,'start_s':min(a.start,rows[0]['timestamp_s']),'end_s':a.start+a.duration,'patch':a.patch,'frames':rows}
(a.out/'segment.json').write_text(json.dumps(s,indent=2)+'\n'); print(a.out/'segment.json')
