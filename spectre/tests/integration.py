"""Synthetic CV/adapter checks. Does not measure Apex detector accuracy or use a VLM."""
import json, subprocess, sys, tempfile
from pathlib import Path
import cv2,numpy as np
from spectre.hud_input import prepare
from tools.migrate_hud import clean
ROOT=Path(__file__).resolve().parents[2]
def main():
    extractor=ROOT/'spectre'/'hud_extract.py'
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);rng=np.random.default_rng(42); frame=np.zeros((240,320,3),np.uint8); cfg={'resolution':[320,240],'screens':{'gameplay':{}}}
        for i,slot in enumerate(('self','tm1','tm2')):
            y=30+i*60; roi=[10,y,20,20]; template=rng.integers(0,256,(20,20),dtype=np.uint8); frame[y:y+20,10:30]=cv2.cvtColor(template,cv2.COLOR_GRAY2BGR); name=slot+'.png';cv2.imwrite(str(root/name),template)
            frame[y:y+8,40:90]=[255,255,255];frame[y+12:y+20,40:80]=[255,255,255]
            cfg['screens']['gameplay'][slot]={'legend':{'roi':roi,'templates':{'wattson':name}},'health':{'roi':[40,y,100,8]},'shield':{'roi':[40,y+12,100,8],'max_width':100,'max_shield_value':125,'colors_hsv':{'white':[0,0,255]}}}
        config=root/'hud.json';config.write_text(json.dumps(cfg)); video=root/'video.avi'; w=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(320,240));assert w.isOpened()
        for _ in range(40):w.write(frame)
        w.release();hud=root/'match.json'; args=[sys.executable,str(extractor),'--video',str(video),'--config',str(config),'--output',str(hud),'--start','0','--end','4']
        proc=subprocess.run(args,capture_output=True,text=True);assert proc.returncode==0,proc.stderr; data=json.loads(hud.read_text()); assert len(data['timeline'])==20; assert data['timeline'][0]['screen']=='gameplay'; assert data['timeline'][0]['self']['legend']=='wattson'; assert data['timeline'][0]['self']['health'] is not None; assert data['timeline'][0]['self']['shield']['current'] is not None; assert 'weapons' not in data['timeline'][0]['self']; assert 'self.legend' in data['timeline'][0]['field_confidence']
        print('PASS synthetic extractor CLI and nine HUD extractors')
        s=prepare(video,hud,0,4,6,root/'seg');assert len(s['frames'])==6;assert all(f['frame_index']==h['frame_index'] for f,h in zip(s['frames'],s['hud']));assert s['frames'][-1]['frame_index']==38;assert s['hud'][0]['self']['shield']['max_if_variant_confirmed'] is None
        print('PASS adapter frame alignment, bounded sampling, ambiguous shield maximum')
        data['timeline'][0]['self'].update(weapons=None,inventory=[]);assert clean(data)==2 and 'weapons' not in data['timeline'][0]['self'];print('PASS legacy field cleanup')
        cfg['resolution']=[640,480];config.write_text(json.dumps(cfg));p=subprocess.run(args,capture_output=True,text=True);assert p.returncode!=0 and 'does not match HUD calibration' in p.stderr;print('PASS incompatible resolution rejected')
        try:prepare(video,hud,0,5,6,root/'bad')
        except ValueError:print('PASS out-of-range segment rejected')
        else:raise AssertionError('invalid range accepted')
if __name__=='__main__':main()
