"""Validate HUD calibration and referenced assets; never alter user data."""
import argparse,json
from pathlib import Path
import cv2

def check(config,config_only=False):
    d=json.loads(config.read_text()); errors=[]; warnings=[]; count=0
    resolution=d.get('resolution');
    if not (isinstance(resolution,list) and len(resolution)==2 and all(type(x)==int and x>0 for x in resolution)):
        return 0,['invalid resolution'],warnings,resolution
    W,H=resolution;screens=d.get('screens',{}); gameplay=screens.get('gameplay',{}); roster=None
    def roi_ok(r,label):
        if not (isinstance(r,list) and len(r)==4 and all(type(v)==int for v in r)):
            errors.append(f'{label}: invalid ROI');return False
        x,y,w,h=r
        if x<0 or y<0 or w<=0 or h<=0 or x+w>W or y+h>H:
            errors.append(f'{label}: ROI outside calibrated resolution');return False
        return True
    for slot in ('self','tm1','tm2'):
        v=gameplay.get(slot,{})
        for k in ('legend','shield','health'):
            roi_ok(v.get(k,{}).get('roi'),f'{slot}/{k}')
        templates=v.get('legend',{}).get('templates',{}); keys=set(templates)
        if len(keys)!=28:errors.append(f'{slot}: expected 28 legend templates, got {len(keys)}')
        if roster is not None and roster!=keys:errors.append(f'{slot}: legend set differs')
        roster=keys
        for name,rel in templates.items():
            count+=1;p=config.parent/rel
            if not config_only and (not p.is_file() or cv2.imread(str(p),cv2.IMREAD_GRAYSCALE) is None):errors.append(str(p))
        s=v.get('shield',{});r=s.get('roi',[])
        if len(r)==4 and not (type(s.get('max_width'))==int and 0<s['max_width']<=r[2]):errors.append(f'{slot}: invalid shield width')
        if not (type(s.get('max_shield_value'))==int and s['max_shield_value']>0):errors.append(f'{slot}: invalid shield max value')
        hsv=s.get('colors_hsv',{})
        for color in ('white','blue','purple'):
            a=hsv.get(color)
            if not (isinstance(a,list) and len(a)==3 and all(type(x)==int and 0<=x<=lim for x,lim in zip(a,(179,255,255)))):errors.append(f'{slot}: invalid {color} HSV')
    for name,c in screens.items():
        i=c.get('screen_identifier')
        if not i:continue
        count+=1; valid=roi_ok(i.get('roi'),name);p=config.parent/i['template'];p=p if p.is_file() else config.parent.parent/i['template']
        if not config_only:
            im=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE) if p.is_file() else None
            if not valid or im is None or im.shape!=(i['roi'][3],i['roi'][2]):errors.append(f'{name}: {p} missing or wrong size')
    warnings.append('Normal health/shield bars cannot independently establish downed/dead state. VLM checks visible state cues.')
    warnings.append('Only the declared resolution is calibrated; lobby has no dedicated template in the uploaded profile.')
    return count,errors,warnings,resolution

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'hud/hud_regions.json');p.add_argument('--config-only',action='store_true');a=p.parse_args()
    count,errors,warnings,res=check(a.config,a.config_only)
    print(f'Checked {count} template references ({"configuration only" if a.config_only else "assets included"}), {len(errors)} errors; resolution={res}')
    for x in errors:print('ERROR:',x)
    for x in warnings:print('NOTE:',x)
    return int(bool(errors))
if __name__=='__main__':raise SystemExit(main())
