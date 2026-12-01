"""Remove only retired CV placeholders; preserve original files in a backup directory."""
import argparse, datetime, json, shutil, os
from pathlib import Path

def clean(data):
    if not isinstance(data,dict) or not isinstance(data.get('timeline'),list):
        raise ValueError('not a legacy HUD timeline')
    count=0
    for row in data['timeline']:
        if not isinstance(row,dict): raise ValueError('invalid timeline row')
        for key in ('self','teammate1','teammate2'):
            player=row.get(key)
            if not isinstance(player,dict): continue
            for field in ('weapons','weapon','ammo','ammunition','inventory'):
                if field in player:
                    del player[field]; count+=1
    return count

def main():
    p=argparse.ArgumentParser();p.add_argument('files',nargs='+',type=Path);p.add_argument('--apply',action='store_true'); a=p.parse_args()
    planned=[]
    for path in a.files:
        if not path.is_file(): raise SystemExit(f'missing: {path}')
        data=json.loads(path.read_text()); n=clean(data); planned.append((path,data,n)); print(f'{path}: {n} retired fields')
    if not a.apply: print('Dry run only; add --apply to write.');return
    backup=Path('.spectre-backups')/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f');backup.mkdir(parents=True)
    for i,(path,data,n) in enumerate(planned):
        if not n: continue
        dest=backup/f'{i}_{path.name}'; shutil.copy2(path,dest)
        tmp=path.with_name(path.name+'.migration-tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n'); os.replace(tmp,path)
        print(f'Updated {path}; backup {dest}')
if __name__=='__main__':main()
