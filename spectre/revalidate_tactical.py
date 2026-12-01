"""Revalidate a saved tactical candidate, without inference or network requests."""
import argparse,json
from pathlib import Path
from .contracts import evidence,finalize_report,require


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True,help='Normalized candidate_report.json from this same run or its tactical replay')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    def load(path):return json.loads(path.read_text())
    s=load(a.run/'input/segment.json');h=load(a.run/'result/evidence.json');k=load(a.run/'result/retrieval.json');c=load(a.candidate)
    if 'sampling_fps' in s:
        from .batched import aggregate_contract
        aggregate_contract(h,s)
    else:evidence(h,s['segment_id'],s['start_s'],s['end_s'])
    require(h['status']!='failed' and isinstance(k.get('chunks'),list) and k.get('status')!='not_attempted','completed evidence and retrieval required')
    r=finalize_report(c,h,k['chunks'],s['start_s'],s['end_s'])
    if k['status']!='ok':
        if r['status']=='ok':r['status']='partial'
        r['uncertainties']=list(dict.fromkeys(['Knowledge retrieval incomplete']+r['uncertainties']))[:64]
    a.out.mkdir(parents=True,exist_ok=False)
    for name,obj in [('candidate_report',c),('report',r),('source',{'run':str(a.run.resolve()),'candidate':str(a.candidate.resolve()),'mode':'offline_revalidation','note':'Operator must ensure candidate and run belong together; segment_id alone is not globally unique.'})]:
        (a.out/(name+'.json')).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'status':r['status'],'report':str(a.out/'report.json')},indent=2))
    return int(r['status']=='failed')

if __name__=='__main__':raise SystemExit(main())
