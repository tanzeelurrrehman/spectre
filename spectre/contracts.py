"""Strict boundary checks; semantic gates are deliberately narrow, not a general truth judge."""
import math,re
class ContractError(ValueError): pass
def require(ok,msg):
    if not ok: raise ContractError(msg)
def finite(x): return type(x) in (float,int) and math.isfinite(x)
def conf(x): return finite(x) and 0<=x<=1
def strings(x,n=64): return isinstance(x,list) and len(x)<=n and all(isinstance(v,str) and len(v)<=1000 for v in x)
def text(x,n=500): return isinstance(x,str) and 0<len(x)<=n
def evidence(h,seg,start,end,*,observation_limit=1280,note_limit=64):
    require(isinstance(h,dict) and h.get('schema_version')=='1.0' and h.get('segment_id')==seg,'evidence envelope')
    require(h.get('status') in ('ok','partial','failed') and strings(h.get('unknowns'),note_limit) and strings(h.get('errors'),note_limit),'evidence status')
    obs=h.get('observations'); require(isinstance(obs,list) and len(obs)<=observation_limit,'observations cap'); ids=set()
    for o in obs:
        require(isinstance(o,dict) and text(o.get('evidence_id'),80) and o['evidence_id'] not in ids,'evidence ID'); ids.add(o['evidence_id'])
        require(finite(o.get('timestamp_s')) and start<=o['timestamp_s']<=end and conf(o.get('confidence')),'evidence time/confidence')
        require(text(o.get('kind'),80) and text(o.get('subject'),80) and 'value' in o and (o['value'] is None or isinstance(o['value'],(str,bool,int,float))) and (not isinstance(o['value'],str) or len(o['value'])<=600) and (type(o['value']) not in (int,float) or finite(o['value'])),'observation fields')
        require(o.get('source') in ('video_frame','hud_extractor','operator_label','derived'),'source')
        require(o.get('frame_index') is None or (type(o['frame_index'])==int and o['frame_index']>=0),'frame index')
        if o['kind'] in ('enemy_knocked','squad_wipe','player_downed','player_dead'): require(o['value'] is None or type(o['value'])==bool,'event value')
    return h
WIPE=re.compile(r'\b(?:squad wipe|squad wiped|team wiped|squad eliminated|team eliminated|all enemies (?:dead|eliminated))\b',re.I)
NEG=re.compile(r'\b(?:not|no|cannot|unconfirmed|unknown|uncertain|unestablished|undetermined|unverified|unclear|unresolved|unproven)\b|\b(?:confirm|verify|establish|assess)\b[^.!?;]{0,80}\b(?:before|whether|if)\b|\b(?:before|without) (?:assuming|confirming|establishing)\b',re.I)
def asserts_wipe(text):
    # Narrow heuristic, clause-local to avoid an unrelated negation masking an assertion.
    return any(WIPE.search(clause) and not NEG.search(clause) for clause in re.split(r'[.!?;]|\bbut\b', text, flags=re.I))
def report(r,h,chunks,start,end,semantic=True):
    require(isinstance(r,dict) and r.get('schema_version')=='1.0' and r.get('segment_id')==h['segment_id'],'report envelope')
    require(r.get('status') in ('ok','partial','failed') and text(r.get('summary'),1000) and strings(r.get('uncertainties')) and strings(r.get('errors')),'report status')
    obs={o['evidence_id']:o for o in h['observations']}; kids={c['chunk_id'] for c in chunks}
    for key in ('events','recommendations'):
        require(isinstance(r.get(key),list) and len(r[key])<=48,'report list cap')
        for x in r[key]:
            require(isinstance(x,dict) and conf(x.get('confidence')) and strings(x.get('evidence_ids')) and bool(x['evidence_ids']) and set(x['evidence_ids'])<=obs.keys(),'unavailable evidence reference')
            if key=='events':
                require(text(x.get('claim'),1000) and finite(x.get('timestamp_s')) and start<=x['timestamp_s']<=end,'event fields')
                require(any(abs(obs[i]['timestamp_s']-x['timestamp_s'])<=.01 for i in x['evidence_ids']),'event timestamp unsupported')
            else: require(text(x.get('text'),1600) and strings(x.get('knowledge_chunk_ids')) and set(x['knowledge_chunk_ids'])<=kids,'unavailable knowledge reference')
    if semantic:
        texts=[r['summary']]+[e['claim'] for e in r['events']]+[e['text'] for e in r['recommendations']]
        for s in texts:
            if asserts_wipe(s): require(any(o['kind']=='squad_wipe' and o['value'] is True and o['confidence']>=.7 for o in obs.values()),'semantic: wipe not established')
        for e in r['events']:
            if asserts_wipe(e['claim']): require(any(obs[i]['kind']=='squad_wipe' and obs[i]['value'] is True and obs[i]['confidence']>=.7 for i in e['evidence_ids']),'semantic: wipe citation not established')
    return r


def finalize_report(candidate,h,chunks,start,end,semantic=True):
    """Recover narrow wipe-citation failures without weakening structural checks.

    The strict report() API remains available for direct contract checks. This
    recovery policy never edits the candidate, evidence, or retrieved knowledge.
    A system-added citation establishes only that a wipe was observed, not that
    a cited action caused it. Other tactical claims are not truth-verified here.
    """
    import copy
    r=copy.deepcopy(candidate)
    report(r,h,chunks,start,end,semantic=False)
    if semantic and r['status']!='failed':
        obs={o['evidence_id']:o for o in h['observations']}
        wipes=[o for o in obs.values() if o['kind']=='squad_wipe' and o['value'] is True and o['confidence']>=.7]
        wipe_ids={o['evidence_id'] for o in wipes}
        warnings=[]; removed=False
        for key,label in (('events','claim'),('recommendations','text')):
            kept=[]
            for n,item in enumerate(r[key],1):
                if not asserts_wipe(item[label]) or wipe_ids.intersection(item['evidence_ids']):
                    kept.append(item);continue
                # A single observed wipe can ground the outcome of an earlier
                # event. Never guess among multiple candidate outcomes or attach
                # an earlier wipe to a later event. Recommendations are not
                # automatically repaired because their temporal scope is unclear.
                if (key=='events' and len(wipes)==1 and len(item['evidence_ids'])<64
                        and wipes[0]['timestamp_s']>=item['timestamp_s']
                        and not any(o['kind']=='squad_wipe' and o['value'] is False and o['confidence']>=.7 for o in obs.values())):
                    wid=wipes[0]['evidence_id'];item['evidence_ids'].append(wid)
                    warnings.append(f'Semantic citation repair: {key}[{n}] originally omitted wipe evidence; system added {wid}. Outcome observed; causal attribution not independently validated.')
                    kept.append(item)
                else:
                    removed=True
                    reason='no positive wipe evidence' if not wipes else 'missing direct wipe citation; association not unambiguous'
                    warnings.append(f'Semantic item omitted: {key}[{n}]: {reason}. Original retained in candidate_report.json.')
            r[key]=kept
        if asserts_wipe(r['summary']) and not wipes:
            removed=True;warnings.append('Semantic summary omitted: wipe not established.')
        if removed:
            # Never carry over a summary that may repeat removed claims.
            r['summary']=' '.join(e['claim'] for e in r['events'])[:1000] or 'No validated event summary; see remaining recommendations and uncertainties.'
        if warnings:
            r['errors']=list(dict.fromkeys(warnings+r['errors']))[:64]
            r['status']='partial' if r['events'] or r['recommendations'] else 'failed'
            if r['status']=='failed':
                r['summary']='Coaching withheld: no supported coaching items remained after semantic validation.'
    # Even recovered reports must satisfy the original strict contract.
    report(r,h,chunks,start,end,semantic=semantic)
    if h['status']!='ok' or any(o['confidence']<.7 and o['value'] is not None for o in h['observations']) or not h['observations']:
        if r['status']=='ok':r['status']='partial'
        r['uncertainties']=list(dict.fromkeys(['Evidence incomplete/low confidence']+r['uncertainties']))[:64]
    return r
