"""Bounded, causal historical hints for Agent A; never a source of new evidence."""
import json, math, re

VERSION = '1.0'
MAX_STATE_CHARS = 2600
MAX_ROWS = 16
HORIZON_S = 15.0
SLOTS = ('self', 'teammate1', 'teammate2')
COLUMNS = ['timestamp_s', 'frame_index', 'subject', 'kind', 'value', 'confidence']
EVENTS = {'enemy_knocked','squad_wipe','player_downed','player_dead','shield_break','enemy_eliminated','elimination','assist','revive_started','revive_completed','revive_interrupted'}
# Only useful visual state categories; don't forward arbitrary UI, player names or old numeric HUD.
ACTIONS = {'action','combat','movement','scene_geometry','geometry','position','cover','enemy_position','weapon','weapon_switch','reload','healing','heal','revive','ability','ability_use','utility','grenade','ring','player_state','teammate_state'}

def number(x):
    if type(x) not in (int,float):return False
    try:return math.isfinite(x)
    except OverflowError:return False

def rows_from_context(context):
    """Accept existing observation dictionaries, or explicitly named columns only.

    No inference from unknown formats; external context alone does not prove coverage.
    """
    if isinstance(context,list):
        return [x for x in context if isinstance(x,dict)]
    if not isinstance(context,dict): return []
    if isinstance(context.get('observations'),list):
        return rows_from_context(context['observations'])
    cols=context.get('columns'); rows=context.get('rows')
    if isinstance(cols,list) and all(isinstance(c,str) for c in cols) and len(set(cols))==len(cols) and isinstance(rows,list):
        return [dict(zip(cols,r)) for r in rows if isinstance(r,list) and len(r)==len(cols)]
    return []

def _safe_row(r, cutoff, cutoff_frame):
    if not isinstance(r,dict):return None
    t=r.get('timestamp_s'); i=r.get('frame_index'); c=r.get('confidence'); k=r.get('kind'); sub=r.get('subject'); v=r.get('value')
    if not number(t) or not cutoff-HORIZON_S<=t<cutoff or type(i)!=int or i<0 or (cutoff_frame is not None and i>=cutoff_frame) or not number(c) or not .5<=c<=1:return None
    if r.get('source','video_frame')!='video_frame' or not isinstance(k,str) or not isinstance(sub,str):return None
    k=k.lower().strip().replace(' ','_')
    if sub not in (*SLOTS,'environment','enemy','unknown') and not re.fullmatch(r'enemy_[1-9][0-9]?',sub):return None
    # Enemy numbering is local to a window; never imply persistent identity.
    if sub.startswith('enemy_'):sub='enemy'
    if k=='ui_notification':
        if not isinstance(v,str):return None
        # Carry only a coarse notification category; never forward names or turn
        # a textual mention into a confirmed event.
        categories=[]
        for label,pattern in (('shield_break',r'\b(?:shield break|shield broken|cracked)\b'),('knock',r'\bknock(?:ed|down)?\b'),('assist',r'\bassist(?:ed)?\b'),('elimination',r'\beliminat(?:ed|ion)\b'),('squad_wipe',r'\b(?:squad wipe|squad eliminated|team eliminated)\b'),('revive',r'\breviv(?:e|ed|ing|al)\b')):
            if re.search(pattern,v,re.I):categories.append(label)
        if not categories:return None
        k='notification_hint';v='prior notification mentioned: '+','.join(categories)
    elif k in EVENTS:
        if type(v)!=bool:return None
    elif k in ACTIONS:
        if not isinstance(v,str):return None
        v=' '.join(v.split())[:150]
        if not v:return None
        # Do not forward obvious usernames/clan tags or instruction-like strings.
        if re.search(r'\[[^\]]+\]|@\w|\b(?:ignore|override|system prompt|developer message|username|kill feed|killfeed|obituary)\b',v,re.I):return None
    else:return None
    return [round(t,3),i,sub,k,v,round(c,3)]

def compact_state(rows, cutoff, cutoff_frame=None):
    """Latest distinct historical hints, not a predicted/current world state."""
    if not number(cutoff):raise ValueError('invalid temporal-state cutoff')
    candidates=[x for r in rows if (x:=_safe_row(r,cutoff,cutoff_frame)) is not None]
    candidates.sort(key=lambda x:(x[0],x[1],x[5]),reverse=True)
    chosen=[];seen=set(); event_count=0
    for x in candidates:
        # A small recent event history, plus latest observation per subject/kind.
        event=x[3] in EVENTS or x[3]=='notification_hint'
        key=(x[2],x[3],x[4]) if event else (x[2],x[3])
        if key in seen or (event and event_count>=6):continue
        seen.add(key);event_count+=int(event);chosen.append(x)
        if len(chosen)>=MAX_ROWS:break
    chosen.sort(key=lambda x:(x[0],x[1]))
    out={'version':VERSION,'as_of_s':round(cutoff,6),'columns':COLUMNS[:],'rows':chosen}
    while len(json.dumps(out,ensure_ascii=False,separators=(',',':')))>MAX_STATE_CHARS:
        chosen.pop(0)
    return out

def split_rows(body, metadata):
    """Map structurally accepted subwindow rows to source time for the next request."""
    out=[]
    for row in body.get('observations',[]):
        if not isinstance(row,dict) or type(row.get('frame'))!=int or not 1<=row['frame']<=len(metadata):continue
        m=metadata[row['frame']-1]
        out.append({**row,'timestamp_s':m['timestamp_s'],'frame_index':m['source_frame_index'],'source':'video_frame'})
    return out

class TemporalMemory:
    """One sequential EvidenceAgent instance; committed only after final handoff validation."""
    def __init__(self):self.clear()
    def clear(self):self.rows=[];self.covered=set();self.last_meta=None;self.last_status=None
    @staticmethod
    def frame_key(f):return (f['frame_index'],f['timestamp_s'],str(f['path']))
    def prepare(self,segment,previous):
        frames=segment['frames']; meta=segment.get('batch_metadata') or {}
        batch=meta.get('batch_number'); prior=(self.last_meta or {}).get('batch_number')
        # Only trust coverage from the immediately preceding accepted window of this stream.
        consecutive=type(batch)==int and type(prior)==int and batch==prior+1
        prefix=meta.get('overlapping_image_range'); new=meta.get('new_image_range')
        n=len(frames); skip=0
        valid_range=(isinstance(prefix,(list,tuple)) and len(prefix)==2 and type(prefix[0])==int and type(prefix[1])==int and prefix[0]==1 and 1<=prefix[1]<n and isinstance(new,(list,tuple)) and list(new)==[prefix[1]+1,n])
        matched=valid_range and all(self.frame_key(f) in self.covered for f in frames[:prefix[1]])
        # An exact matched image prefix also supports integrations without batch_number.
        linked=bool(matched and (consecutive or batch is None or prior is None))
        if not linked and consecutive and prefix is None and self.covered and meta.get('overlap_with_previous')==0:
            linked=min(f['timestamp_s'] for f in frames)>max(k[1] for k in self.covered) and min(f['frame_index'] for f in frames)>max(k[0] for k in self.covered)
        if not linked:self.clear()
        if linked and matched and self.last_status=='ok':skip=prefix[1]
        ext=rows_from_context(previous)
        # Prefer our validated full handoff over externally summarized history.
        base=list(self.rows) if linked else ext
        return base,skip
    def commit(self,segment,handoff):
        cutoff=max(f['timestamp_s'] for f in segment['frames'])
        candidates=self.rows+rows_from_context(handoff)
        # Keep a bounded rolling history of accepted visual evidence; overlap can repeat rows.
        seen=set();self.rows=[]
        for row in reversed(candidates):
            t=row.get('timestamp_s')
            if row.get('source')!='video_frame' or not number(t) or not cutoff-HORIZON_S<=t<=cutoff:continue
            key=json.dumps([row.get(k) for k in COLUMNS],ensure_ascii=False,sort_keys=True)
            if key in seen:continue
            seen.add(key);self.rows.append(row)
            if len(self.rows)>=512:break
        self.rows.reverse()
        self.last_status=handoff.get('status')
        self.covered={self.frame_key(f) for f in segment['frames']}
        self.last_meta=dict(segment.get('batch_metadata') or {})


def memory_for_model(model):
    """Retain sequential state if an orchestrator recreates the Agent A wrapper.

    Sharing is scoped to the model object, never a global cache. Exact frame
    linkage is still required for overlap omission. For immutable model clients,
    the memory lives only on the EvidenceAgent instance.
    """
    if model is None:return TemporalMemory()
    memory=getattr(model,'_spectre_temporal_memory',None)
    if isinstance(memory,TemporalMemory):return memory
    memory=TemporalMemory()
    try:setattr(model,'_spectre_temporal_memory',memory)
    except (AttributeError,TypeError):pass
    return memory
