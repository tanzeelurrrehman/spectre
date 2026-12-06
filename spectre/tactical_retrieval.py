"""Bounded full-encounter MCP query planner. Evidence is not reduced or mutated."""
import json, math, re

MAX_QUERY=480
MAX_KNOWLEDGE_CHARS=24000
TACTICS=['coaching_tactics']
RULES=['combat_rules','hud_rules','evidence_rules','hud','evidence','hud_semantics']
# Controlled vocabulary: raw model/overlay text never becomes tool instructions.
# Order matters only for tie-breaking within a time slice.
VOCAB={
 'knock':r'\bknock(?:ed|down|s)?\b|\bdowned\b', 'squad wipe':r'\bsquad[ _]wipe\b|\bsquad eliminated\b', 'elimination':r'\beliminat(?:ed|ion|ions|e)\b', 'shield break':r'\b(?:shield[ _]break|shield broken|crack(?:ed)?)\b', 'assist':r'\bassist(?:ed|s)?\b',
 'revive':r'\breviv(?:e|ing|ed|al)\b', 'heal':r'\bheal(?:ing|ed|s)?\b', 'syringe':r'\bsyringe\b', 'shield cell':r'\b(?:shield cell|cell)\b', 'shield battery':r'\b(?:shield battery|battery)\b', 'med kit':r'\bmed[ -]?kit\b', 'phoenix kit':r'\bphoenix(?: kit)?\b', 'shield swap':r'\b(?:armor|shield|core) swap\b', 'weapon readiness':r'\b(?:weapon draw|weapon readiness|unholster)\b',
 'hard cover':r'\b(?:cover|doorway|door|wall|corner|rock|head glitch)\b', 'open space':r'\b(?:open space|open ground|open grass|exposed|outdoors|outside)\b', 'enemy pressure':r'\b(?:fire|firing|shot|shooting|damage|pressure|engag(?:e|ing|ement))\b', 'peek angle':r'\b(?:peek|angle|line of sight|crossfire|trade)\b', 'high ground':r'\b(?:high ground|roof|height|elevation)\b', 'movement':r'\b(?:movement|moving|running|reposition(?:ing)?|slide|climb|jump)\b', 'retreat':r'\b(?:retreat|disengag(?:e|ing|ement)|escape|fallback|pursuit)\b', 'push':r'\bpush(?:ed|ing)?\b', 'zipline':r'\bzipline\b', 'holster':r'\bholster(?:ed|ing)?\b', 'slide jump':r'\bslide[ -]jump\b|\bdead slide\b', 'melee':r'\b(?:melee|punch|finisher)\b', 'reload':r'\breload(?:ed|ing)?\b', 'weapon switch':r'\b(?:weapon switch|switching weapon|swapped weapon)\b',
 'utility':r'\b(?:utility|ability|ultimate|tactical|deploy(?:ed|ment|ing)?)\b', 'Wattson Pylon':r'\bpylon\b', 'Wattson fences':r'\bfenc(?:e|es|ing)\b', 'Catalyst spikes':r'\b(?:spikes|piercing spikes)\b', 'Catalyst Dark Veil':r'\b(?:dark veil|veil)\b', 'Conduit jammers':r'\bjammer(?:s)?\b', 'grenade':r'\b(?:grenade|ordnance|thermite|arc star|frag)\b', 'knockdown shield':r'\bknockdown shield\b', 'ring':r'\b(?:ring|zone|circle|storm)\b', 'rotation':r'\brotat(?:e|ion|ing)\b', 'third party':r'\bthird[ -]part(?:y|ies)\b', 'endgame':r'\b(?:endgame|final squad|final three|squads remain)\b', 'inventory':r'\b(?:inventory|loot|deathbox|loadout|optic)\b', 'ammo':r'\b(?:ammo|ammunition|magazine|reserve)\b', 'weapon':r'\bweapon\b',
 'Flatline':r'\bflatline\b','Mastiff':r'\bmastiff\b','Hemlok':r'\bhemlok\b','shotgun':r'\bshotgun\b','SMG':r'\bsmg\b','CAR':r'\bcar smg\b','R-301':r'\br-301\b','R-99':r'\br-99\b','Peacekeeper':r'\bpeacekeeper\b','HAVOC':r'\bhavoc\b','Wingman':r'\bwingman\b','sentinel':r'\bsentinel\b','Volt':r'\bvolt\b','Nemesis':r'\bnemesis\b',
}
PATTERNS=[(k,re.compile(v,re.I)) for k,v in VOCAB.items()]
LEGENDS=set('Alter Ash Axle Ballistic Bangalore Bloodhound Catalyst Caustic Conduit Crypto Fuse Gibraltar Horizon Lifeline Loba Mirage Newcastle Octane Pathfinder Rampart Revenant Seer Sparrow Valkyrie Vantage Wattson Wraith'.split())|{'Mad Maggie'}

def finite(x):return type(x) in (int,float) and math.isfinite(x)
def tags(row):
    # A negative/unknown boolean is not a confirmed event, but a positive one supplies a retrieval cue.
    v=row.get('value')
    if v is None or v is False:return []
    raw=str(row.get('kind','')).replace('_',' ')+' '+(v[:600] if isinstance(v,str) else '')
    return [tag for tag,pat in PATTERNS if pat.search(raw)]

def plan_queries(h,patch):
    obs=h['observations']; visual=[o for o in obs if o.get('source')!='hud_extractor' and o.get('value') is not None]
    names=list(dict.fromkeys(o['value'] for o in obs if o.get('kind')=='legend' and isinstance(o.get('value'),str) and o['value'] in LEGENDS))
    # Actual timestamps, not observation count: three equal-duration slices.
    valid=[o for o in visual if finite(o.get('timestamp_s'))]; times=[o['timestamp_s'] for o in valid]; lo=min(times,default=0); hi=max(times,default=0)
    buckets=[{}, {}, {}]; global_tags={}
    for o in sorted(valid,key=lambda z:z['timestamp_s']):
        i=min(2,int(3*(o['timestamp_s']-lo)/(hi-lo))) if hi>lo else 0
        for t in tags(o):buckets[i][t]=None;global_tags[t]=None
    for o in visual:
        if not finite(o.get('timestamp_s')):
            for t in tags(o):global_tags[t]=None
    if any(o.get('kind')=='health' and finite(o.get('value')) and o['value']<50 for o in obs):global_tags['low health']=None
    if any(o.get('kind')=='shield' and finite(o.get('value')) and o['value']<25 for o in obs):global_tags['low shield']=None
    # Round robin phase coverage, without sending repeated measurements or raw player names.
    lists=[list(b) for b in buckets]; balanced=list(dict.fromkeys([t for i in range(max(map(len,lists),default=0)) for b in lists if i<len(b) for t in [b[i]]]+list(global_tags)))
    query=' '.join(names+balanced)[:MAX_QUERY] or 'gameplay unknown health null HUD'
    plan=[]
    def get(label,q,categories,k):plan.append((label,q[:MAX_QUERY],categories,k))
    def has(*keys):return any(k in global_tags for k in keys)
    # Critical queries get first-round priority in the unchanged knowledge budget.
    if has('knock','squad wipe','elimination','shield break','assist','revive'):
        get('combat_semantics','enemy knock squad wipe elimination revive', ['combat_rules'],1)
    if has('revive','knock'):
        get('revive_window','revive duration enemy firing angles team pressure calculated window even without hard cover',TACTICS,3)
        get('counterpressure','teammate down counter knock retreat supported 2v3 counterpressure',TACTICS,2)
    if has('heal','syringe','shield cell','shield battery','med kit','phoenix kit','revive','low health','low shield'):
        get('action_window','action window heal revive weapon readiness earliest punishment head glitch',TACTICS,3)
        get('healing_timing','healing duration shield cell syringe shield battery med kit phoenix kit',['mechanics_timing'],1)
    if has('utility','Wattson Pylon','Wattson fences','Catalyst spikes','Catalyst Dark Veil','Conduit jammers','grenade','knockdown shield','revive'):
        get('utility_capabilities','space control catalyst spikes jammers dark veil Wattson pylon cover concealment area denial',TACTICS,3)
    get('evidence_rules',query,RULES,3)
    for phase,b in zip(('early','middle','late'),buckets):
        if b:get('tactical_'+phase,' '.join(list(b)+names),TACTICS,3)
    get('tactical_doctrine',query,TACTICS,4)
    if has('ring','rotation','third party','endgame','squad wipe','shield swap','retreat'):
        get('macro_doctrine',' '.join(t for t in ('ring','rotation','third party','endgame','squad wipe','shield swap','retreat') if t in global_tags),['coaching_macro'],3)
    # All active legend identities remain in overview; bound per-legend fanout to squad size.
    if names:
        get('legend_context',' '.join(names)+' '+query[:180],['legends','legend_ability','coaching_legend','coaching_roles','upgrade_catalog'],4)
        for n in names[:3]:
            hint={'Wattson':'Pylon fences ordnance shield regeneration','Catalyst':'Dark Veil spikes vision obstruction','Conduit':'jammers shield regeneration'}.get(n,'abilities utility tactical ultimate')
            get('legend_ability_'+n.lower().replace(' ','_'),n+' '+hint,['legends','legend_ability'],2)
    if has('weapon','reload','ammo','grenade','inventory','weapon switch','holster','melee','Flatline','Mastiff','Hemlok','shotgun','SMG','CAR','R-301','R-99','Peacekeeper','HAVOC','Wingman','sentinel','Volt','Nemesis'):
        get('equipment',' '.join(t for t in global_tags if t in {'weapon','reload','ammo','grenade','inventory','weapon switch','holster','melee','Flatline','Mastiff','Hemlok','shotgun','SMG','CAR','R-301','R-99','Peacekeeper','HAVOC','Wingman','sentinel','Volt','Nemesis'}),['weapons','coaching_loadout','coaching_inventory'],3)
    if has('holster','slide jump','melee','reload','weapon switch'):
        get('movement_weapon',' '.join(t for t in ('holster','slide jump','melee','reload','weapon switch','weapon readiness') if t in global_tags),TACTICS,3)
    if names and patch=='cipher-2026-11':get('ability_timing',' '.join(names)+' ability recharge cooldown charges',['mechanics_timing'],3)
    return query,plan

def retrieve_for_model(knowledge,h,patch):
    query,plan=plan_queries(h,patch);groups=[]
    for label,q,categories,k in plan:
        result=knowledge.search(q,patch=patch,categories=categories,top_k=k);groups.append((label,q,result))
    chunks=[];seen=set();budget=MAX_KNOWLEDGE_CHARS
    for i in range(max((len(r['chunks']) for _,_,r in groups),default=0)):
        for _,_,r in groups:
            if i>=len(r['chunks']):continue
            c=r['chunks'][i];sz=len(json.dumps(c,ensure_ascii=False))
            if c['chunk_id'] in seen or sz>budget:continue
            chunks.append(c);seen.add(c['chunk_id']);budget-=sz
    unavailable=any(r['status'] in ('unavailable','invalid') for _,_,r in groups)
    hashes={r.get('corpus_hash') for _,_,r in groups if r.get('corpus_hash')}
    if len(hashes)>1:return dict(status='unavailable',chunks=[],query=query,error='corpus changed across searches',groups=[])
    return dict(status='partial' if chunks and unavailable else 'ok' if chunks else 'unavailable' if unavailable else 'not_found',chunks=chunks,query=query,error='one or more search groups unavailable' if unavailable else None,corpus_hash=next(iter(hashes),None),groups=[dict(group=l,status=r['status'],ids=[c['chunk_id'] for c in r['chunks']],query=q) for l,q,r in groups])
