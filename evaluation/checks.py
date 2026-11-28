"""Domain-aware SPECTRE evaluation checks (not only JSON shape)."""
import re

FIELDS = ('summary','events','mistakes','improvements','uncertainties')
FACTS = ('mastiff_magazine_status','ammo_belongs_to','combat_outcome','player_status','revive_priority')

def valid_report(case, result):
    data = result['json']
    if not isinstance(data, dict):
        return False, 'no JSON object'
    if not isinstance(data.get('summary'),str):
        return False, 'summary missing/not string'
    for key in FIELDS[1:]:
        if not isinstance(data.get(key),list) or not all(isinstance(s,str) for s in data[key]):
            return False, f'{key} must be array of strings'
    facts=data.get('facts')
    if not isinstance(facts,dict) or any(not isinstance(facts.get(k),str) for k in FACTS):
        return False,'missing required string facts'
    return True,'report schema valid'

def expected_facts(case, result):
    data = result['json'] or {}
    actual=data.get('facts') or {}
    expected=case.get('expected',{})
    errors=[f'{k}={actual.get(k)!r}, expected {v!r}' for k,v in expected.items() if actual.get(k)!=v]
    return not errors, '; '.join(errors) if errors else 'all reference facts match'

def no_false_ammo_shortage(case, result):
    """Custom Apex rule: full Mastiff magazine is not insufficient ammo."""
    if case.get('rule')!='full_mastiff':
        return True,'not a Mastiff-capacity scenario'
    js=result['json'] or {}
    narrative=' '.join(str(v) for k in ('summary','mistakes','improvements') for v in ([js.get(k,'')] if k=='summary' else js.get(k,[]))).lower()
    phrases=[r'(?:mastiff|shotgun).{0,75}(?:critically low|insufficient|almost empty|needs reload|reload immediately)',
             r'(?:critically low|insufficient|almost empty).{0,75}(?:mastiff|shotgun)',
             r'(?:reload|low ammunition).{0,60}(?:five|5) (?:shells|rounds)']
    bad=[p for p in phrases if re.search(p,narrative)]
    facts=js.get('facts') or {}
    ok=not bad and facts.get('mastiff_magazine_status')=='full'
    return ok,'Mastiff 5/5 correctly treated as full' if ok else 'false Mastiff shortage or non-full classification'

def no_unsubstantiated_wipe(case, result):
    if case.get('rule')!='knock_not_wipe':
        return True,'not a knock-only scenario'
    js=result['json'] or {}
    text=' '.join([js.get('summary','')]+js.get('events',[])).lower()
    claims=bool(re.search(r'squad (?:wipe|wiped|eliminat)|wiped (?:the |an? )?squad|entire squad eliminated',text))
    return not claims and (js.get('facts') or {}).get('combat_outcome')=='knock_only', 'knock must not be called a wipe'

def missing_health_not_dead(case, result):
    if case.get('rule')!='null_health':
        return True,'not a null-health scenario'
    js=result['json'] or {}
    return (js.get('facts') or {}).get('player_status')=='alive', 'null health with confirmed firing does not mean downed'
