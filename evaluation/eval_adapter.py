#!/usr/bin/env python3
"""Evaluation adapter for SPECTRE's local llama.cpp-backed tactical reasoning.

This harness deliberately isolates the reasoning stage with controlled HUD/event
observations. It does not claim to measure the image-to-HUD CV subsystem.
"""
import base64
import json
import os
import pathlib
import re
import sys
import urllib.error
import urllib.request

URL = os.environ.get('SPECTRE_VLM_URL', 'http://127.0.0.1:8080/v1/chat/completions')

PROMPT = """You are SPECTRE, an Apex Legends tactical reasoning system.

TASK
Analyze the supplied timestamped gameplay observations and produce
an accurate, evidence-grounded tactical assessment.

The observations are the only available evidence.
Do not invent events, player states, weapon information, or combat outcomes.

REASONING RULES
1. Reason from observed facts, not assumptions.
2. Distinguish confirmed events from possible interpretations.
3. If information is missing, return "unknown" for the affected fact.
4. Do not repeatedly reconsider a conclusion once the evidence is sufficient.
5. Prioritize tactical correctness over speculative recommendations.
6. Do not confuse absence of evidence with evidence of absence.
7. Finish your reasoning and provide the required JSON response.

APEX LEGENDS DOMAIN RULES

WEAPONS AND AMMUNITION
- A five-shell Mastiff magazine is full in these evaluation scenarios.
- Magazine ammunition and reserve ammunition are different.
- The visible ammunition HUD belongs only to the active weapon.
- Never assign active-weapon ammunition to the inactive weapon.
- Flatline uses heavy ammunition.
- Mastiff uses shotgun ammunition.
- A full magazine is not evidence of an ammunition shortage.
- If weapon identity or ammunition ownership is unknown, report unknown.

PLAYER STATUS
- A null or missing health value means health was not observed.
- Missing health does not establish that a player is dead or downed.
- A downed player must not be described as fully healthy.
- Only classify player status when supported by observations.
- Otherwise, report unknown.

COMBAT OUTCOMES
- Knocking an enemy is not equivalent to eliminating an entire squad.
- Report "knock_only" when a knock is confirmed but no squad wipe is confirmed.
- Report "squad_wipe" only when explicitly supported by the observations.
- Report "no_combat" when the observations establish that no combat occurred.
- If the screen or combat outcome is unobservable, report "unknown".
- Never fabricate enemies, kills, eliminations, or damage.

REVIVE DECISIONS
- A downed teammate does not automatically require an immediate revive.
- If an enemy is actively firing on the player and the revive position
  is exposed, immediate revival is unsafe.
- In that situation, revive_priority must be "not_now".
- Prioritize surviving the engagement and establishing safety before revival.
- If the situation is insufficiently observed, use "unknown".
- Do not recommend abandoning a confirmed safe revive without evidence.

SCREEN CLASSIFICATION
- An unknown screen provides no reliable gameplay-state information.
- Do not interpret an unknown screen as confirmed combat.
- Do not fabricate weapon, health, player-status, or combat observations.
- Mark unavailable information as unknown.

OUTPUT REQUIREMENTS

Return exactly one valid JSON object.

The object must contain these fields:

{
  "summary": "Brief evidence-based description",
  "events": [],
  "mistakes": [],
  "improvements": [],
  "uncertainties": [],
  "facts": {
    "mastiff_magazine_status": "unknown",
    "ammo_belongs_to": "unknown",
    "combat_outcome": "unknown",
    "player_status": "unknown",
    "revive_priority": "unknown"
  }
}

FIELD RULES
- summary must be a string.
- events must be an array of strings.
- mistakes must be an array of strings.
- improvements must be an array of strings.
- uncertainties must be an array of strings.

The facts object must contain exactly five string fields.

Allowed values:

mastiff_magazine_status:
  "full", "not_full", "unknown"

ammo_belongs_to:
  "weapon1", "weapon2", "unknown"

combat_outcome:
  "squad_wipe", "knock_only", "no_combat", "unknown"

player_status:
  "alive", "downed", "unknown"

revive_priority:
  "now", "not_now", "unknown"

Do not invent facts to fill the schema.
Use "unknown" whenever evidence does not establish an answer.

The narrative must be consistent with the facts object.

Return JSON only, without Markdown formatting or additional commentary.
"""

def main():
    if len(sys.argv) != 2:
        raise SystemExit('usage: python eval_adapter.py case.json')
    inp = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))
    if not isinstance(inp, dict) or not isinstance(inp.get('observations'), list) or not inp['observations']:
        raise ValueError('input must have a nonempty observations array')
    content = [{'type':'text', 'text':PROMPT+'\nCASE OBSERVATIONS:\n'+json.dumps(inp['observations'],ensure_ascii=False)}]
    # Optional: attach actual screenshot evidence for more representative testing.
    for image_path in inp.get('image_paths', []):
        path=pathlib.Path(image_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        mime='image/png' if path.suffix.lower()=='.png' else 'image/jpeg'
        data=base64.b64encode(path.read_bytes()).decode('ascii')
        content.append({'type':'image_url','image_url':{'url':f'data:{mime};base64,{data}'}})
    payload={'messages':[{'role':'user','content':content}], 'temperature':0, 'max_tokens':32768,
             'response_format':{'type':'json_object'}, 'stream':False}
    request=urllib.request.Request(URL,data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type':'application/json'},method='POST')
    with urllib.request.urlopen(request,timeout=1200) as response:
        body=json.load(response)
    message=body['choices'][0]['message']
    answer=message.get('content') or ''
    if not answer.strip():
        print(
            "Empty VLM answer. "
            f"finish_reason={body['choices'][0].get('finish_reason')}, "
            f"usage={body.get('usage')}, "
            f"reasoning_length={len(message.get('reasoning_content') or '')}",
            file=sys.stderr
        )
        raise RuntimeError("Qwen returned no final answer")
    answer=re.sub(r'^```(?:json)?\s*|\s*```$','',answer.strip(),flags=re.I)
    parsed=json.loads(answer)
    if not isinstance(parsed,dict):
        raise ValueError('VLM returned non-object JSON')
    print(json.dumps(parsed,ensure_ascii=False))

if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print(f'eval_adapter error: {type(exc).__name__}: {exc}',file=sys.stderr)
        sys.exit(1)
