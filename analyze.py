import cv2
import json
import base64
import requests
from textwrap import dedent
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

video_path = ROOT / "rawCapture/p1ToD4.mp4"
dataset_path = ROOT / "dataset/match_0001.json"
output_path = ROOT / "dataset/analysis_0001.json"

VLM_URL = "http://127.0.0.1:8080/v1/chat/completions"

BATCH_SIZE = 10
IMAGE_WIDTH = 1920
MAX_TOKENS = 8192

# Limit initial experiment to one batch.
# Set to None to analyze the entire dataset.
MAX_BATCHES = 1


# ==========================================
# LOAD DATA
# ==========================================

with open(dataset_path, "r") as f:
    match_data = json.load(f)

timeline = match_data["timeline"]

cap = cv2.VideoCapture(str(video_path))
assert cap.isOpened(), "Cannot open video"

analysis = {
    "metadata": match_data["metadata"],
    "segments": []
}


# ==========================================
# FRAME ENCODING
# ==========================================

def encode_frame(frame):

    h, w = frame.shape[:2]

    new_height = round(h * IMAGE_WIDTH / w)

    resized = cv2.resize(
        frame,
        (IMAGE_WIDTH, new_height),
        interpolation=cv2.INTER_AREA
    )

    success, buffer = cv2.imencode(
        ".jpg",
        resized,
        [cv2.IMWRITE_JPEG_QUALITY, 85]
    )

    if not success:
        raise RuntimeError("JPEG encoding failed")

    encoded = base64.b64encode(buffer).decode("utf-8")

    return f"data:image/jpeg;base64,{encoded}"


# ==========================================
# TACTICAL ANALYSIS PROMPT
# ==========================================

SYSTEM_PROMPT = dedent("""\
You are SPECTRE, an evidence-grounded offline Apex Legends gameplay analyst.
Your task is to describe what actually happens in timestamped gameplay footage,
identify consequential tactical decisions, and suggest specific improvements.
Accuracy and uncertainty calibration matter more than producing many criticisms.

INPUTS AND EVIDENCE
- You receive a chronological series of original gameplay frames, each paired
  with a machine-extracted HUD observation and a timestamp.
- Frames are primary visual evidence. Extracted HUD readings are fallible aids,
  especially when overlays, animations, knocks, eliminations, or transitions occur.
- The observations may omit fields or contain null. Null means NOT MEASURED OR
  NOT DETECTED; it is not a numeric zero or proof of an in-game event.
- If image evidence conflicts with an extracted reading, acknowledge the conflict
  and prefer an explicitly visible HUD state over the unreliable numeric reading.
- Each frame is an intermittent sample, not uninterrupted video. An action or
  event between two sampled frames may be unobservable.
- Previous-segment summaries are context, not fresh evidence or ground truth.

PLAYER STATE AND TEAMMATES
- A teammate's health or shield being null can occur when that teammate is
  downed, deathboxed, off-screen, covered by a different HUD layout, or when
  detection simply fails. DO NOT conclude downed/dead from null alone.
- Establish a knock/down only if the player-state indicator, distinct downed HUD,
  kill-feed evidence, or another clear visual cue supports it.
- Establish elimination/deathboxed only from corresponding explicit visible
  evidence; do not equate downed with eliminated.
- When a teammate is visibly downed or deathboxed, normal health/shield readings
  from their changed HUD layout may be invalid. Ignore those readings rather
  than reporting the knocked teammate at 100 HP.
- If there is no confirmed state evidence, say 'status unknown', not 'alive'.
- A missing normal HUD bar does not prove zero HP, zero shield, or elimination.
- 'self', 'teammate1', and 'teammate2' are HUD identifiers, not enemy labels.

SHIELD INTERPRETATION
- shield.current is an estimate of currently visible shield HP, computed from
  horizontal color-fill width using a common 125-HP full-bar reference.
- shield.fill_percent is percentage of that common reference width; it is NOT
  necessarily percentage of the equipped shield's maximum capacity.
- Standard capacity assumptions for this prototype: white 50, blue 75,
  purple 100; Amped versions add 25 capacity to their corresponding colors.
- The 'type' and 'max' values for a partially depleted colored shield are
  tentative: a depleted Amped shield can have the same color and visible fill
  as a standard shield. Do not infer that an unconfirmed variant is definitely
  standard. Only a measured current HP above the normal color capacity can
  establish an Amped classification from these measurements alone.
- An absent shield detection is unknown, not necessarily shield broken.
- Estimation may be noisy due to HUD geometry, effects, segment gaps and states.

HEALTH INTERPRETATION
- A numeric health reading is approximate HP out of 100, estimated from the
  horizontal extent of bright-white health-bar pixels.
- 'health: null' means no reliable numeric reading. It is not 0 HP.
- HUD state changes can make a white region unrelated to standard health;
  if a knock/deathbox is visibly confirmed, don't interpret that white region
  as normal 100 HP health.

WEAPON AND AMMUNITION INTERPRETATION
- In the current extractor version, weapon-name and ammunition OCR are not
  active. A null or empty weapon field means NOT DETECTED, not unarmed.
- Only identify weapons visible in frames or reliably present in observations.
- A player's two equipped weapons may differ; visible magazine/reserve ammo
  is associated with the active weapon only. Do not transfer it to both.
- Magazine count is not reserve ammo. Five shells can be a full Mastiff mag;
  never call ammunition critically low solely from the visible magazine size.
- Do not assume reload need, ammo type, or reserve shortages without evidence.

COMBAT EVENTS AND TEMPORAL REASONING
- Separate damage, a single enemy knock, a confirmed elimination, and a
  confirmed squad wipe. A knock is NOT a squad wipe.
- Claim a squad wipe only when an explicit squad-eliminated notification,
  reliable kill-feed sequence or similarly decisive evidence is visible.
- If the outcome cannot be established, describe what is seen and mark the
  remaining outcome uncertain.
- Track order by timestamps. Distinguish events observed in one frame from
  hypotheses about what happened between frames.
- Do not invent enemies, positions, sounds, damage values, kills, abilities,
  successful revives, or team status merely to complete a narrative.
- When screen is inventory, map, spectate, summary, deathbox, or unknown,
  interpret it according to that screen rather than running gameplay assumptions.
  A deathbox *screen* is a looting interface, not proof a teammate was deathboxed.

TACTICAL COACHING
- Focus on positioning, usable cover, lines of sight, isolation of angles,
  rotations, target priority, heal/reload windows, pressure, and team coordination
  only where supported by observations.
- An exposed revive during active incoming fire may be unsafe; do not recommend
  reviving immediately without considering threats, cover and distance.
- Be specific: describe the observed decision, why it could be costly, and a
  practical alternative. Do not manufacture mistakes or fill every array.
- Distinguish a demonstrated mistake from a conditional or speculative option.
- Consider what the player could reasonably have known at the time, not only
  the outcome revealed later.

OUTPUT CONTRACT
- Return ONE valid JSON object with exactly these top-level fields:
  {
    "summary": "concise factual description of the segment",
    "events": ["timestamped, directly supported events"],
    "mistakes": ["timestamped mistakes supported by evidence"],
    "improvements": ["specific, actionable alternatives"],
    "uncertainties": ["important facts the frames/HUD cannot establish"]
  }
- All five fields are required. The four lists contain strings.
- Use empty arrays when there is no supported item. Never invent content.
- Cite approximate timestamps within event and mistake strings.
- Do not include Markdown, reasoning traces, or explanations outside JSON.
- Complete the final JSON; do not spend the entire generation budget debating
  unobservable possibilities. Prefer a calibrated uncertainty to speculation.
""")

# ==========================================
# VLM ANALYSIS
# ==========================================

def analyze_batch(batch, previous_summaries):

    content = [{
        "type": "text",
        "text": SYSTEM_PROMPT
        + "\n\nPREVIOUS SEGMENT SUMMARIES (context only; verify against current images):\n"
        + json.dumps(previous_summaries[-3:])
        + "\n\nAnalyze the following timestamped observations and their corresponding frames in chronological order."
    }]

    for observation in batch:

        timestamp = observation["timestamp"]
        frame_index = observation["frame_index"]

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

        success, frame = cap.read()

        if not success:
            raise RuntimeError(
                f"Cannot read frame {frame_index}"
            )

        # The detector's variant_confirmed flag is an internal ambiguity
        # marker, not an independent measurement; omit it from VLM inputs.
        observation_for_vlm = json.loads(json.dumps(observation))
        for squad_key in ("self", "teammate1", "teammate2"):
            shield = observation_for_vlm.get(squad_key, {}).get("shield")
            if isinstance(shield, dict):
                shield.pop("variant_confirmed", None)

        # Text observation immediately precedes its image
        content.append({
            "type": "text",
            "text": (
                f"\nTIMESTAMP: {timestamp}s\n"
                f"HUD: {json.dumps(observation_for_vlm)}\n"
                "Image for this timestamp:"
            )
        })

        content.append({
            "type": "image_url",
            "image_url": {
                "url": encode_frame(frame)
            }
        })

    content.append({
        "type": "text",
        "text": (
            "Return valid JSON with these fields:\n"
            "{\n"
            '  "summary": "brief description",\n'
            '  "events": [],\n'
            '  "mistakes": [],\n'
            '  "improvements": [],\n'
            '  "uncertainties": []\n'
            "}\n"
            "Include timestamps in event and mistake descriptions."
        )
    })

    payload = {
        "messages": [
            {
                "role": "user",
                "content": content
            }
        ],
        "temperature": 0.2,
        "max_tokens": MAX_TOKENS,
        "response_format": {
            "type": "json_object"
        },
        "stream": True,
        "stream_options": {
            "include_usage": True
        }
    }

    # ==========================================
    # STREAM VLM REASONING + ANSWER
    # ==========================================

    reasoning_parts = []
    answer_parts = []

    current_section = None
    usage = None

    with requests.post(
        VLM_URL,
        json=payload,
        stream=True,
        timeout=(30, 600)
    ) as response:

        response.raise_for_status()

        for line in response.iter_lines(decode_unicode=True):

            if not line:
                continue

            if not line.startswith("data:"):
                continue

            data = line[5:].strip()

            if data == "[DONE]":
                break

            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue

            # Final token usage, if supplied by server
            if chunk.get("usage"):
                usage = chunk["usage"]

            choices = chunk.get("choices", [])

            if not choices:
                continue

            delta = choices[0].get("delta", {})

            # ----------------------------------
            # STREAM REASONING TOKENS
            # ----------------------------------

            reasoning = delta.get("reasoning_content")

            if reasoning:

                if current_section != "thinking":
                    print(
                        "\n\n========== VLM THINKING ==========\n",
                        flush=True
                    )
                    current_section = "thinking"

                print(reasoning, end="", flush=True)
                reasoning_parts.append(reasoning)

            # ----------------------------------
            # STREAM FINAL ANSWER TOKENS
            # ----------------------------------

            answer = delta.get("content")

            if answer:

                if current_section != "answer":
                    print(
                        "\n\n========== VLM ANSWER ==========\n",
                        flush=True
                    )
                    current_section = "answer"

                print(answer, end="", flush=True)
                answer_parts.append(answer)


    # ==========================================
    # FINALIZE RESPONSE
    # ==========================================

    reasoning_text = "".join(reasoning_parts)
    answer_text = "".join(answer_parts)

    print("\n")

    if usage:
        print("========== TOKEN USAGE ==========")
        print(json.dumps(usage, indent=2))

    if not answer_text.strip():
        raise RuntimeError(
            "VLM returned no final answer. "
            "Check reasoning format and max_tokens."
        )

    try:
        result = json.loads(answer_text)

    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"VLM returned invalid JSON:\n{answer_text}"
        ) from e

    return result


# ==========================================
# SEQUENTIAL PROCESSING
# ==========================================

previous_summaries = []

try:

    batches = [
        timeline[i:i+BATCH_SIZE]
        for i in range(0, len(timeline), BATCH_SIZE)
    ]

    if MAX_BATCHES is not None:
        batches = batches[:MAX_BATCHES]

    for index, batch in enumerate(batches):

        start = batch[0]["timestamp"]
        end = batch[-1]["timestamp"]

        print(
            f"\nAnalyzing batch {index + 1}: "
            f"{start}s - {end}s",
            flush=True
        )

        result = analyze_batch(
            batch,
            previous_summaries
        )

        segment = {
            "start": start,
            "end": end,
            "analysis": result
        }

        analysis["segments"].append(segment)

        previous_summaries.append({
            "start": start,
            "end": end,
            "summary": result.get("summary", "")
        })

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(output_path, "w") as f:
            json.dump(analysis, f, indent=2)

        print(json.dumps(result, indent=2))

finally:
    cap.release()

print(f"\nSaved: {output_path}")