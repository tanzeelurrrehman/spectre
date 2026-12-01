import cv2
import argparse
import math
import json
import numpy as np
from pathlib import Path
from copy import deepcopy

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser(description="SPECTRE HUD extractor; fixed calibrated resolution")
parser.add_argument('--video', type=Path, default=ROOT / 'rawCapture/p1ToD4.mp4')
parser.add_argument('--config', type=Path, default=ROOT / 'hud/hud_regions.json')
parser.add_argument('--output', type=Path, default=ROOT / 'dataset/match_0001.json')
parser.add_argument('--start', type=float, default=540)
parser.add_argument('--end', type=float, default=565)
parser.add_argument('--sample-fps', type=float, default=5)
args = parser.parse_args()
video_path, config_path, output_path = args.video, args.config, args.output
sample_fps, start_time, end_time = args.sample_fps, args.start, args.end
if not all(math.isfinite(x) for x in (sample_fps,start_time,end_time)) or not 0 < sample_fps or not 0 <= start_time < end_time:
    parser.error('invalid sampling range')

min_confidence = 0.85

# ==========================================
# OBSERVATION STRUCTURE
# ==========================================

observation_template = {
    "timestamp": None,
    "frame_index": None,

    "self": {
        "legend": None,
        "health": None,
        "shield": None
    },

    "teammate1": {
        "legend": None,
        "health": None,
        "shield": None
    },

    "teammate2": {
        "legend": None,
        "health": None,
        "shield": None
    },

    "confidence": None,
    "field_confidence": {}
}

match_memory = {
    "metadata": {
        "game": "Apex Legends",
        "map": None,
        "mode": None
    },
    "timeline": []
}

with open(config_path) as f:
    config = json.load(f)

# ==========================================
# SCREEN CLASSIFIER
# ==========================================

screen_identifiers = {}

for name, screen in config["screens"].items():

    identifier = screen.get("screen_identifier")
    if not identifier:
        continue

    x, y, w, h = identifier["roi"]

    # Support paths relative to either hud/ or project root
    path = Path(identifier["template"])
    if not path.is_absolute():
        hud_path = config_path.parent / path
        root_path = ROOT / path
        path = hud_path if hud_path.is_file() else root_path

    template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if template is None:
        raise FileNotFoundError(path)

    if template.shape != (h, w):
        raise ValueError(f"Template size mismatch: {name}")

    screen_identifiers[name] = {
        "roi": (x, y, w, h),
        "template": template,
        "threshold": identifier.get("threshold", 0.90)
    }

print("Loaded screen identifiers:", list(screen_identifiers))


def detect_screen(frame):

    matches = []

    for name, data in screen_identifiers.items():

        x, y, w, h = data["roi"]
        crop = frame[y:y+h, x:x+w]

        if crop.shape[:2] != (h, w):
            continue

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # Reject nearly featureless patches
        if gray.std() < 5 or data["template"].std() < 5:
            continue

        score = float(cv2.matchTemplate(
            gray,
            data["template"],
            cv2.TM_CCOEFF_NORMED
        )[0, 0])

        if np.isfinite(score) and score >= data["threshold"]:
            matches.append((name, score))

    matches.sort(key=lambda item: item[1], reverse=True)

    if matches:
        if len(matches) > 1 and matches[0][1] - matches[1][1] < 0.05:
            return "unknown", matches[0][1]

        return matches[0]

    # Fallback: identify gameplay using self-legend portrait
    legend, score = recognize_legend(frame, "self")

    if legend is not None and score >= 0.90:
        return "gameplay", score

    return "unknown", score

# ==========================================
# LEGEND EXTRACTOR
# ==========================================

# Load and resize all templates ONCE
legend_data = {}

for player in ["self", "tm1", "tm2"]:

    region = config["screens"]["gameplay"][player]["legend"]
    x, y, w, h = region["roi"]

    templates = {}

    for name, path in region["templates"].items():

        template_path = config_path.parent / path
        template = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)

        if template is None:
            raise FileNotFoundError(template_path)

        templates[name] = cv2.resize(template, (w, h))

    legend_data[player] = {
        "roi": (x, y, w, h),
        "templates": templates
    }

    print(f"{player}: loaded {len(templates)} templates")


def recognize_legend(frame, player):

    data = legend_data[player]
    x, y, w, h = data["roi"]

    crop = frame[y:y+h, x:x+w]

    if crop.shape[:2] != (h, w):
        return None, 0.0

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    scores = {}

    for name, template in data["templates"].items():

        scores[name] = float(
            cv2.matchTemplate(
                gray,
                template,
                cv2.TM_CCOEFF_NORMED
            )[0, 0]
        )

    best = max(scores, key=scores.get)
    confidence = scores[best]

    return (
        best if confidence >= min_confidence else None,
        confidence
    )

# ==========================================
# HEALTH + SHIELD EXTRACTORS
# ==========================================
# HUD config format:
# shield: {"roi": [x,y,w,h], "max_width": w,
#          "max_shield_value": 125,
#          "colors_hsv": {"white": [h,s,v], "blue": ..., "purple": ...}}
# health: {"roi": [x,y,w,h]}
#
# IMPORTANT: The bar is assumed to have one fixed pixel scale for shield
# HP across all colors/variants. A partly depleted Amped bar is NOT
# distinguishable from a normal bar of the same color and remaining HP.

gameplay_config = config["screens"]["gameplay"]
shield_data = {}
health_data = {}

for player in ["self", "tm1", "tm2"]:
    player_cfg = gameplay_config[player]
    shield_cfg = player_cfg.get("shield")
    health_cfg = player_cfg.get("health")

    if shield_cfg and "roi" in shield_cfg and "colors_hsv" in shield_cfg:
        shield_data[player] = shield_cfg
    else:
        print(f"WARNING: {player}: shield ROI/colors missing; skipping")

    if health_cfg and "roi" in health_cfg:
        health_data[player] = health_cfg
    else:
        print(f"WARNING: {player}: health ROI missing; skipping")


# HSV references for player-specific white/blue/purple bars.
# Values are calibrated by clicking a filled color in the notebook.
def shield_color_mask(hsv, ref):
    ref_h, ref_s, ref_v = map(int, ref)
    h = hsv[:, :, 0].astype(np.int16)
    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)

    if ref_s < 45:  # White: saturation is more useful than hue.
        return (s < 48) & (v >= max(175, ref_v - 65))

    hue_diff = np.abs(h - ref_h)
    hue_diff = np.minimum(hue_diff, 180 - hue_diff)
    return (hue_diff <= 12) & (np.abs(s - ref_s) <= 70) & (v >= max(75, ref_v - 85))


def filled_extent(mask, max_gap=4):
    """Find a left-anchored horizontal fill, skipping small segment gaps.

    Returns (filled_width, fraction of columns matched in tracked interval),
    or (None, 0) if no credible fill begins near the left edge.
    """
    columns = np.mean(mask, axis=0) >= 0.45
    width = len(columns)
    start = next((i for i in range(min(7, width)) if columns[i]), None)
    if start is None:
        return None, 0.0

    end = start
    gap = 0
    for i in range(start + 1, width):
        if columns[i]:
            end = i
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break

    extent = end + 1
    match_fraction = float(np.mean(columns[start:extent]))
    return extent, match_fraction


def center_hsv(frame, roi):
    x, y, w, h = map(int, roi)
    crop = frame[y:y+h, x:x+w]
    if w <= 0 or h <= 0 or crop.shape[:2] != (h, w):
        return None
    # Avoid HUD borders. For very thin teammate bars, retain >= 1 row.
    y0 = max(0, h // 4)
    y1 = max(y0 + 1, (3 * h + 3) // 4)
    return cv2.cvtColor(crop[y0:y1], cv2.COLOR_BGR2HSV)


# Nominal capacities are rules in the extractor, not stored in the notebook.
NORMAL_CAPS = {"white": 50, "blue": 75, "purple": 100}
AMPED_CAPS = {"white": 75, "blue": 100, "purple": 125}


def recognize_shield(frame, player):
    data = shield_data.get(player)
    if data is None:
        return None, 0.0

    hsv = center_hsv(frame, data["roi"])
    if hsv is None:
        return None, 0.0

    candidates = []
    for color, reference in data["colors_hsv"].items():
        if color not in NORMAL_CAPS:
            continue
        mask = shield_color_mask(hsv, reference)
        extent, coverage = filled_extent(mask)
        if extent is None:
            continue
        # A few isolated columns should not become a shield reading.
        if extent < 4 or coverage < 0.55:
            continue
        candidates.append((color, extent, coverage))

    if not candidates:
        # Could be an empty shield, a knockout, or occluded HUD.
        # Do not silently equate absence of detection to 0 HP.
        return {"type": None, "current": None, "max": None,
                "fill_percent": None, "variant_confirmed": False}, 0.0

    color, extent, coverage = max(candidates, key=lambda c: (c[1] * c[2], c[2]))
    full_width = int(data.get("max_width", data["roi"][2]))
    full_hp = int(data.get("max_shield_value", 125))
    if full_width <= 0:
        return None, 0.0

    current = max(0, min(full_hp, round(extent / full_width * full_hp)))
    normal_cap = NORMAL_CAPS[color]
    amped = current > normal_cap
    shield_type = color + "Amped" if amped else color
    assumed_max = AMPED_CAPS[color] if amped else normal_cap

    return {
        "type": shield_type,
        "current": current,
        "max": assumed_max,
        # Fraction of the common 125-HP reference bar, not of this shield's max.
        "fill_percent": round(100 * extent / full_width, 1),
        # A visibly over-normal HP amount proves Amped; otherwise uncertain.
        "variant_confirmed": amped
    }, round(coverage, 3)


def recognize_health(frame, player):
    data = health_data.get(player)
    if data is None:
        return None, 0.0

    hsv = center_hsv(frame, data["roi"])
    if hsv is None:
        return None, 0.0

    # Health is white when filled. Avoid counting saturated graphics.
    mask = cv2.inRange(hsv, (0, 0, 200), (179, 40, 255)) > 0
    extent, coverage = filled_extent(mask)
    if extent is None or extent < 4 or coverage < 0.55:
        # Unknown rather than fabricated 0 HP.
        return None, 0.0

    width = int(data["roi"][2])
    hp = max(0, min(100, round(100 * extent / width)))
    return hp, round(coverage, 3)


# Weapon ROIs were removed from hud_regions.json. No weapon OCR is run.
EXTRACTORS = {
    "self.legend": lambda frame: recognize_legend(frame, "self"),
    "teammate1.legend": lambda frame: recognize_legend(frame, "tm1"),
    "teammate2.legend": lambda frame: recognize_legend(frame, "tm2"),

    "self.shield": lambda frame: recognize_shield(frame, "self"),
    "teammate1.shield": lambda frame: recognize_shield(frame, "tm1"),
    "teammate2.shield": lambda frame: recognize_shield(frame, "tm2"),

    "self.health": lambda frame: recognize_health(frame, "self"),
    "teammate1.health": lambda frame: recognize_health(frame, "tm1"),
    "teammate2.health": lambda frame: recognize_health(frame, "tm2"),
}

# ==========================================
# VIDEO PROCESSING
# ==========================================

cap = cv2.VideoCapture(str(video_path))
assert cap.isOpened(), f"Cannot open {video_path}"

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if not math.isfinite(fps) or not 0 < sample_fps <= fps or not 0 <= start_time < end_time <= total_frames / fps:
    cap.release(); raise ValueError('invalid video FPS or sampling bounds')
resolution = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
if resolution != config.get('resolution'):
    cap.release(); raise ValueError(f'Video resolution {resolution} does not match HUD calibration {config.get("resolution")}')
match_memory['metadata'].update(video_fps=fps, resolution=resolution, sample_fps=sample_fps, video_name=video_path.name)


start_frame = round(start_time * fps)
cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

current_frame = start_frame
sample_count = math.ceil((end_time - start_time) * sample_fps)

try:
    for i in range(sample_count):

        timestamp = start_time + i / sample_fps
        target_frame = round(timestamp * fps)

        if target_frame >= total_frames: break

        # Advance sequentially
        while current_frame < target_frame:
            if not cap.grab():
                raise RuntimeError(f"Cannot advance to frame {target_frame}")
            current_frame += 1

        success, frame = cap.read()
        if not success:
            raise RuntimeError(f"Cannot read frame {target_frame}")

        current_frame += 1

        # Create observation
        observation = deepcopy(observation_template)
        observation["timestamp"] = round(target_frame / fps, 3)
        observation["frame_index"] = target_frame

        screen, screen_score = detect_screen(frame)

        observation["screen"] = screen
        observation["screen_confidence"] = round(screen_score, 3)

        print(f"{timestamp:.1f}s | SCREEN: {screen} | Score: {screen_score:.3f}")

        if screen == "gameplay":
            # Run all registered gameplay extractors
            for field, extractor in EXTRACTORS.items():

                value, confidence = extractor(frame)

                player, attribute = field.split(".")

                observation[player][attribute] = value
                observation["field_confidence"][field] = round(float(confidence), 3) if np.isfinite(confidence) else None

                print(
                    f"{timestamp:.1f}s | {field}: {value} "
                    f"| Score: {confidence:.3f}"
                )

        match_memory["timeline"].append(observation)

finally:
    cap.release()


# ==========================================
# SAVE DATASET
# ==========================================

output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(match_memory, f, indent=2)

print(f"\nSaved {len(match_memory['timeline'])} observations.")
print(f"Output: {output_path}")