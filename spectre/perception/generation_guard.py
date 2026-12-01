"""Bound degenerate visual JSON generation; never infer gameplay from the guard."""
import json
import re
from collections import Counter

MAX_PER_FRAME = 16
MAX_SCENE_PER_FRAME = 8
MAX_IDENTICAL = 3
SCENE_KINDS = {'environment', 'cover', 'terrain', 'geometry', 'scene', 'scene_description', 'environment_description'}


class EvidenceGenerationError(ValueError):
    """Retryable evidence generation failure, not a transport failure."""


class ObservationGuard:
    def __init__(self):
        self.frames = Counter()
        self.scenes = Counter()
        self.identical = Counter()

    def observe(self, row):
        if not isinstance(row, dict) or type(row.get('frame')) is not int:
            return
        f = row['frame']
        kind = str(row.get('kind', '')).lower().strip().replace(' ', '_')
        subject = str(row.get('subject', '')).lower().strip()
        value = row.get('value')
        normalized = ' '.join(value.lower().split()) if isinstance(value, str) else json.dumps(value, sort_keys=True)
        self.frames[f] += 1
        self.identical[(f, kind, subject, normalized)] += 1
        if kind in SCENE_KINDS:
            self.scenes[f] += 1
        if self.scenes[f] > MAX_SCENE_PER_FRAME:
            raise EvidenceGenerationError(f'visual repetition guard: frame {f} has >{MAX_SCENE_PER_FRAME} scene descriptions')
        if self.identical[(f, kind, subject, normalized)] >= MAX_IDENTICAL:
            raise EvidenceGenerationError(f'visual repetition guard: frame {f} repeated identical observation {MAX_IDENTICAL} times')
        if self.frames[f] > MAX_PER_FRAME:
            raise EvidenceGenerationError(f'visual repetition guard: frame {f} has >{MAX_PER_FRAME} observations')


class StreamingObservationGuard:
    """Parse completed objects in the observations array across SSE chunk boundaries.

    An incomplete object is never used as evidence. Final response validation remains
    authoritative. Memory is bounded separately by the evidence output token budget.
    """
    def __init__(self):
        self.buffer = ''
        self.started = False
        self.finished = False
        self.guard = ObservationGuard()
        self.decoder = json.JSONDecoder()

    def feed(self, chunk):
        if self.finished or not chunk:
            return
        self.buffer += chunk
        if not self.started:
            m = re.search(r'"observations"\s*:\s*\[', self.buffer)
            if not m:
                return
            self.buffer = self.buffer[m.end():]
            self.started = True
        while True:
            self.buffer = self.buffer.lstrip(' \t\r\n,')
            if not self.buffer:
                return
            if self.buffer[0] == ']':
                self.finished = True
                self.buffer = ''
                return
            try:
                row, end = self.decoder.raw_decode(self.buffer)
            except json.JSONDecodeError:
                return
            self.guard.observe(row)
            self.buffer = self.buffer[end:]


def validate_observations(candidate):
    guard = ObservationGuard()
    if isinstance(candidate, dict) and isinstance(candidate.get('observations'), list):
        for row in candidate['observations']:
            guard.observe(row)
