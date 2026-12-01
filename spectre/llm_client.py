"""Streaming llama.cpp adapter; preserve final candidates even on rejection."""
import base64
import datetime
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
import uuid
from .perception.generation_guard import EvidenceGenerationError, StreamingObservationGuard


class LocalModel:
    def __init__(self, url, model, timeout=120, max_tokens=2048):
        self.url = url.rstrip('/')
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.text_context_limit = None
        self.last_metadata = None

    def check_text_context(self, system, user_text):
        # llama.cpp native endpoint is outside /v1. Count both message texts, reserve
        # extra template overhead and the full output budget; no semantic truncation.
        if self.text_context_limit is None:return
        url=self.url.removesuffix('/v1')+'/tokenize'
        headers={'Content-Type':'application/json'}
        if os.getenv('SPECTRE_API_KEY'):headers['Authorization']='Bearer '+os.environ['SPECTRE_API_KEY']
        def count(text):
            req=urllib.request.Request(url,json.dumps({'content':text,'add_special':False}).encode(),headers)
            with urllib.request.urlopen(req,timeout=min(self.timeout,120)) as r:
                tokens=json.load(r)['tokens']
            if not isinstance(tokens,list):raise ValueError('invalid tokenizer response')
            return len(tokens)
        try: prompt_count=count(system)+count(user_text)
        except Exception as exc:raise ValueError(f'Cannot verify tactical context via llama.cpp /tokenize: {type(exc).__name__}; evidence retained') from exc
        required=prompt_count+1024+self.max_tokens
        print(f'[tactical-context] text_tokens={prompt_count}; template_margin=1024; generation_budget={self.max_tokens}; context_limit={self.text_context_limit}; estimated_required={required}',file=sys.stderr,flush=True)
        if required>self.text_context_limit:
            raise ValueError(f'Tactical evidence exceeds configured context: estimated {required} > {self.text_context_limit}; evidence retained, no truncation. Analyze shorter segments or use larger context.')

    def generate(self, system, data, frames=(), *, schema=None, stage='model'):
        self.last_metadata = None
        content = [{'type': 'text', 'text': json.dumps(data, ensure_ascii=False)}]
        if stage=='tactical' and not frames:self.check_text_context(system,content[0]['text'])
        for i, path in enumerate(frames):
            p = Path(path)
            b = p.read_bytes()
            if len(b) > 4_000_000:
                raise ValueError('frame exceeds 4 MB')
            mime = 'image/png' if p.suffix.lower() == '.png' else 'image/jpeg'
            meta = data.get('frame_metadata', [])
            if i < len(meta):
                content.append({'type': 'text', 'text': 'Next image metadata: ' + json.dumps(meta[i])})
            content.append({'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,' + base64.b64encode(b).decode()}})
        response_format = {'type': 'json_object'}
        if schema is not None and os.getenv('SPECTRE_SCHEMA', '1') != '0':
            response_format['schema'] = schema
        payload = {'model': self.model, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': content if frames else content[0]['text']}], 'max_tokens': self.max_tokens, 'temperature': 0, 'response_format': response_format, 'stream': True, 'stream_options': {'include_usage': True}}
        # Only Agent B changes default mode; visual inference retains its tested settings.
        thinking = os.getenv('SPECTRE_'+stage.upper()+'_THINKING', 'off' if stage=='tactical' else 'auto').lower()
        if thinking not in ('auto','on','off'):
            raise ValueError('thinking must be auto, on or off')
        visual_guard = StreamingObservationGuard() if stage=='evidence' else None
        if stage=='evidence' and thinking=='off':
            cap=int(os.getenv('SPECTRE_EVIDENCE_OUTPUT_CAP','4096'))
            if cap<1:raise ValueError('evidence output cap must be positive')
            payload['max_tokens']=min(self.max_tokens,cap)
        if thinking != 'auto':
            payload['chat_template_kwargs'] = {'enable_thinking': thinking=='on'}
        if stage=='tactical' and thinking=='off':
            # Qwen3.5 model-card non-thinking sampling; explicit overrides below.
            payload.update(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repeat_penalty=1.0)
        if stage=='tactical' and os.getenv('SPECTRE_TACTICAL_TEMPERATURE') is not None:
            payload['temperature']=float(os.environ['SPECTRE_TACTICAL_TEMPERATURE'])
        reasoning_cap=int(os.getenv('SPECTRE_'+stage.upper()+'_REASONING_MAX_CHARS','10000' if stage=='tactical' else '0'))
        if reasoning_cap<0:raise ValueError('reasoning cap must be nonnegative')
        headers = {'Content-Type': 'application/json'}
        if os.getenv('SPECTRE_API_KEY'):
            headers['Authorization'] = 'Bearer ' + os.environ['SPECTRE_API_KEY']
        root = Path(os.getenv('SPECTRE_DEBUG_DIR', str(Path(__file__).resolve().parent.parent / 'runs' / 'model_debug')))
        tag = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + stage + '_' + uuid.uuid4().hex[:8]
        folder = root / tag
        folder.mkdir(parents=True, exist_ok=False, mode=0o700)
        print(f"[{stage}] sending {len(frames)} images; max_tokens={payload['max_tokens']}; read timeout={self.timeout}s; thinking={thinking}; diagnostics={folder}", file=sys.stderr, flush=True)
        start = last = time.monotonic()
        reasoning_chars = 0
        answer_chars = 0
        finish = usage = timings = error = None
        completed = False
        answer_file = folder / 'final.txt'
        show_reasoning = os.getenv('SPECTRE_SHOW_REASONING') == '1'
        try:
            with answer_file.open('w', encoding='utf-8') as af:
                req = urllib.request.Request(self.url + '/chat/completions', json.dumps(payload).encode(), headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    for raw in r:
                        if time.monotonic() - start > self.timeout:
                            raise TimeoutError('model wall-clock budget exceeded while streaming')
                        if not raw.startswith(b'data:'):
                            continue
                        line = raw[5:].strip()
                        if line == b'[DONE]':
                            completed = True
                            break
                        chunk = json.loads(line)
                        if chunk.get('error'):
                            raise ValueError('server stream error: ' + str(chunk['error'])[:500])
                        if chunk.get('usage') is not None:
                            usage = chunk['usage']
                        if chunk.get('timings') is not None:
                            timings = chunk['timings']
                        for choice in chunk.get('choices', []):
                            if choice.get('index', 0) != 0:
                                continue
                            delta = choice.get('delta', {})
                            reasoning = delta.get('reasoning_content') or ''
                            final = delta.get('content') or ''
                            reasoning_chars += len(reasoning)
                            answer_chars += len(final)
                            if reasoning and show_reasoning:
                                print(reasoning, end='', file=sys.stderr, flush=True)
                            if reasoning_cap and reasoning_chars>reasoning_cap and not answer_chars:
                                raise TimeoutError(f'{stage} reasoning guard: {reasoning_chars} characters without final output; check llama.cpp thinking controls')
                            if final:
                                af.write(final)
                                af.flush()
                                print(final, end='', file=sys.stderr, flush=True)
                                if visual_guard is not None:visual_guard.feed(final)
                            if choice.get('finish_reason') is not None:
                                finish = choice['finish_reason']
                        now = time.monotonic()
                        if now - last >= 15:
                            print(f'\n[{stage}] {now-start:.0f}s; reasoning chars={reasoning_chars}; final chars={answer_chars}', file=sys.stderr, flush=True)
                            last = now
            if stage=='evidence' and finish=='length':
                raise EvidenceGenerationError('visual generation reached output token limit')
            if not completed or finish != 'stop':
                raise ValueError(f'incomplete model stream: finish_reason={finish!r}, done={completed}')
            s = answer_file.read_text(encoding='utf-8').strip()
            if not s:
                raise ValueError('no final model output')
            if s.startswith('```json') and s.endswith('```'):
                s = s[7:-3].strip()
            return json.loads(s)
        except urllib.error.HTTPError as exc:
            error = f'HTTP {exc.code}: {exc.read(8192).decode(errors="replace")}'
            print(f'\n[{stage}] {error}', file=sys.stderr, flush=True)
            raise
        except KeyboardInterrupt:
            error = 'KeyboardInterrupt: cancelled by operator'
            raise
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            print(f'\n[{stage}] {error}', file=sys.stderr, flush=True)
            raise
        finally:
            meta = dict(stage=stage, model=self.model, segment_id=data.get('segment_id') or data.get('evidence', {}).get('segment_id'), elapsed_s=round(time.monotonic()-start, 3), finish_reason=finish, completed=completed, usage=usage, timings=timings, reasoning_chars=reasoning_chars, answer_chars=answer_chars, error=error, schema_enabled='schema' in response_format, max_tokens=payload['max_tokens'], thinking_requested=thinking, reasoning_max_chars=reasoning_cap, sampling={k:payload[k] for k in ('temperature','top_p','top_k','min_p','presence_penalty','repeat_penalty') if k in payload})
            self.last_metadata = {**meta, 'diagnostics': str(folder)}
            (folder / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
            print(f'\n[{stage}] finish={finish}; usage={usage}; saved {answer_file}', file=sys.stderr, flush=True)
