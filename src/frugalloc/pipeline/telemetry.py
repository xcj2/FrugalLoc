"""Durable, request-level usage accounting. Never logs prompts, keys or responses."""
from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import threading
import time
import uuid


class Ledger:
    def __init__(self, path, context=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.context = context or {}
        self.lock = threading.Lock()

    def emit(self, event, **fields):
        row = dict(self.context, event=event, time_unix_ns=time.time_ns(), **fields)
        with self.lock, self.path.open('a', encoding='utf-8') as out:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
            out.flush()
            os.fsync(out.fileno())


def usage_dict(usage):
    if usage is None:
        return None
    return usage.model_dump() if hasattr(usage, 'model_dump') else dict(usage)


class Tracker:
    def __init__(self, ledger, request_tags=None):
        self.ledger = ledger
        self.request_tags = request_tags
        self.pending = {}
        atexit.register(self.shutdown)

    def start(self, kwargs):
        rid = uuid.uuid4().hex
        self.pending[rid] = time.perf_counter()
        self.ledger.emit('request_start', request_id=rid, model=kwargs.get('model'),
                         stream=bool(kwargs.get('stream')),
                         **(self.request_tags(kwargs) if self.request_tags else {}))
        return rid

    def usage(self, rid, value):
        value = usage_dict(value)
        if value is not None:
            # A usage chunk is a cumulative snapshot, NOT an increment.
            self.ledger.emit('request_usage', request_id=rid, usage=value)

    def finish(self, rid, status, error=None):
        start = self.pending.pop(rid, None)
        if start is not None:
            self.ledger.emit('request_end', request_id=rid, status=status,
                             elapsed_seconds=time.perf_counter() - start,
                             error_type=type(error).__name__ if error else None)

    def shutdown(self):
        for rid in list(self.pending):
            self.finish(rid, 'interrupted_or_unconsumed')

    def wrap(self, create):
        tracker = self

        def measured(resource, *args, **kwargs):
            # Do not silently miss SDK-internal retries. Existing audited runners use 0.
            client = getattr(resource, '_client', None)
            if getattr(client, 'max_retries', 0) != 0:
                raise RuntimeError('Cost audit requires OpenAI max_retries=0; use explicit retries.')
            rid = tracker.start(kwargs)
            try:
                response = create(resource, *args, **kwargs)
                if kwargs.get('stream'):
                    return TrackedStream(response, tracker, rid)
                tracker.usage(rid, getattr(response, 'usage', None))
                tracker.finish(rid, 'response_received')
                return response
            except BaseException as exc:
                tracker.finish(rid, 'request_error', exc)
                raise
        return measured


class TrackedStream:
    def __init__(self, stream, tracker, rid):
        self.stream, self.tracker, self.rid = stream, tracker, rid
        self.iterator = iter(stream)

    def __iter__(self):
        return self

    def __next__(self):
        try:
            chunk = next(self.iterator)
            self.tracker.usage(self.rid, getattr(chunk, 'usage', None))
            return chunk
        except StopIteration:
            self.tracker.finish(self.rid, 'stream_complete')
            raise
        except BaseException as exc:
            self.tracker.finish(self.rid, 'stream_error', exc)
            raise

    def close(self):
        try:
            self.stream.close()
        finally:
            self.tracker.finish(self.rid, 'stream_closed_early')

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __getattr__(self, key):
        return getattr(self.stream, key)


def read_events(path):
    rows = []
    if Path(path).exists():
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # Hard termination may leave a partial final append.
                rows.append({'event': 'unreadable_ledger_line'})
    return rows


def summarize_requests(events):
    requests = {}
    corrupt = 0
    for event in events:
        if event['event'] == 'unreadable_ledger_line':
            corrupt += 1
        rid = event.get('request_id')
        if not rid:
            continue
        row = requests.setdefault(rid, {})
        if event['event'] == 'request_usage':
            row['usage'] = event['usage']
        elif event['event'] == 'request_end':
            row['end'] = event
    result = dict(requests=len(requests), unknown_usage_requests=0,
                  incomplete_requests=0, known_prompt_tokens=0,
                  known_completion_tokens=0, known_total_tokens=0,
                  request_elapsed_seconds=0.0, corrupt_ledger_lines=corrupt)
    for row in requests.values():
        u = row.get('usage') or {}
        for src, dst in [('prompt_tokens', 'known_prompt_tokens'),
                         ('completion_tokens', 'known_completion_tokens'),
                         ('total_tokens', 'known_total_tokens')]:
            value = u.get(src)
            if isinstance(value, (int, float)):
                result[dst] += value
        if not all(isinstance(u.get(k), (int, float)) for k in
                   ('prompt_tokens', 'completion_tokens', 'total_tokens')):
            result['unknown_usage_requests'] += 1
        end = row.get('end', {})
        result['request_elapsed_seconds'] += end.get('elapsed_seconds', 0)
        if end.get('status') not in ('response_received', 'stream_complete'):
            result['incomplete_requests'] += 1
    result['usage_complete'] = not (result['unknown_usage_requests'] or corrupt)
    return result
