"""Small tracked JSONL ledgers with read compatibility for an ignored legacy path.

One writer per ledger. Reads never migrate or mutate files; appends first copy
missing legacy rows so a later commit carries the whole history to cloud runners.
"""
import datetime as dt
import json
import os
from pathlib import Path


def _rows(path):
    if path is None or not Path(path).exists():
        return []
    result = []
    for n, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError('expected object')
        except ValueError as exc:
            # Never discard unreadable retry evidence or append onto a torn row.
            raise ValueError(f'{path}:{n}: unreadable ledger; repair before retrying') from exc
        result.append(row)
    return result


def _key(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)


def read(path, legacy=None, *, time_key='ts'):
    """Merge both files, dedupe whole objects, and keep timestamped events in order.

    Old fixtures/records without timestamps retain source order ahead of dated
    rows. Equal timestamps retain append order (legacy first, then tracked).
    """
    seen, result = set(), []
    for row in _rows(legacy) + _rows(path):
        key = _key(row)
        if key not in seen:
            seen.add(key)
            result.append(row)

    def stamp(row):
        value = row.get(time_key)
        if value is None:
            return dt.datetime.min.replace(tzinfo=dt.timezone.utc)
        when = dt.datetime.fromisoformat(value.replace('Z', '+00:00'))
        if when.utcoffset() is None:
            raise ValueError(f'ledger {time_key} needs a timezone')
        return when

    return sorted(result, key=stamp)


def _append(path, rows):
    if not rows:
        return
    path = Path(path)
    payload = ''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A valid last JSON row need not have a trailing newline.
    separator = ''
    if path.exists() and path.stat().st_size:
        with path.open('rb') as stream:
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b'\n':
                separator = '\n'
    with path.open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(separator + payload)
        stream.flush()
        os.fsync(stream.fileno())


def migrate(path, legacy=None, *, time_key='ts'):
    """Copy unseen legacy rows to the tracked file, without altering the old file."""
    rows = read(path, legacy, time_key=time_key)
    existing = {_key(row) for row in _rows(path)}
    missing = [row for row in rows if _key(row) not in existing]
    _append(path, missing)
    return len(missing)


def append(path, row, legacy=None, *, time_key='ts'):
    migrate(path, legacy, time_key=time_key)
    _append(path, [row])
