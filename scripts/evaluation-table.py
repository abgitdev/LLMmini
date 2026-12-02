#!/usr/bin/env python3
"""Summarize opt-in evaluation envelopes without reading model transcripts."""
import argparse
import collections
import json
import math
from pathlib import Path


def summarize(root):
    groups = collections.defaultdict(list)
    seen = set()
    for path in sorted(root.rglob('*-evaluation.json')):
        record = json.loads(path.read_text())
        if record.get('schemaVersion') != 1 or type(record.get('passed')) is not bool:
            raise ValueError(f'Invalid evaluation record: {path}')
        verdict = record.get('verdict')
        if verdict is not None and (verdict not in ('passed', 'failed', 'noOracle', 'cancelled') or (verdict == 'passed') != record['passed']):
            raise ValueError(f'Invalid verdict: {path}')
        if record['runID'] in seen:
            raise ValueError(f'Duplicate runID: {path}')
        seen.add(record['runID'])
        for key in ('packageFingerprint', 'sourceFingerprint', 'skillFingerprint'):
            value = record.get(key)
            if key == 'skillFingerprint' and value is None:
                continue
            if key == 'packageFingerprint' and value is None and not record['passed']:
                continue
            if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
                raise ValueError(f'Invalid {key}: {path}')
        if not isinstance(record.get('durationSeconds'), (int, float)) or not math.isfinite(record['durationSeconds']) or record['durationSeconds'] < 0:
            raise ValueError(f'Invalid duration: {path}')
        if any(type(record.get(k)) is not int or record[k] < 0 for k in ('toolCalls', 'failedToolCalls')) or record['failedToolCalls'] > record['toolCalls']:
            raise ValueError(f'Invalid tool counts: {path}')
        if not record['passed'] and not record.get('failureReason'):
            raise ValueError(f'Missing failure reason: {path}')
        key = (record['model'], record.get('packageFingerprint'), record['sourceRevision'], record['sourceFingerprint'], record['task'], record.get('skillFingerprint'))
        groups[key].append(record)
    rows = []
    for (model, package, revision, source, task, skill), records in sorted(groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        rows.append(dict(model=model, packageFingerprint=package, sourceRevision=revision,
                         sourceFingerprint=source, task=task, skillFingerprint=skill, runs=len(records),
                         passed=sum(r['passed'] for r in records),
                         meanSeconds=sum(r['durationSeconds'] for r in records)/len(records),
                         toolCalls=sum(r['toolCalls'] for r in records),
                         failedToolCalls=sum(r['failedToolCalls'] for r in records),
                         failures=[r['failureReason'] for r in records if not r['passed']]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    rows = summarize(args.directory)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    print('| Model | Package | Source | Task | Passed / runs | Mean seconds | Calls / failed |')
    print('|---|---|---|---|---:|---:|---:|')
    for r in rows:
        def cell(s): return str(s).replace('|', '\\|').replace('\n', ' ')
        print('| ' + ' | '.join(map(cell, [r['model'], (r['packageFingerprint'] or 'unavailable')[:12],
              r['sourceRevision'][:8] + '/' + r['sourceFingerprint'][:12], r['task'],
              f"{r['passed']} / {r['runs']}", f"{r['meanSeconds']:.2f}",
              f"{r['toolCalls']} / {r['failedToolCalls']}"])) + ' |')

if __name__ == '__main__':
    main()
