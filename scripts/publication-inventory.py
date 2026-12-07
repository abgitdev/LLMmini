#!/usr/bin/env python3
"""Inventory tracked files for a proposed public export; never edit or publish."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

PATTERNS = {
    'home-path': re.compile(r'/Users/(?!Shared(?:/|\b)|example(?:/|\b)|test(?:/|\b)|user(?:/|\b)|fixture(?:/|\b))[^/\s"\'<>]+'),
    'volume-name': re.compile(r'/Volumes/[^/\n"\'<>]+'),
    'email': re.compile(r'[A-Za-z0-9._%+\-]+@(?![123]x\.(?:png|jpg|jpeg)\b)[A-Za-z0-9.\-]+\.[A-Za-z]{2,}'),
    'private-key': re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    'credential': re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{30,}|AKIA[A-Z0-9]{16})\b'),
    'signing-team': re.compile(r'(?:DEVELOPMENT_TEAM\s*[=:]\s*["\']?)[A-Z0-9]{10}\b'),
    'device-id': re.compile(r'\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{16}\b'),
}
PRIVATE = {'AGENTS.md', 'PROJECT_MEMORY.md', 'CHANGELOG.md', 'DESIGN_BRIEF.md', 'ROADMAP.md', 'LLM_MINI_IMPLEMENTATION_PLAN.md'}
# The published documentation; any other file under docs/ stays private.
PUBLIC_DOCS = {'docs/RELEASE.md', 'docs/BUILDING.md', 'docs/ENGINES.md', 'docs/LIMITS.md', 'docs/MCP.md',
               'docs/MODEL-TESTS.md', 'docs/SKILLS.md', 'docs/UNINSTALL.md', 'docs/UPDATES.md',
               'docs/images/llmmini-hero.png', 'docs/images/tour.gif', 'docs/images/mode-menu.png',
               'docs/images/agent-run.png', 'docs/images/computer-use.png', 'docs/images/council.png',
               'docs/images/compare.png', 'docs/images/introduction.png', 'docs/images/theme-dark.png',
               'docs/images/theme-light.png', 'docs/images/theme-glow-right.png', 'docs/images/theme-glow-left.png',
               'docs/images/speculative-decoding.png'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inventory(root):
    policy = json.loads((Path(__file__).with_name('publication-inventory-policy.json')).read_text())
    provenance = json.loads((Path(__file__).with_name('publication-artifact-provenance.json')).read_text())
    names = subprocess.check_output(['git', '-C', str(root), 'ls-files', '-z']).decode().split('\0')
    rows = []
    for name in sorted(filter(None, names)):
        path = root / name
        private = name in PRIVATE or (name.startswith(('docs/', 'Acceptance/')) and name not in PUBLIC_DOCS)
        findings = []
        if path.is_symlink():
            data = str(path.readlink()).encode()
        elif path.is_file():
            data = path.read_bytes()
        else:
            rows.append(dict(path=name, decision='needs-cleaning', reason='Missing tracked file', findings=[])); continue
        binary = b'\0' in data[:8192]
        rule = policy.get(name, {})
        accepted = rule.get('lineSHA256', {})
        if not binary:
            for line_number, line in enumerate(data.decode('utf-8', errors='replace').splitlines(), 1):
                for kind, pattern in PATTERNS.items():
                    for match in pattern.finditer(line):
                        # A synthetic key header is only accepted in the reviewed whole file.
                        allowed = (digest(data) == rule.get('syntheticKeyFileSHA256') if kind == 'private-key'
                                   else digest(line.encode()) in accepted.get(kind, []))
                        if not allowed:
                            findings.append(dict(kind=kind, line=line_number))
        binary_needs_review = binary and not name.endswith(('.png', '.jpg', '.jpeg', '.icns', '.pdf'))
        artifact = provenance.get(name, {})
        binary_reviewed = (binary_needs_review and digest(data) == artifact.get('sha256')
                           and all(artifact.get(k) for k in ('source', 'version', 'license', 'reason')))
        decision = 'private' if private else 'needs-cleaning' if findings or (binary_needs_review and not binary_reviewed) else 'public'
        reason = ('Internal history/evidence: retain privately; export only after owner selection' if private else
                  'Review flagged lines before public export' if findings else
                  'Binary artifact requires provenance and metadata review' if decision == 'needs-cleaning' else
                  artifact['reason'] if binary_reviewed else
                  rule.get('reason', 'Candidate for public export; automated scan found no flagged data'))
        rows.append(dict(path=name, decision=decision, reason=reason, findings=findings))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-public', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    rows = inventory(root)
    counts = {k: sum(r['decision'] == k for r in rows) for k in ('public', 'private', 'needs-cleaning')}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = ['# Publication preparation inventory', '',
                  'This is a proposed export policy, not authorization to publish, remove files or rewrite history.', '',
                  f"Counts: {counts}", '',
                  '## Owner decisions', '',
                  '- Recommended: create a new reviewed source export without private history. Keep this development repository intact.',
                  '- Alternative: publish selected current files after review; existing Git history still exposes earlier private content.',
                  '- Moving private notes alone does not sanitize history. History rewriting needs separate authorization.',
                  '- Retain upstream copyright notices and licence attribution; their public author emails are not automatically secrets.',
                  '- Resolve every needs-cleaning row, review binary provenance, and rerun the public scan before publication.', '',
                  '## File decisions', '', '| File | Proposed decision | Reason / flagged line numbers |', '|---|---|---|']
        for r in rows:
            flags = ', '.join(f"{f['kind']}:{f['line']}" for f in r['findings'])
            report.append(f"| {r['path']} | {r['decision']} | {r['reason']}{'; ' + flags if flags else ''} |")
        args.output.write_text('\n'.join(report) + '\n')
        args.output.with_suffix('.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(counts))
    if args.check_public and (counts['needs-cleaning'] or counts['private']):
        print('Publication blocked: resolve the private/export and cleanup decisions in the inventory.')
        raise SystemExit(1)

if __name__ == '__main__': main()
