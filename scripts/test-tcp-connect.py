#!/usr/bin/env python3
"""Compile actual MLX TCP code with isolated syscall symbols; retain every oracle.

Usage: python3 scripts/test-tcp-connect.py [--real-fds | --ownership | --backoff] --evidence NEW_DIRECTORY
An optional --source original-utils.cpp runs the same strict oracle on a baseline.
Requires the local Apple Clang toolchain, uses no network or app test host.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading

sys.dont_write_bytecode = True
from k2_memory_probe import Settings, stop_reason, system

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'Packages/mlx-swift/Source/Cmlx/mlx/mlx/distributed/utils.cpp'
BACKOFF_SCENARIOS = ('negative-one', 'negative-min', 'negative-immediate',
                     'invalid-zero-negative', 'invalid-negative-min', 'invalid-zero-max',
                     'zero-one', 'zero-five', 'zero-immediate', 'zero-later',
                     'ordinary-one', 'ordinary-five', 'ring-five',
                     'half-minus', 'half', 'half-plus', 'max-one', 'max-two',
                     'max-four', 'max-immediate', 'max-later', 'half-final-success',
                     'max-no-callback', 'max-throw-first', 'max-throw-later')
OWNERSHIP_SCENARIOS = ('move-occupied', 'move-destination-zero', 'move-source-zero',
                       'destroy-zero', 'destroy-ordinary', 'connect-zero-destroy',
                       'self-move', 'self-move-zero', 'move-construction',
                       'move-construction-zero', 'assign-empty', 'assign-moved-from',
                       'assign-from-empty', 'detach', 'detach-zero',
                       'shutdown-failure-move', 'shutdown-failure-destroy')
REAL_SCENARIOS = ('invalid-zero', 'invalid-negative', 'one-exhausted',
                  'five-exhausted', 'one-immediate', 'five-immediate',
                  'five-final-success', 'five-final-detach', 'later-socket-error',
                  'callback-exception', 'fd-zero-failure', 'close-error',
                  'five-exhausted-no-callback')
SCENARIOS = ('invalid-zero', 'invalid-negative', 'one-socket-error',
             'five-socket-error', 'one-immediate', 'five-immediate',
             'one-exhausted', 'five-exhausted', 'five-final-success',
             'five-exhausted-no-callback')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=SOURCE)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--ownership', action='store_true',
                       help='Exercise actual move/destructor/detach ownership on owned kernel sockets.')
    modes.add_argument('--real-fds', action='store_true',
                        help='Use owned kernel sockets; connect stays fake and never enters the kernel.')
    modes.add_argument('--backoff', action='store_true',
                       help='Strict wait-range oracle; intercept only actual-source sleep arguments.')
    parser.add_argument('--standard', choices=['c++17', 'gnu++20'], default='c++17')
    parser.add_argument('--sanitize-shift', action='store_true',
                        help='Focused actual-source shift instrumentation, not a full app sanitizer gate.')
    args = parser.parse_args()
    if (args.standard != 'c++17' or args.sanitize_shift) and not args.backoff:
        parser.error('alternate standard/shift instrumentation is confined to --backoff')
    real_fds = args.real_fds or args.ownership
    out = args.evidence.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / 'inputs'
    (inputs / 'mlx/distributed').mkdir(parents=True)
    copies = [(args.source, inputs / 'utils.cpp'),
              (SOURCE.with_suffix('.h'), inputs / 'mlx/distributed/utils.h'),
              (ROOT / ('scripts/fixtures/tcp-connect-backoff.cpp' if args.backoff else
                       'scripts/fixtures/tcp-socket-ownership.cpp' if args.ownership else
                       'scripts/fixtures/tcp-connect-real-fds.cpp' if real_fds else
                       'scripts/fixtures/tcp-connect.cpp'), inputs / 'fixture.cpp'),
              (ROOT / 'scripts/fixtures/tcp-connect-syscalls.h', inputs / 'syscalls.h'),
              (Path(__file__), inputs / 'runner.py')]
    if args.backoff:
        copies.append((ROOT / 'scripts/fixtures/tcp-connect-backoff-sleep.h', inputs / 'backoff-sleep.h'))
    for original, copy in copies:
        copy.write_bytes(original.read_bytes())
    records = []
    settings = Settings(reserve_bytes=8 * 2**30)

    def run(name, command, env=None):
        done, ready = threading.Event(), threading.Event()
        samples, state = [], {'process': None, 'reason': None, 'error': None}

        def guard():
            low = 0
            try:
                while True:
                    sample = system()
                    low = low + 1 if sample['availableBytes'] < settings.reserve_bytes else 0
                    reason = stop_reason(settings, sample, low)
                    samples.append(dict(utc=utc(), phase='guard', **sample, stopReason=reason))
                    ready.set()
                    if reason:
                        state['reason'] = reason
                        if state['process'] is not None and state['process'].poll() is None:
                            os.killpg(state['process'].pid, signal.SIGTERM)
                    if done.wait(.25):
                        return
            except BaseException as error:
                state['error'] = repr(error)
                ready.set()
                if state['process'] is not None and state['process'].poll() is None:
                    os.killpg(state['process'].pid, signal.SIGTERM)

        thread = threading.Thread(target=guard)
        thread.start()
        ready.wait()
        process = None
        command = ['nice', '-n', '20', *map(str, command)]
        try:
            if state['reason'] or state['error']:
                raise RuntimeError(state)
            with (out / (name + '.stdout')).open('x') as stdout, (out / (name + '.stderr')).open('x') as stderr:
                process = subprocess.Popen(command, stdout=stdout, stderr=stderr,
                                           env=env, cwd=out, stdin=subprocess.DEVNULL,
                                           start_new_session=True)
                state['process'] = process
                code = process.wait()
            samples.append(dict(utc=utc(), phase='after-child-wait-before-guard-join', **system()))
        finally:
            if process is not None and process.poll() is None:
                process.wait()
            done.set()
            thread.join()
        record = dict(name=name, command=command, exitCode=code, pid=process.pid,
                      childWaited=True, guardJoined=not thread.is_alive(),
                      prelaunchSampleBeforePopen=True, memorySamples=samples,
                      stopReason=state['reason'], guardError=state['error'])
        records.append(record)
        (out / (name + '.json')).write_text(json.dumps(record, indent=2) + '\n')
        if state['reason'] or state['error']:
            raise RuntimeError(state)
        return code

    clang = Path('/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++')
    sdk = Path('/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.0.sdk')
    common = [clang, '-std=' + args.standard, '-target', 'arm64-apple-macos14.0', '-isysroot', sdk,
              '-O0', '-g', '-Wall', '-Wextra', '-Wpedantic', '-Wconditional-uninitialized',
              '-fno-omit-frame-pointer', '-I' + str(inputs)]
    if args.sanitize_shift:
        common += ['-fsanitize=shift', '-fno-sanitize-recover=shift']
    if run('compiler-version', [clang, '--version']):
        return 2
    source_extra = ['-DQA_TCP_REAL_FDS'] if real_fds else []
    results = {}
    for variant, extra in [('natural', []), ('zero', ['-ftrivial-auto-var-init=zero']),
                           ('pattern', ['-ftrivial-auto-var-init=pattern'])]:
        folder = out / variant
        folder.mkdir()
        source_object, fixture_object, binary = [folder / n for n in ('utils.o', 'fixture.o', 'regression')]
        tasks = [('source', [*common, *extra, *source_extra, '-include', inputs / ('backoff-sleep.h' if args.backoff else 'syscalls.h'), '-c', inputs / 'utils.cpp', '-o', source_object]),
                 ('fixture', [*common, *extra, '-Werror', '-c', inputs / 'fixture.cpp', '-o', fixture_object]),
                 ('link', [*common, *extra, source_object, fixture_object, '-o', binary])]
        for name, command in tasks:
            if run(variant + '-' + name, command):
                return 2
        if run(variant + '-undefined-symbols', ['/usr/bin/nm', '-u', binary]):
            return 2
        undefined = (out / (variant + '-undefined-symbols.stdout')).read_text()
        forbidden = 'connect' if real_fds else 'socket|connect|close|shutdown'
        if re.search(r'\b_(' + forbidden + r')(?:\$\S+)?\s*$', undefined, re.M):
            raise RuntimeError('syscall isolation failed: ' + undefined)
        if run(variant + '-source-symbols', ['/usr/bin/nm', '-u', source_object]):
            return 2
        symbols = (out / (variant + '-source-symbols.stdout')).read_text()
        for symbol in ('socket', 'connect', 'shutdown', 'close'):
            if not re.search(r'\b_qa_tcp_' + symbol + r'\s*$', symbols, re.M):
                raise RuntimeError('missing isolated source symbol: ' + symbol)
            if re.search(r'\b_' + symbol + r'(?:\$\S+)?\s*$', symbols, re.M):
                raise RuntimeError('unisolated source symbol: ' + symbol)
        if args.backoff:
            if not re.search(r'\b_qa_tcp_intercept_sleep\s*$', symbols, re.M):
                raise RuntimeError('missing test-only actual-source sleep interception')
        if real_fds:
            if not re.search(r'\b_qa_tcp_before_sleep\s*$', symbols, re.M):
                raise RuntimeError('missing actual backoff observation')
            if run(variant + '-fixture-symbols', ['/usr/bin/nm', '-u', fixture_object]):
                return 2
            symbols = (out / (variant + '-fixture-symbols.stdout')).read_text()
            if re.search(r'\b_(connect|listen|send)(?:\$\S+)?\s*$', symbols, re.M):
                raise RuntimeError('fixture may enter network: ' + symbols)
        if args.backoff:
            if run(variant + '-fixture-symbols', ['/usr/bin/nm', '-u', fixture_object]):
                return 2
            fixture_symbols = (out / (variant + '-fixture-symbols.stdout')).read_text()
            if re.search(r'\b_(socket|connect|close|shutdown|listen|send)(?:\$\S+)?\s*$', fixture_symbols, re.M):
                raise RuntimeError('backoff fixture may enter kernel networking: ' + fixture_symbols)
        rows = []
        scenarios = (BACKOFF_SCENARIOS if args.backoff else OWNERSHIP_SCENARIOS if args.ownership else
                     REAL_SCENARIOS if real_fds else SCENARIOS)
        for scenario in scenarios:
            name = variant + '-' + scenario
            case_env = None
            if args.sanitize_shift:
                case_env = dict(os.environ, UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=0')
            code = run(name, [binary, scenario], env=case_env)
            raw = (out / (name + '.stdout')).read_text()
            # A natural uninitialized baseline may crash or emit no valid JSON.
            # Preserve its exact exit/stdout/stderr; it never passes the oracle.
            try:
                observed = json.loads(raw)
            except json.JSONDecodeError:
                observed = None
            rows.append(dict(scenario=scenario, exitCode=code, observed=observed,
                             passed=code == 0 and observed is not None and observed.get('passed') is True))
        results[variant] = dict(binarySHA256=sha(binary), sourceObjectSHA256=sha(source_object),
                                fixtureObjectSHA256=sha(fixture_object), scenarios=rows)
    images = sorted({image for v in results.values() for r in v['scenarios']
                     if r['observed'] for image in r['observed'].get('loadedImages', [])})
    result = dict(utc=utc(), passed=all(r['passed'] for v in results.values() for r in v['scenarios']),
                  variants=results, inputBindings=[dict(original=str(a.resolve()), copy=str(b), sha256=sha(b)) for a, b in copies],
                  compilerPath=str(clang), compilerSHA256=sha(clang), sdkPath=str(sdk),
                  runtimeBindings=[dict(path=p, sha256=sha(p) if Path(p).is_file() else None,
                                        disposition='standalone file' if Path(p).is_file() else 'dyld shared-cache image; no standalone file hash')
                                   for p in images],
                  allChildrenWaited=all(r['childWaited'] for r in records),
                  allGuardsJoined=all(r['guardJoined'] for r in records),
                  serial=True, jobs=1, nice=20, networkSyscallsIsolated=True, realKernelDescriptors=real_fds,
                  sourceSyscallsIsolated=True, kernelConnectInvocations=0,
                  languageStandard=args.standard, focusedShiftSanitizer=args.sanitize_shift,
                  sleepInterception=args.backoff,
                  limits=['Standalone boundary regression; no full app, ring, sanitizer-gate or Release acceptance.',
                          'Natural baseline indeterminate reads have no required value or crash outcome.'])
    (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=result['passed'], scenarios=3 * len(scenarios), evidence=str(out))))
    return 0 if result['passed'] else 42


if __name__ == '__main__':
    raise SystemExit(main())
