#!/usr/bin/env python3
"""One explicit, bounded physical envelope measurement; not app acceptance.

The source worker is preserved verbatim beside its instrumented copy. Added
callbacks only observe counters. No shell/tool executor exists in the worker or
this harness: the only tool result is a read of a named, generated fixture file.
"""
import argparse
import ctypes
import dataclasses
import datetime
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import textwrap
import threading
import time

GIB = 1024 ** 3


def worker_sandbox_profile(account_home, models_root):
    # JSON quoting also escapes backslashes and quotes in sandbox string literals.
    quoted = lambda path: json.dumps(str(path))
    return '''(version 1)
(allow default)
(deny network*)
(deny user-preference-read)
(deny user-preference-write)
(deny mach-lookup (global-name "com.apple.cfprefsd.agent") (local-name "com.apple.cfprefsd.agent")
 (global-name "com.apple.cfprefsd.daemon") (local-name "com.apple.cfprefsd.daemon"))
''' + f'''(deny file-read* file-write* (subpath {quoted(account_home / 'Library/Preferences')}))
(deny file-write* (subpath {quoted(account_home / 'Library')}))
(deny file-write* (subpath {quoted(models_root)}))
'''


@dataclasses.dataclass(frozen=True)
class Settings:
    reserve_bytes: int = 3435973836
    low_samples: int = 3
    critical_pressure: int = 4
    duration_seconds: int = 3600
    load_seconds: int = 900
    generation_seconds: int = 1800
    context_tokens: int = 32768
    checkpoint_context_tokens: list[int] = dataclasses.field(default_factory=lambda: [8192, 32768])
    pressure_window_seconds: int = 60
    thrashing_pressure: int = 2
    swap_window_seconds: int = 60
    thrashing_swap_bytes: int = 2 * GIB
    decode_floor_tokens_per_second: float = 1.0
    decode_minimum_tokens: int = 32
    expected_mlx: str = '0.32.2'
    expected_mlx_lm: str = '0.31.3'


def stop_reason(settings, sample, consecutive_low):
    if sample['pressure'] >= settings.critical_pressure: return 'critical_pressure'
    if consecutive_low >= settings.low_samples: return 'available_below_reserve'
    return None


def thrashing_detected(settings, pressure_seconds, swap_growth, minimum_decode):
    # Slow computation alone is not evidence of paging. Require sustained
    # memory pressure together with paging growth or a slow completed decode.
    return pressure_seconds >= settings.pressure_window_seconds and (
        swap_growth >= settings.thrashing_swap_bytes or
        minimum_decode is not None and minimum_decode < settings.decode_floor_tokens_per_second)


def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write(out, name, value):
    with (out / name).open('x') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def package_manifest(package):
    result = []
    for path in sorted(package.rglob('*')):
        if path.is_file():
            stat = path.stat()
            result.append({'path': str(path.relative_to(package)), 'size': stat.st_size,
                'device': stat.st_dev, 'inode': stat.st_ino, 'mtime_ns': stat.st_mtime_ns,
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest() if stat.st_size < 16 * 1024**2 else None})
    return result


def system():
    vm = subprocess.check_output(['/usr/bin/vm_stat'], text=True)
    page = int(re.search(r'page size of (\d+)', vm).group(1))
    pages = {k: int(v) for k, v in re.findall(r'^([^:\n]+):\s+(\d+)\.', vm, re.M)}
    raw = subprocess.check_output(['/usr/sbin/sysctl', 'hw.memsize', 'kern.memorystatus_vm_pressure_level', 'vm.swapusage'], text=True)
    physical = int(re.search(r'hw.memsize: (\d+)', raw).group(1))
    pressure = int(re.search(r'kern.memorystatus_vm_pressure_level: (\d+)', raw).group(1))
    swap = int(float(re.search(r'used = ([\d.]+)M', raw).group(1)) * 1024**2)
    # Match SystemMemoryMetrics.activityMonitorUsedPageCount, including the
    # speculative pages already represented in both free and file-backed counts.
    available = min(physical, (max(0, pages['Pages free'] - pages['Pages speculative']) + pages['File-backed pages']) * page)
    return dict(pageBytes=page, pages=pages, pressure=pressure, swapUsedBytes=swap,
        physicalBytes=physical, availableBytes=available, usedBytes=physical-available, rawSysctl=raw)


def rusage_reader():
    header = Path('/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/include/sys/resource.h').read_text()
    body = re.search(r'struct rusage_info_v4 \{(.*?)\n\};', header, re.S).group(1)
    names = re.findall(r'uint64_t\s+(\w+);', body)
    class RUsage(ctypes.Structure):
        _fields_ = [('ri_uuid', ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in names]
    lib = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
    lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.proc_pid_rusage.restype = ctypes.c_int
    def read(pid):
        value = RUsage()
        if lib.proc_pid_rusage(pid, 4, ctypes.byref(value)):
            raise OSError(ctypes.get_errno(), 'proc_pid_rusage')
        return {n: getattr(value, n) for n in names}
    return read, ctypes.sizeof(RUsage)


def source_worker(root):
    source = (root / 'LLMini/Services/ExternalMLXEngine.swift').read_text()
    original = textwrap.dedent(source.split('static let workerProgram = #"""\n', 1)[1].split('\n        """#', 1)[0])
    source = (root / 'LLMini/Services/ExternalAgentProtocol.swift').read_text()
    codec = textwrap.dedent(source.split('static let codecProgram = #"""\n', 1)[1].split('\n        """#', 1)[0])
    original = original.replace('# CODEC_REGISTRY', codec)
    counters = '''    if threading.current_thread() is threading.main_thread():
        mx = sys.modules.get('mlx.core')
        if mx is not None and (fields.get('event') != 'token' or fields.get('sequence', 0) % 32 == 0):
            fields['probe_mlx'] = {'activeBytes': mx.get_active_memory(), 'peakBytes': mx.get_peak_memory(), 'cacheBytes': mx.get_cache_memory()}
'''
    instrumented = original.replace('def reply(**fields):\n', 'def reply(**fields):\n' + counters, 1)
    target = '    def prefill_progress(processed, _total):\n        nonlocal prefill_pool_cleared\n'
    replacement = target + '''        if processed == _total:
            reply(id=request['id'], event='probe_prefill_complete', prompt_tokens=prefill_offset + processed)
'''
    if target not in instrumented: raise ValueError('prefill instrumentation source changed')
    instrumented = instrumented.replace(target, replacement, 1)
    compile(instrumented, 'instrumented-worker', 'exec')
    return original, instrumented


def freeze_agent_prompt(snapshot, out):
    records = json.loads(snapshot.read_text())
    state = next(r['ZRUNTIMESTATEDATA'] for r in records if r.get('ZRUNTIMESTATEDATA', {}).get('handoffContextStorage'))
    old_path = state['workspaceRootPathStorage']
    project = out / 'project'
    project.mkdir()
    for n in range(1, 5):
        (project / f'probe-{n}.txt').write_text(f'K2_ENVELOPE_{n}_' + os.urandom(12).hex() + '\n')
    system_prompt = state['handoffContextStorage']['system'].replace(old_path, str(project))
    old_map = state['agentFolderContextStorage']['promptBlock']
    new_map = '\n\n# Agent repository map\n' + '\n'.join(f'probe-{n}.txt' for n in range(1, 5))
    new_map += '\n\nOnly task-relevant files are sampled below. Use list_files/read_file for exact current contents; never infer omitted files.'
    if old_map not in system_prompt: raise ValueError('production folder prompt no longer matches snapshot')
    system_prompt = system_prompt.replace(old_map, new_map)
    tools = json.loads(state['toolCapabilityManifestStorage']['modelVisibleSchemaJSON'])
    write(out, 'production-prompt-binding.json', {'snapshot': str(snapshot),
        'snapshotSHA256': hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        'sourceRun': state['id'], 'sourceModel': state['toolCapabilityManifestStorage']['modelRuntime'],
        'originalSystem': state['handoffContextStorage']['system'], 'system': system_prompt, 'tools': tools,
        'changes': ['isolated project path', 'repository map lists four generated fixtures without their contents'],
        'notAppAcceptance': True})
    return system_prompt, tools, project


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--python', type=Path, required=True)
    parser.add_argument('--agent-snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--run', action='store_true', help='Without this flag validate and report the prepared source only.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    settings = Settings(**json.loads(args.settings.read_text()))
    if not (2048 <= settings.context_tokens <= 32768 and settings.reserve_bytes > 0 and settings.low_samples >= 3
            and settings.checkpoint_context_tokens == sorted(set(settings.checkpoint_context_tokens))
            and settings.checkpoint_context_tokens[-1:] == [settings.context_tokens]
            and all(2048 <= count <= settings.context_tokens for count in settings.checkpoint_context_tokens)):
        raise ValueError('invalid explicit measurement settings')
    original, instrumented = source_worker(root)
    snapshot = json.loads(args.agent_snapshot.read_text())
    source_state = next(r['ZRUNTIMESTATEDATA'] for r in snapshot if r.get('ZRUNTIMESTATEDATA', {}).get('handoffContextStorage'))
    if source_state['agentFolderContextStorage']['promptBlock'] not in source_state['handoffContextStorage']['system']:
        raise ValueError('production prompt snapshot changed')
    config = json.loads((args.package / 'config.json').read_text())
    template_digest = hashlib.sha256((args.package / 'chat_template.jinja').read_bytes()).hexdigest()
    if not args.python.is_file() or not config.get('model_file'): raise ValueError('expected explicit custom K2 package and interpreter')
    if not args.run:
        print(json.dumps({'prepared': True, 'settings': dataclasses.asdict(settings),
            'package': str(args.package), 'templateSHA256': template_digest,
            'continuations': 'Four declared controlled typed read/result stimuli, separate from physical A-G.',
            'workerSHA256': hashlib.sha256(original.encode()).hexdigest(), 'instrumentedSHA256': hashlib.sha256(instrumented.encode()).hexdigest()}))
        return
    out = args.output.resolve()
    if not out.is_relative_to(root / '.local'): raise ValueError('evidence outside repository .local directory')
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    baseline, before = system(), package_manifest(args.package)
    usage, rusage_size = rusage_reader()
    write(out, 'preflight.json', {'recordedUTC': utc(), 'system': baseline, 'settings': dataclasses.asdict(settings),
        'package': str(args.package), 'manifest': before, 'python': str(args.python),
        'templateSHA256': template_digest,
        'continuationStimulus': 'Four controlled typed read_file/result pairs. Actual fixture reads; model outputs retained, no A-G claim.',
        'sourceHead': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        'sourceDiff': subprocess.check_output(['git', 'diff', '--', 'LLMini/Services/ExternalMLXEngine.swift', 'LLMini/Services/ExternalAgentProtocol.swift'], cwd=root, text=True),
        'workerSHA256': hashlib.sha256(original.encode()).hexdigest(), 'sdkRusageSize': rusage_size,
        'thrashingRule': 'Report suspected memory thrashing only if pressure >= threshold continuously for its window AND either swap grows by threshold in its window OR a completed decode with minimum tokens is below floor. Slow decode alone is not paging evidence. No swap-growth abort.',
        'stopRule': 'Critical pressure, available below reserve for consecutive samples, global/phase time caps, monitor failure. No output-name conditions.'})
    # Always retain numbers before any preflight decision, including failure.
    processes = subprocess.check_output(['/bin/ps', '-axo', 'pid=,comm='], text=True)
    (out / 'preflight-processes.txt').write_text(processes)
    conflict = any(Path(line.split(maxsplit=1)[1]).name in ('xcodebuild', 'swift-frontend', 'swiftc')
        for line in processes.splitlines() if len(line.split(maxsplit=1)) == 2)
    refused = 'compiler_active' if conflict else 'critical_pressure' if baseline['pressure'] >= settings.critical_pressure else 'available_below_reserve' if baseline['availableBytes'] < settings.reserve_bytes else None
    write(out, 'preflight-decision.json', {'permitted': refused is None, 'reason': refused, 'workerStarted': False})
    if refused: raise SystemExit(refused)
    system_prompt, tools, project = freeze_agent_prompt(args.agent_snapshot, out)
    (out / 'worker-original.py').write_text(original)
    (out / 'worker-instrumented.py').write_text(instrumented)
    home = out / 'home'; home.mkdir()
    temporary = home / 'tmp'; temporary.mkdir()
    env = {'HOME': str(home), 'PATH': '/usr/bin:/bin:/usr/sbin:/sbin', 'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONUNBUFFERED': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'HF_HOME': str(home / '.cache/huggingface'), 'TOKENIZERS_PARALLELISM': 'false', 'TMPDIR': str(temporary),
        'CFFIXED_USER_HOME': str(home)}
    describe_source = (root / 'LLMini/Services/ExternalMLXEngine.swift').read_text()
    describe = textwrap.dedent(describe_source.split('static let describeProgram = """\n', 1)[1].split('\n        """', 1)[0])
    runtime_before = json.loads(subprocess.check_output([str(args.python), '-c', describe], text=True, env=env))
    write(out, 'engine-before.json', runtime_before)
    if runtime_before['mlx'] != settings.expected_mlx or runtime_before['mlx_lm'] != settings.expected_mlx_lm:
        raise RuntimeError('prepared_engine_version_changed_before_worker')
    profile = worker_sandbox_profile(Path.home(), args.package.resolve().parent)
    (out / 'worker.sb').write_text(profile)
    stderr = (out / 'stderr.log').open('x')
    proc = subprocess.Popen(['/usr/bin/sandbox-exec', '-f', str(out / 'worker.sb'), str(args.python), '-c', instrumented], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=stderr, text=True, bufsize=1, env=env, cwd=out)
    write(out, 'process.json', {'pid': proc.pid, 'parent': os.getpid(), 'startedUTC': utc()})
    responses, done, abort, samples = queue.Queue(), threading.Event(), [], []
    phase = 'startup'
    protocol, sample_log, request_log = [(out / name).open('x') for name in ['protocol.jsonl', 'samples.jsonl', 'requests.jsonl']]
    send_lock = threading.Lock()

    def send(request):
        with send_lock:
            request_log.write(json.dumps({'elapsed': time.monotonic()-started, 'request': request}) + '\n'); request_log.flush()
            proc.stdin.write(json.dumps(request) + '\n'); proc.stdin.flush()

    def reader():
        for line in proc.stdout:
            protocol.write(line); protocol.flush()
            try: responses.put(json.loads(line))
            except Exception as error: responses.put({'error': 'invalid_worker_reply', 'detail': repr(error)})
        responses.put({'error': 'worker_exited', 'returncode': proc.poll()})

    def monitor():
        low, next_system = 0, 0
        try:
            while not done.is_set() and proc.poll() is None:
                now = time.monotonic()
                sample = {'elapsed': now-started, 'phase': phase, 'process': usage(proc.pid)}
                if now >= next_system:
                    sample['system'] = current = system(); next_system = now + 1
                    low = low + 1 if current['availableBytes'] < settings.reserve_bytes else 0
                    sample['consecutiveLowSamples'] = low
                    reason = stop_reason(settings, current, low)
                    if now-started > settings.duration_seconds: reason = 'global_time_cap'
                    if reason and not abort:
                        abort.append({'reason': reason, 'sample': sample}); proc.terminate()
                samples.append(sample); sample_log.write(json.dumps(sample) + '\n'); sample_log.flush()
                done.wait(0.25)
        except Exception as error:
            if proc.poll() is None:
                abort.append({'reason': 'monitor_error', 'detail': repr(error)}); proc.terminate()

    rt, mt = threading.Thread(target=reader), threading.Thread(target=monitor)
    rt.start(); mt.start()
    prefill_points, generations = [], []

    def await_reply(identifier, timeout):
        deadline = min(started + settings.duration_seconds, time.monotonic() + timeout)
        text = ''
        while time.monotonic() < deadline:
            try: reply = responses.get(timeout=1)
            except queue.Empty:
                if abort: raise RuntimeError(abort[0]['reason'])
                continue
            if reply.get('error') in ('worker_exited', 'invalid_worker_reply'): raise RuntimeError(str(reply))
            if identifier is None and reply.get('event') == 'ready': return reply, text
            if reply.get('id') != identifier: continue
            if reply.get('event') == 'probe_prefill_complete':
                point = {'phase': phase, 'elapsed': time.monotonic()-started, 'reply': reply, 'process': usage(proc.pid)}
                prefill_points.append(point); print(json.dumps(point), flush=True); continue
            if reply.get('event') == 'token': text += reply.get('text', ''); continue
            if not reply.get('ok'): raise RuntimeError(str(reply))
            print(json.dumps({'phase': phase, 'reply': reply}), flush=True)
            return reply, text
        raise TimeoutError(identifier)

    messages = [{'role': 'system', 'content': system_prompt}]
    def wire():
        return {'version': 2, 'dialect': 'ifm-json-v1', 'messages': messages, 'tools': tools,
            'template': {'reasoning_effort': 'low', 'tool_call_format': 'json', 'tool_presentation_format': 'json'}}

    def generation(identifier, maximum=768, context_limit=None):
        nonlocal phase
        phase = identifier
        request = {'id': identifier, 'op': 'generate', 'max_tokens': maximum, 'context_limit': context_limit or settings.context_tokens,
            'sampling': {'temperature': 0, 'seed': 241}, 'prompt': wire()}
        send(request)
        reply, raw = await_reply(identifier, settings.generation_seconds)
        value = {'id': identifier, 'result': reply, 'text': raw, 'process': usage(proc.pid), 'elapsed': time.monotonic()-started}
        write(out, identifier + '.json', value); generations.append(value)
        return reply, raw

    result = {'completed': False, 'inAppAcceptance': False, 'settings': dataclasses.asdict(settings),
        'completedContextCheckpoints': [], 'largestCompletedContext': None,
        'continuationStimulus': 'Four controlled typed read_file/result pairs with actual generated fixture contents. Responses are measured and retained, not used as permission or accepted as A-G. This isolates memory demand from model protocol compliance.'}
    try:
        await_reply(None, 120)
        phase = 'load'; send({'id': 'load', 'op': 'load', 'path': str(args.package), 'allow_custom_code': True})
        result['load'], _ = await_reply('load', settings.load_seconds)
        result['afterLoadProcess'] = usage(proc.pid)
        messages.append({'role': 'user', 'content': 'Read probe-1.txt through probe-4.txt one at a time using read_file. Quote each actual marker after receiving its result. Do not change files or run commands.'})
        generation('real-agent-initial-prefill', 384)
        # Controlled continuation stimuli are declared before the run. They are
        # memory inputs, never fabricated physical Agent acceptance. The model's
        # raw initial answer is retained independently; even a protocol refusal
        # must not masquerade as a memory failure or force another load attempt.
        for n in range(1, 5):
            name = f'probe-{n}.txt'
            call = {'name': 'read_file', 'arguments': {'path': name, 'start_line': 1, 'line_count': 1}}
            content = (project / name).read_text()
            call_id = f'probe_read_{n}'
            messages.extend([{'role': 'assistant', 'content': '', 'reasoning_content': '',
                'tool_calls': [{'id': call_id, 'type': 'function', 'function': call}]},
                {'role': 'tool', 'tool_call_id': call_id, 'content': '1 | ' + content}])
            generation(f'tool-result-continuation-{n}', 384)
        # Reach both contexts in the same loaded worker. Each successful point
        # is written immediately and remains valid if a later point is stopped.
        instruction = 'Synthetic context measurement. Continue listing integers from 1 through 10000, one per line. No tools.\nCatalogue:'
        messages.append({'role': 'user', 'content': instruction})
        padding = 0
        for declared_context in settings.checkpoint_context_tokens:
            phase = f'context-{declared_context}-count'
            target = declared_context - 64
            for index in range(16):
                messages[-1]['content'] = instruction + ' x' * padding
                identifier = f'context-{declared_context}-count-{index}'
                send({'id': identifier, 'op': 'count', 'prompt': wire()})
                reply, _ = await_reply(identifier, 30)
                count = reply['prompt_tokens']
                if count == target: break
                padding += target-count
                if padding < 0: raise RuntimeError('real_history_exceeds_checkpoint_context')
            if count != target: raise RuntimeError('could_not_reach_exact_checkpoint_context')
            reply, _ = generation(f'declared-context-{declared_context}', 64, context_limit=declared_context)
            reached = reply['prompt_tokens'] + reply['tokens']
            if reached != declared_context: raise RuntimeError('generation_ended_before_checkpoint_context')
            process = usage(proc.pid)
            point = {'contextTokens': declared_context, 'promptTokens': reply['prompt_tokens'],
                'generationTokens': reply['tokens'], 'elapsed': time.monotonic()-started,
                'process': process, 'mlx': reply.get('probe_mlx'), 'system': system(),
                'envelopeIncludesAllEarlierAgentAndContinuationPhases': True,
                'envelopePlusReserveBytes': process['ri_lifetime_max_phys_footprint'] + settings.reserve_bytes,
                'fitsPhysicalWithReserve': process['ri_lifetime_max_phys_footprint'] + settings.reserve_bytes <= baseline['physicalBytes'],
                'fitsPreflightHeadroomWithReserve': process['ri_lifetime_max_phys_footprint'] + settings.reserve_bytes <= baseline['availableBytes']}
            result['completedContextCheckpoints'].append(point)
            result['largestCompletedContext'] = declared_context
            write(out, f'completed-context-{declared_context}.json', point)
            print(json.dumps({'completedContextCheckpoint': point}), flush=True)
        result['declaredContextReached'] = result['largestCompletedContext']
        phase = 'unload'; send({'id': 'unload', 'op': 'unload'}); result['unload'], _ = await_reply('unload', 60)
        phase = 'shutdown'; send({'id': 'shutdown', 'op': 'shutdown'}); await_reply('shutdown', 30)
        proc.stdin.close(); proc.wait(timeout=30); result['completed'] = True
    except BaseException as error:
        result['error'] = repr(error)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=10)
        done.set(); mt.join(timeout=10); rt.join(timeout=10)
        for stream in [protocol, sample_log, request_log, stderr]: stream.close()
        result.update(returncode=proc.returncode, joined=not mt.is_alive() and not rt.is_alive(),
            elapsed=time.monotonic()-started, abort=abort, manifestUnchanged=package_manifest(args.package)==before,
            afterSystem=system(), samples=len(samples), prefillPoints=prefill_points)
        try:
            runtime_after = json.loads(subprocess.check_output([str(args.python), '-c', describe], text=True, env=env))
            write(out, 'engine-after.json', runtime_after)
            result['environmentUnchanged'] = runtime_before == runtime_after
        except Exception as error:
            result['environmentVerificationError'] = repr(error)
        if samples:
            result['processPeaks'] = {key: max(s['process'][key] for s in samples) for key in
                ['ri_resident_size', 'ri_phys_footprint', 'ri_wired_size', 'ri_lifetime_max_phys_footprint']}
            systems = [s for s in samples if 'system' in s]
            sustained_start, pressure_seconds, swap_growth = None, 0, 0
            for s in systems:
                if s['system']['pressure'] >= settings.thrashing_pressure:
                    if sustained_start is None: sustained_start = s['elapsed']
                    pressure_seconds = max(pressure_seconds, s['elapsed'] - sustained_start)
                else: sustained_start = None
                older = next((p for p in reversed(systems) if p['elapsed'] <= s['elapsed'] - settings.swap_window_seconds), None)
                if older: swap_growth = max(swap_growth, s['system']['swapUsedBytes']-older['system']['swapUsedBytes'])
            speeds = [g['result']['tokens']/g['result']['generate_seconds'] for g in generations
                if g['result'].get('tokens', 0) >= settings.decode_minimum_tokens and g['result'].get('generate_seconds', 0) > 0]
            result['thrashing'] = {'maximumSustainedPressureSeconds': pressure_seconds,
                'maximumWindowSwapGrowthBytes': swap_growth, 'minimumQualifiedDecodeTokensPerSecond': min(speeds) if speeds else None,
                'detected': thrashing_detected(settings, pressure_seconds, swap_growth, min(speeds) if speeds else None)}
            envelope = result['processPeaks']['ri_lifetime_max_phys_footprint']
            result['envelopePlusReserveBytes'] = envelope + settings.reserve_bytes
            result['fitsPhysicalWithReserve'] = envelope + settings.reserve_bytes <= baseline['physicalBytes']
            result['fitsPreflightHeadroomWithReserve'] = envelope + settings.reserve_bytes <= baseline['availableBytes']
            result['decision'] = 'incomplete_final_context_no_retry_preserve_completed_points' if not result['completed'] else (
                'fits_with_reserve_run_app_A_G' if envelope + settings.reserve_bytes <= baseline['physicalBytes'] and not result['thrashing']['detected']
                else 'not_recommended_load_anyway_and_app_A_G_required')
        for point in result['completedContextCheckpoints']:
            through = [s for s in samples if 'system' in s and s['elapsed'] <= point['elapsed']]
            pressure_start, maximum_pressure, maximum_swap = None, 0, 0
            for sample in through:
                if sample['system']['pressure'] >= settings.thrashing_pressure:
                    if pressure_start is None: pressure_start = sample['elapsed']
                    maximum_pressure = max(maximum_pressure, sample['elapsed'] - pressure_start)
                else: pressure_start = None
                older = next((p for p in reversed(through) if p['elapsed'] <= sample['elapsed'] - settings.swap_window_seconds), None)
                if older: maximum_swap = max(maximum_swap, sample['system']['swapUsedBytes'] - older['system']['swapUsedBytes'])
            speeds = [g['result']['tokens']/g['result']['generate_seconds'] for g in generations
                if g['elapsed'] <= point['elapsed'] and g['result'].get('tokens', 0) >= settings.decode_minimum_tokens
                and g['result'].get('generate_seconds', 0) > 0]
            minimum_decode = min(speeds) if speeds else None
            point['thrashingThroughThisCheckpoint'] = {
                'maximumSustainedPressureSeconds': maximum_pressure, 'maximumWindowSwapGrowthBytes': maximum_swap,
                'minimumQualifiedDecodeTokensPerSecond': minimum_decode,
                'detected': thrashing_detected(settings, maximum_pressure, maximum_swap, minimum_decode)}
        recommended = [p['contextTokens'] for p in result['completedContextCheckpoints']
            if p['fitsPhysicalWithReserve'] and not p['thrashingThroughThisCheckpoint']['detected']]
        result['recommendedCompletedContextTokens'] = max(recommended) if recommended else None
        result['calibrationLimit'] = 'Only completed checkpoints may calibrate their own context; no 8k-to-32k extrapolation. Incomplete later phases are retained as lower bounds.'
        write(out, 'result.json', result)
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__': main()
