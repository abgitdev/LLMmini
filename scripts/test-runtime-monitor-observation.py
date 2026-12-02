#!/usr/bin/env python3
"""Exercise callback retention in the production wait, with a lifetime witness."""
from pathlib import Path
import argparse, json, os, subprocess, tempfile

parser = argparse.ArgumentParser()
parser.add_argument('--evidence', type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
source = (root / 'LLMini/Services/RuntimeCoordinator.swift').read_text()
source = source[:source.index('@MainActor\nprivate final class RunCancellationRelay')]
needle = '[weak self] in\n            Task { @MainActor [weak self] in self?.signal() }'
assert source.count(needle) == 1
# This capture observes the lifetime of the actual registrar-owned closure;
# weak wakeup references alone cannot expose retained registration allocations.
source = source.replace(needle, '[weak self, witness = RegistrationWitness()] in\n            withExtendedLifetime(witness) {}\n            Task { @MainActor [weak self] in self?.signal() }')
source += r'''
final class RegistrationWitness: @unchecked Sendable {
    private static let lock = NSLock()
    private static var count = 0
    init() { Self.lock.withLock { Self.count += 1 } }
    deinit { Self.lock.withLock { Self.count -= 1 } }
    static var live: Int { lock.withLock { count } }
}
@MainActor @Observable final class Probe { var value = 0 }
@main enum ObservationLifetimeRegression {
    @MainActor static func exercise(mode: String) async -> [String: Int] {
        let probe = Probe()
        for _ in 0..<1000 {
            let wakeup = RuntimeMonitorWakeup { _ = probe.value }
            if mode == "pastDeadline" { await wakeup.wait(until: .distantPast) }
            if mode == "timer" { await wakeup.wait(until: Date().addingTimeInterval(0.0001)) }
            if mode == "cancelled" {
                let task = Task { await wakeup.wait(until: Date().addingTimeInterval(60)) }
                task.cancel()
                await task.value
            }
        }
        let before = RegistrationWitness.live
        probe.value += 1
        await Task.yield()
        return ["beforeModelChange": before, "afterModelChange": RegistrationWitness.live]
    }
    static func main() async {
        var result: [String: [String: Int]] = [:]
        for mode in ["pastDeadline", "timer", "cancelled", "neverWaited"] {
            result[mode] = await exercise(mode: mode)
        }
        let data = try! JSONSerialization.data(withJSONObject: result, options: [.sortedKeys])
        print(String(decoding: data, as: UTF8.self))
        if result.values.contains(where: { $0["beforeModelChange"] != 0 }) { exit(1) }
    }
}
'''
args.evidence.mkdir(parents=True, exist_ok=False)
(args.evidence / 'instrumented.swift').write_text(source)
with tempfile.TemporaryDirectory(prefix='llmini-observation-') as tmp:
    folder = Path(tmp)
    binary = folder / 'observation-regression'
    command = ['nice', '-n', '20', 'xcrun', 'swiftc', '-swift-version', '5', '-parse-as-library', str(args.evidence.resolve() / 'instrumented.swift'), '-o', str(binary)]
    build = subprocess.run(command, capture_output=True, text=True)
    (args.evidence / 'build.log').write_text(build.stdout + build.stderr)
    if build.returncode: raise SystemExit(build.returncode)
    environment = os.environ.copy()
    environment.update(HOME=str(folder), CFFIXED_USER_HOME=str(folder), TMPDIR=str(folder) + '/')
    result = subprocess.run(['nice', '-n', '20', str(binary)], env=environment, capture_output=True, text=True)
    (args.evidence / 'run.log').write_text(result.stdout + result.stderr)
    (args.evidence / 'result.json').write_text(json.dumps({'exitCode': result.returncode, 'output': json.loads(result.stdout)}, indent=2) + '\n')
    print(result.stdout, end='')
    raise SystemExit(result.returncode)
