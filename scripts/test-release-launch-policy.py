#!/usr/bin/env python3
"""Compile the actual launch policy without XCTest and exercise Release flags."""

import os
from pathlib import Path
import subprocess
import tempfile


def main():
    repository = Path(__file__).resolve().parents[1]
    source = (repository / "LLMini/App/LLMiniApp.swift").read_text()
    policy = source.split("enum AppLaunchPolicy {", 1)[1].split("\nstruct AppStartupFailure:", 1)[0]
    store_source = (repository / "LLMini/Models/Store.swift").read_text()
    namespace = store_source.split("enum LocalChatStore {", 1)[1].split("    static let fileName", 1)[0]
    evidence = repository / ".local/verification"
    evidence.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="release-launch-policy-", dir=evidence) as temporary:
        directory = Path(temporary)
        swift = directory / "main.swift"
        binary = directory / "policy"
        swift.write_text("import Foundation\nenum LocalChatStore {" + namespace + "}\nenum AppLaunchPolicy {" + policy + """
#if DEBUG || LLMINI_RELEASE_ACCEPTANCE
let expectedNamespace = "io.github.abgitdev.llmmini.dev"
#else
let expectedNamespace = "io.github.abgitdev.llmmini"
#endif
for identifier: String? in [nil, "", ".", "..", "../production"] {
    precondition(LocalChatStore.storageNamespace(bundleIdentifier: identifier) == expectedNamespace)
}
precondition(LocalChatStore.storageNamespace(bundleIdentifier: "io.github.abgitdev.llmmini") == "io.github.abgitdev.llmmini")
let isolated = AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment)
let expected = CommandLine.arguments.contains("--expect-isolated")
precondition(isolated == expected, "Unexpected Release launch isolation")
print("Release launch isolation matched expectation: \(expected)")
""")
        compiler = ["xcrun", "swiftc", "-O", "-module-cache-path", str(directory / "modules")]
        subprocess.run(compiler + [str(swift), "-o", str(binary)], check=True)
        for flags in [{}, {"LLMINI_TEST_HOST": "1"}, {
            "LLMINI_TEST_HOST": "1", "XCTestConfigurationFilePath": "/tmp/fixture",
            "XCTestBundlePath": "/tmp/fixture", "XCTestSessionIdentifier": "fixture",
            "XCInjectBundle": "/tmp/fixture",
        }]:
            environment = {key: value for key, value in os.environ.items()
                           if not key.startswith(("XCTest", "LLMINI_TEST_")) and key != "XCInjectBundle"}
            subprocess.run([str(binary)], env={**environment, **flags}, check=True)
        subprocess.run(compiler + ["-D", "LLMINI_RELEASE_ACCEPTANCE",
                        str(swift), "-o", str(binary)], check=True)
        subprocess.run([str(binary)], env=environment, check=True)
        subprocess.run([str(binary), "--expect-isolated"],
                       env={**environment, "LLMINI_TEST_HOST": "1"}, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
