#!/usr/bin/env python3
"""Release acceptance regressions; subprocesses and time are simulated."""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import plistlib
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


REPOSITORY = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("release", REPOSITORY / "scripts/release.py")
RELEASE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RELEASE)
TEAM = "TESTTEAM01"


def signatures(adhoc=False):
    return {name: {"teamIdentifier": "not set" if adhoc else TEAM,
                   "adHoc": adhoc, "hardenedRuntime": True,
                   "authorities": [] if adhoc else ["Apple Development: Fixture (TEST)"]}
            for name in RELEASE.BINARIES}


class Clock:
    def __init__(self):
        self.now = 0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Process:
    pid = 12345

    def __init__(self, clock=None, exits_at=None):
        self.clock, self.exits_at, self.returncode = clock, exits_at, None
        self.terminated = False

    def poll(self):
        if self.exits_at is not None and self.clock.now >= self.exits_at:
            self.returncode = 1
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def wait(self, timeout=None):
        return self.returncode


class SigningTests(unittest.TestCase):
    def test_cli_defaults_to_adhoc_without_a_team(self):
        fixtures = REPOSITORY / ".local/fixtures"
        fixtures.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="release-cli-", dir=fixtures) as temporary:
            evidence = Path(temporary) / "evidence"
            with patch("sys.argv", ["release.py", "--build", "293", "--evidence", str(evidence)]), \
                 patch.object(RELEASE, "owned_directory", return_value=evidence), \
                 patch.object(RELEASE, "build_release") as build:
                RELEASE.main()
            build.assert_called_once()
            self.assertEqual(build.call_args.args[0].signing, "adhoc")
            self.assertEqual(build.call_args.args[0].team, "")

    def test_development_and_explicit_adhoc(self):
        RELEASE.validate_signing(signatures(), {}, "development", TEAM)
        RELEASE.validate_signing(signatures(True),
            {"com.apple.security.cs.disable-library-validation": True}, "adhoc", TEAM)

    def test_every_embedded_binary_requires_owner_team_and_identity(self):
        for binary in RELEASE.BINARIES:
            for changes in ({"teamIdentifier": "OTHERTEAM"}, {"adHoc": True},
                            {"authorities": []}, {"hardenedRuntime": False}):
                candidate = signatures()
                candidate[binary].update(changes)
                with self.subTest(binary=binary, changes=changes), self.assertRaises(RuntimeError):
                    RELEASE.validate_signing(candidate, {}, "development", TEAM)

    def test_adhoc_mode_requires_all_adhoc_binaries_and_library_entitlement(self):
        entitlements = {"com.apple.security.cs.disable-library-validation": True}
        for binary in RELEASE.BINARIES:
            candidate = signatures(True)
            candidate[binary]["adHoc"] = False
            with self.subTest(binary=binary), self.assertRaises(RuntimeError):
                RELEASE.validate_signing(candidate, entitlements, "adhoc", TEAM)
        for invalid in ({}, {"com.apple.security.cs.disable-library-validation": False}):
            with self.subTest(entitlements=invalid), self.assertRaises(RuntimeError):
                RELEASE.validate_signing(signatures(True), invalid, "adhoc", TEAM)

    def test_development_must_not_disable_library_validation_or_allow_debugging(self):
        for entitlement in ("com.apple.security.cs.disable-library-validation",
                            "com.apple.security.get-task-allow"):
            with self.subTest(entitlement=entitlement), self.assertRaises(RuntimeError):
                RELEASE.validate_signing(signatures(), {entitlement: True}, "development", TEAM)

    def test_codesign_output_parses_actual_runtime_flags_and_authorities(self):
        for adhoc in (False, True):
            details = ("CodeDirectory v=20500 size=1 flags=" +
                       ("0x10002(adhoc,runtime)\nSignature=adhoc\nTeamIdentifier=not set\n" if adhoc else
                        "0x10000(runtime)\nAuthority=Apple Development: Fixture (TEST)\nTeamIdentifier=" + TEAM + "\n"))
            result = subprocess.CompletedProcess([], 0, stdout="", stderr=details)
            with self.subTest(adhoc=adhoc), patch.object(RELEASE.subprocess, "run", return_value=result):
                self.assertEqual(RELEASE.signing_details(Path("Fixture.app")),
                                 signatures(adhoc)[RELEASE.BINARIES[0]])


class ResourceBindingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.app = self.root / "Fixture.app"
        self.resources = self.app / "Contents/Resources"
        for bundled, source in RELEASE.REQUIRED_RUNTIME_RESOURCES.items():
            original = self.root / "LLMini/Resources" / source
            destination = self.resources / bundled
            original.parent.mkdir(parents=True, exist_ok=True)
            destination.parent.mkdir(parents=True, exist_ok=True)
            original.write_bytes(("exact runtime fixture: " + source).encode())
            destination.write_bytes(original.read_bytes())
        for relative in ("project.yml", "LLMini.xcodeproj/project.pbxproj",
                         "scripts/embed-source-identity.py", "THIRD_PARTY_NOTICES.md",
                         "Packages/LocalMLXLM/LICENSE", "Packages/LocalMLXLM/LLMINI_PROVENANCE.json",
                         "Packages/LocalMLXLM/Libraries/Fixture.swift",
                         "Packages/LocalMLXLM/Libraries/Fixture.metal",
                         "Packages/mlx-swift/Source/Cmlx/mlx/mlx/scheduler.h",
                         "Packages/mlx-swift/Source/Cmlx/include-framework/mlx-scheduler.h",
                         "Packages/mlx-swift/Source/Cmlx/mlx/mlx/scheduler.cpp",
                         "Packages/SwiftTerm/LLMINI_PROVENANCE.json",
                         "LLMini/Info.plist", "LLMini/InfoPlist.xcstrings",
                         "LLMini/LLMini.entitlements", "LLMini/LLMini-AdHoc.entitlements",
                         "LLMiniGitSandboxHelper/LLMiniGitSandboxHelper.entitlements",
                         "LLMini/Assets.xcassets/Contents.json",
                         "LLMini/Assets.xcassets/Fixture.imageset/fixture.png",
                         "Vendor/llama.framework/Versions/A/llama",
                         "Vendor/llama.framework/Versions/A/Headers/llama.h",
                         "Vendor/llama.framework/Versions/A/Resources/Info.plist"):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture input: " + relative)
        framework = self.root / "Vendor/llama.framework"
        (framework / "Versions/Current").symlink_to("A", target_is_directory=True)
        (framework / "Versions/B").symlink_to("A", target_is_directory=True)
        (framework / "llama").symlink_to("Versions/Current/llama")
        (framework / "Versions/A/llama").write_bytes(b"framework binary" * 20_000)
        self.root_patch = patch.object(RELEASE, "ROOT", self.root)
        self.revision_patch = patch.object(RELEASE.subprocess, "check_output", return_value="a" * 40 + "\n")
        self.root_patch.start()
        self.revision_patch.start()
        self.expected_identity = RELEASE.current_source_identity(self.root)
        self.identity_path = self.resources / "source-identity.json"
        self.identity_path.write_text(json.dumps(self.expected_identity))

    def tearDown(self):
        self.revision_patch.stop()
        self.root_patch.stop()
        self.temporary.cleanup()

    def test_exact_runtime_files_and_current_source_binding_pass(self):
        receipt = RELEASE.verify_runtime_resources(self.app)
        self.assertEqual(set(receipt), set(RELEASE.REQUIRED_RUNTIME_RESOURCES))
        self.assertEqual(RELEASE.verify_source_identity(self.app), self.expected_identity)

    def test_flattened_adapter_is_rejected_even_with_identical_bytes(self):
        original = self.resources / "ExternalAdapters/prism-hadamard/manifest.json"
        original.rename(self.resources / "manifest.json")
        with self.assertRaisesRegex(RuntimeError, "Missing or linked runtime resource"):
            RELEASE.verify_runtime_resources(self.app)

    def test_stale_and_linked_runtime_files_are_rejected(self):
        original = self.resources / "ExternalAdapters/prism-hadamard/adapter.py"
        exact = original.read_bytes()
        original.write_bytes(b"stale code")
        with self.assertRaisesRegex(RuntimeError, "Stale runtime resource"):
            RELEASE.verify_runtime_resources(self.app)
        target = original.with_name("unowned-target.py")
        target.write_bytes(exact)
        original.unlink()
        original.symlink_to(target)
        with self.assertRaisesRegex(RuntimeError, "Missing or linked runtime resource"):
            RELEASE.verify_runtime_resources(self.app)
        self.assertEqual(target.read_bytes(), exact)

    def test_missing_source_identity_is_not_accepted(self):
        self.identity_path.unlink()
        with self.assertRaisesRegex(RuntimeError, "Missing or invalid embedded source identity"):
            RELEASE.verify_source_identity(self.app)

    def test_local_sdk_and_runtime_resource_changes_invalidate_binding(self):
        for relative in ("Packages/LocalMLXLM/Libraries/Fixture.swift",
                         "Packages/LocalMLXLM/Libraries/Fixture.metal",
                         "Packages/LocalMLXLM/LLMINI_PROVENANCE.json",
                         "LLMini/Resources/ExternalAdapters/prism-hadamard/adapter.py"):
            source = self.root / relative
            previous = source.read_bytes()
            source.write_bytes(previous + b" changed")
            with self.subTest(input=relative), self.assertRaisesRegex(RuntimeError, "source identity differs"):
                RELEASE.verify_source_identity(self.app)
            source.write_bytes(previous)
        self.assertEqual(RELEASE.verify_source_identity(self.app), self.expected_identity)

    def test_native_sdk_headers_and_implementation_invalidate_binding(self):
        for relative in ("Packages/mlx-swift/Source/Cmlx/mlx/mlx/scheduler.h",
                         "Packages/mlx-swift/Source/Cmlx/include-framework/mlx-scheduler.h",
                         "Packages/mlx-swift/Source/Cmlx/mlx/mlx/scheduler.cpp"):
            source = self.root / relative
            previous = source.read_bytes()
            source.write_bytes(previous + b" changed")
            with self.subTest(input=relative), self.assertRaisesRegex(RuntimeError, "source identity differs"):
                RELEASE.verify_source_identity(self.app)
            source.write_bytes(previous)

    def test_terminal_sdk_provenance_invalidates_binding(self):
        source = self.root / "Packages/SwiftTerm/LLMINI_PROVENANCE.json"
        source.write_bytes(source.read_bytes() + b" changed")
        with self.assertRaisesRegex(RuntimeError, "source identity differs"):
            RELEASE.verify_source_identity(self.app)

    def test_computer_sdk_resources_and_provenance_invalidate_binding(self):
        for relative in ("Packages/OpenComputerUse/Sources/OpenComputerUseKit/Resources/cursor.png",
                         "Packages/OpenComputerUse/LLMINI_PROVENANCE.json",
                         "Packages/OpenComputerUse/LICENSE"):
            source = self.root / relative
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(b"new computer SDK input")
            try:
                with self.subTest(input=relative), self.assertRaisesRegex(RuntimeError, "source identity differs"):
                    RELEASE.verify_source_identity(self.app)
            finally:
                source.unlink()

    def test_different_source_revision_is_rejected(self):
        with patch.object(RELEASE.subprocess, "check_output", return_value="b" * 40 + "\n"), \
             self.assertRaisesRegex(RuntimeError, "source identity differs"):
            RELEASE.verify_source_identity(self.app)

    def test_app_signing_localization_assets_and_framework_changes_invalidate_binding(self):
        for relative in ("LLMini/Info.plist", "LLMini/InfoPlist.xcstrings",
                         "LLMini/LLMini.entitlements", "LLMini/LLMini-AdHoc.entitlements",
                         "LLMiniGitSandboxHelper/LLMiniGitSandboxHelper.entitlements",
                         "LLMini/Assets.xcassets/Contents.json",
                         "LLMini/Assets.xcassets/Fixture.imageset/fixture.png",
                         "Vendor/llama.framework/Versions/A/llama",
                         "Vendor/llama.framework/Versions/A/Headers/llama.h",
                         "Vendor/llama.framework/Versions/A/Resources/Info.plist"):
            source = self.root / relative
            previous = source.read_bytes()
            source.write_bytes(previous + b" changed")
            with self.subTest(input=relative), self.assertRaisesRegex(RuntimeError, "source identity differs"):
                RELEASE.verify_source_identity(self.app)
            source.write_bytes(previous)
        self.assertEqual(RELEASE.verify_source_identity(self.app), self.expected_identity)

    def test_framework_alias_mapping_changes_invalidate_binding_with_same_binary_bytes(self):
        alias = self.root / "Vendor/llama.framework/Versions/Current"
        before = (alias / "llama").read_bytes()
        alias.unlink()
        alias.symlink_to("B", target_is_directory=True)
        self.assertEqual((alias / "llama").read_bytes(), before)
        with self.assertRaisesRegex(RuntimeError, "source identity differs"):
            RELEASE.verify_source_identity(self.app)

    def test_identity_streams_regular_inputs_and_preserves_length_prefixed_encoding(self):
        spec = importlib.util.spec_from_file_location("streamed_identity", REPOSITORY / "scripts/embed-source-identity.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        binary = self.root / "Vendor/llama.framework/Versions/A/llama"
        body = binary.read_bytes()
        label = binary.relative_to(self.root).as_posix().encode()
        expected = hashlib.sha256(len(label).to_bytes(8, 'big') + label
                                  + len(body).to_bytes(8, 'big') + body).hexdigest()
        streamed = hashlib.sha256()
        with patch.object(Path, "read_bytes", side_effect=AssertionError("Identity must stream file inputs")):
            module.update_input_digest(streamed, self.root, binary)
            self.assertEqual(RELEASE.current_source_identity(self.root), self.expected_identity)
        self.assertEqual(streamed.hexdigest(), expected)


class LaunchTests(unittest.TestCase):
    def observe(self, clock, process, reports=None, seconds=10):
        with patch.object(RELEASE.time, "monotonic", clock.monotonic), \
             patch.object(RELEASE.time, "sleep", clock.sleep), \
             patch.object(RELEASE, "changed_reports", side_effect=reports or (lambda *_: [])):
            return RELEASE.observe_launch(process, Path("reports"), {}, seconds=seconds)

    def test_alive_for_ten_seconds_is_required(self):
        clock = Clock()
        self.assertEqual(self.observe(clock, Process(clock)), 10)
        self.assertEqual(clock.now, 10)
        with self.assertRaisesRegex(RuntimeError, "at least 10"):
            self.observe(Clock(), Process(), seconds=9)

    def test_early_exit_is_not_accepted(self):
        clock = Clock()
        with self.assertRaisesRegex(RuntimeError, "exited during launch"):
            self.observe(clock, Process(clock, exits_at=2))
        self.assertLess(clock.now, 10)

    def test_new_report_at_end_of_observation_is_not_accepted(self):
        clock = Clock()
        reports = lambda *_: ["LLMmini.ips"] if clock.now >= 10 else []
        with self.assertRaisesRegex(RuntimeError, "diagnostic reports"):
            self.observe(clock, Process(clock), reports=reports)


class FilesystemTests(unittest.TestCase):
    def setUp(self):
        fixtures = REPOSITORY / ".local/fixtures"
        fixtures.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(prefix="release-tests-", dir=fixtures)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_changed_and_nested_reports_are_detected(self):
        reports = self.root / "DiagnosticReports"
        reports.mkdir()
        existing = reports / "existing.ips"
        existing.write_text("old")
        before = RELEASE.diagnostic_snapshot(reports)
        self.assertEqual(RELEASE.changed_reports(reports, before), [])
        existing.write_text("changed report")
        retired = reports / "Retired"
        retired.mkdir()
        (retired / "late.ips").write_text("new")
        self.assertEqual(RELEASE.changed_reports(reports, before), ["Retired/late.ips", "existing.ips"])

    def test_report_published_after_shutdown_rejects_launch(self):
        evidence = self.root / "evidence"
        evidence.mkdir()
        owner_home = self.root / "owner-home"
        reports = owner_home / "Library/Logs/DiagnosticReports"
        reports.mkdir(parents=True)
        process = Process()

        def start(*args, **kwargs):
            store = Path(kwargs["env"]["HOME"]) / "Library/Application Support" / RELEASE.DEVELOPMENT_BUNDLE_ID / "Chats.store"
            store.parent.mkdir(parents=True)
            store.write_bytes(b"fixture store")
            return process

        def grace(seconds):
            self.assertEqual(seconds, 3)
            self.assertTrue(process.terminated)
            (reports / "late.ips").write_text("published after shutdown")

        def prepare(_):
            home = evidence / "launch-home"
            return home, {"HOME": str(home)}, [], []

        with patch.object(RELEASE, "owner_home", return_value=owner_home), \
             patch.object(RELEASE, "require_development_bundle"), \
             patch.object(RELEASE, "prepare_launch_environment", side_effect=prepare), \
             patch.object(RELEASE.subprocess, "run"), \
             patch.object(RELEASE.subprocess, "Popen", side_effect=start), \
             patch.object(RELEASE, "observe_launch", return_value=10), \
             patch.object(RELEASE.time, "sleep", side_effect=grace):
            with self.assertRaisesRegex(RuntimeError, "diagnostic reports after shutdown"):
                RELEASE.launch_development_bundle(self.root / "Fixture.app", evidence)
        self.assertTrue(process.terminated)
        self.assertIn("late.ips", json.loads((evidence / "diagnostics-after.json").read_text()))

    def test_release_receipt_restores_schema_only_after_successful_launch(self):
        self.build_fixture(launch_error=False)

    def test_failed_launch_never_creates_acceptance_receipt(self):
        self.build_fixture(launch_error=True)

    def test_static_delivery_never_copies_launches_or_reads_owner_store(self):
        self.build_fixture(launch_error=False, skip_launch=True)

    def test_explicit_public_key_never_reads_signer_inventory_or_writes_update_assets(self):
        self.build_fixture(launch_error=False, explicit_key="4kcj6q98DgDJOfky/JmA7c+LfjLyGJM6Qyzg4+aFDeI=", stage=True)

    def test_failed_explicit_stage_preserves_canonical_release(self):
        self.build_fixture(launch_error=True, explicit_key="4kcj6q98DgDJOfky/JmA7c+LfjLyGJM6Qyzg4+aFDeI=", stage=True)

    def test_invalid_explicit_keys_fail_before_build_or_signer(self):
        import base64
        for key in ["", "not-base64!", base64.b64encode(b"x"*31).decode(), base64.b64encode(b"x"*33).decode(), "A"*43+"B="]:
            with self.subTest(key=key), patch.object(RELEASE, "update_signer") as signer, patch.object(RELEASE, "output") as command:
                with self.assertRaisesRegex(RuntimeError, "canonical base64"):
                    RELEASE.build_release(argparse.Namespace(update_public_key=key), self.root)
                signer.assert_not_called(); command.assert_not_called()

    def test_wrong_embedded_public_key_is_rejected_before_codesign(self):
        app = self.root / "WrongKey.app"
        (app/"Contents").mkdir(parents=True)
        (app/"Contents/Info.plist").write_bytes(plistlib.dumps({"LLMiniUpdatePublicKey": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="}))
        with patch.object(RELEASE.subprocess, "run") as command:
            with self.assertRaisesRegex(RuntimeError, "expected public key"):
                RELEASE.verify_bundle(app, "222", "development", TEAM, expected_update_key="4kcj6q98DgDJOfky/JmA7c+LfjLyGJM6Qyzg4+aFDeI=")
            command.assert_not_called()

    def build_fixture(self, launch_error, skip_launch=False, explicit_key=None, stage=False):
        evidence = self.root / ".local/verification/release"
        evidence.mkdir(parents=True)
        source = self.root / ".local/dd/Build/Products/Release/LLMmini.app"
        executable = source / RELEASE.BINARIES[0]
        executable.parent.mkdir(parents=True)
        executable.write_bytes(b"signed fixture executable")
        pins = self.root / "LLMini.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved"
        pins.parent.mkdir(parents=True)
        pins.write_text('{"pins": []}')
        args = argparse.Namespace(build="222", signing="development", team=TEAM, skip_launch=skip_launch)

        if explicit_key is not None:
            args.update_public_key = explicit_key
        if stage:
            canonical = self.root / ".local/builds/Release222"
            canonical.mkdir(parents=True)
            (canonical / "old-owner-release").write_bytes(b"keep")
            args.output_dir = self.root / ".local/builds/Staged222"

        def command(args):
            if args[:2] == ["git", "status"]:
                return ""
            if args[:2] == ["git", "rev-parse"]:
                return "fixture-source-revision"
            if args[0] == "security":
                self.assertIsNone(explicit_key, "Explicit mode must not enumerate Keychain identities")
                return '1) FINGERPRINT "Apple Development: Fixture (TEST)"'
            raise AssertionError("Unexpected command: " + str(args))

        launch = {"passed": True, "observedAliveSeconds": 10, "newDiagnosticReports": []}
        failure = RuntimeError("fixture launch failed") if launch_error else None
        with patch.object(RELEASE, "ROOT", self.root), \
             patch.object(RELEASE, "output", side_effect=command), \
             patch.object(RELEASE, "update_signer", return_value=(evidence / "test-signer", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")) as signer, \
             patch.object(RELEASE, "write_update_assets", return_value={"fixture": True}) as update_assets, \
             patch.object(RELEASE.subprocess, "run") as compiler, \
             patch.object(RELEASE, "verify_bundle", return_value={"build": "222"}) as verifier, \
             patch.object(RELEASE, "isolated_launch", return_value=launch, side_effect=failure) as observer, \
             contextlib.redirect_stdout(io.StringIO()):
            if launch_error:
                with self.assertRaisesRegex(RuntimeError, "fixture launch failed"):
                    RELEASE.build_release(args, evidence)
            else:
                RELEASE.build_release(args, evidence)
        compiler.assert_called_once()
        if launch_error or explicit_key is not None:
            update_assets.assert_not_called()
        else:
            update_assets.assert_called_once()
        if explicit_key is not None:
            signer.assert_not_called()
            self.assertIn("LLMINI_UPDATE_PUBLIC_KEY="+explicit_key, compiler.call_args.args[0])
            self.assertTrue(all(call.kwargs["expected_update_key"] == explicit_key for call in verifier.call_args_list))
            destination = args.output_dir if stage else self.root / ".local/builds/Release222"
            self.assertEqual(sorted(p.name for p in destination.iterdir()), ["LLMmini.app"])
        else:
            signer.assert_called_once()
        if stage:
            self.assertEqual((canonical/"old-owner-release").read_bytes(), b"keep")
        if skip_launch:
            observer.assert_not_called()
        else:
            observer.assert_called_once()
        receipt_path = evidence / "release222-artifact.json"
        if launch_error:
            self.assertFalse(receipt_path.exists())
            self.assertEqual(verifier.call_count, 1)
        else:
            receipt = json.loads(receipt_path.read_text())
            self.assertEqual(verifier.call_count, 2)
            self.assertEqual(receipt["executableSHA256"], hashlib.sha256(b"signed fixture executable").hexdigest())
            self.assertIs(receipt["desktopReplaced"], False)
            if skip_launch:
                self.assertIs(receipt["launch"]["skipped"], True)
                self.assertIs(receipt["launch"]["passed"], False)
            else:
                self.assertEqual(receipt["launch"], launch)
            self.assertEqual(receipt["sourceRevision"], "fixture-source-revision")
            if explicit_key is not None:
                self.assertTrue(receipt["updateAssets"]["skipped"])
                self.assertEqual(receipt["updatePublicKey"], explicit_key)


class UpdateAssetTests(unittest.TestCase):
    def setUp(self):
        parent = REPOSITORY / ".local/fixtures"
        parent.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="release-updates-", dir=parent)
        self.root = Path(self.temporary.name)
        self.app = self.root / "LLMmini.app"
        self.app.mkdir()

    def tearDown(self):
        self.temporary.cleanup()

    def test_assets_use_the_signed_bundle_then_detached_signature_and_matching_manifest(self):
        tool = self.root / "sign-update"
        calls = []
        def run(arguments, **kwargs):
            calls.append(arguments)
            if arguments[0] == "/usr/bin/ditto":
                Path(arguments[-1]).write_bytes(b"bounded ZIP fixture")
            else:
                self.assertEqual(arguments[:2], [str(tool), "sign"])
                self.assertTrue(Path(arguments[2]).is_file())
                Path(arguments[3]).write_bytes(b"fixture detached signature")
        with patch.object(RELEASE.subprocess, "run", side_effect=run):
            result = RELEASE.write_update_assets(self.app, self.root, "293", tool)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], ["/usr/bin/ditto", "-c", "-k", "--keepParent", "--norsrc", str(self.app), str(self.root / "LLMmini-build293.zip")])
        manifest = json.loads((self.root / "update.json").read_text())
        self.assertEqual(manifest, {"schema": 1, "build": "293", "asset": "LLMmini-build293.zip", "size": 19})
        self.assertEqual(result["sha256"], hashlib.sha256(b"bounded ZIP fixture").hexdigest())
        self.assertEqual(result["signature"], "LLMmini-build293.zip.sig")

    def test_oversize_archive_never_reaches_the_signer_or_manifest(self):
        def archive(arguments, **kwargs):
            with Path(arguments[-1]).open("wb") as output:
                output.truncate(256 * 1024 * 1024 + 1)
        with patch.object(RELEASE.subprocess, "run", side_effect=archive) as runner:
            with self.assertRaisesRegex(RuntimeError, "exceeds app limit"):
                RELEASE.write_update_assets(self.app, self.root, "293", self.root / "sign-update")
        runner.assert_called_once()
        self.assertFalse((self.root / "update.json").exists())

    def test_release_reads_public_key_and_never_generates_one(self):
        key = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="
        with patch.object(RELEASE.subprocess, "run") as compiler, patch.object(RELEASE.subprocess, "check_output", return_value=key) as query:
            tool, public = RELEASE.update_signer(self.root)
        self.assertEqual(public, key)
        self.assertEqual(compiler.call_args.args[0][:3], ["nice", "-n", "20"])
        query.assert_called_once_with([str(tool), "public-key"], text=True)


if __name__ == "__main__":
    unittest.main()
