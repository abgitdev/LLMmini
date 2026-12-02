#!/usr/bin/env python3
"""Check actual project identities and reject synthetic production test hosts."""

import importlib.util
import json
from pathlib import Path
import plistlib
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("build_identity", ROOT / "scripts/check-build-identity.py")
IDENTITY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(IDENTITY)


def acceptance_scheme_contract(path):
    scheme = ET.parse(path)
    for action in ("TestAction", "LaunchAction", "ProfileAction", "AnalyzeAction", "ArchiveAction"):
        assert scheme.find(action).get("buildConfiguration") == "OptimizedTests", action


def configuration_contract(document):
    objects = document["objects"]
    project = objects[document["rootObject"]]
    targets = {objects[key]["name"]: objects[key] for key in project["targets"]}
    assert {"LLMini", "LLMiniGitSandboxHelper", "LLMiniUpdateHelper", "LLMiniTests", "LLMiniReleaseTests"} <= targets.keys()
    project_settings = {objects[key]["name"]: objects[key]["buildSettings"]
                        for key in objects[project["buildConfigurationList"]]["buildConfigurations"]}
    for name, suffix in [("LLMini", ""), ("LLMiniGitSandboxHelper", ".git-helper"),
                         ("LLMiniUpdateHelper", ".update-helper"), ("LLMiniTests", ".tests"),
                         ("LLMiniReleaseTests", ".release-tests")]:
        target = targets[name]
        configurations = {objects[key]["name"]: objects[key]["buildSettings"]
                          for key in objects[target["buildConfigurationList"]]["buildConfigurations"]}
        assert {"Debug", "Release", "OptimizedTests"} <= configurations.keys(), name
        for configuration, settings in configurations.items():
            development = configuration != "Release" or name.endswith("Tests")
            expected = IDENTITY.PRODUCTION + (".dev" if development else "") + suffix
            assert settings["PRODUCT_BUNDLE_IDENTIFIER"] == expected, (name, configuration, settings)
        if name == "LLMini":
            optimized = dict(project_settings["OptimizedTests"], **configurations["OptimizedTests"])
            assert optimized["SWIFT_OPTIMIZATION_LEVEL"] == "-O"
            assert "LLMINI_RELEASE_ACCEPTANCE" in optimized["SWIFT_ACTIVE_COMPILATION_CONDITIONS"]
            assert "DEBUG" not in optimized["SWIFT_ACTIVE_COMPILATION_CONDITIONS"]
            assert optimized["ENABLE_TESTABILITY"] == "YES"
            guards = [objects[key] for key in target["buildPhases"]
                      if objects[key].get("name") == "Bundle Identity Guard"]
            assert len(guards) == 1 and guards[0].get("alwaysOutOfDate") == "1"
            assert guards[0]["shellScript"] == 'python3 "$SRCROOT/scripts/check-build-identity.py"'
        if name.endswith("Tests"):
            guards = [objects[key] for key in target["buildPhases"]
                      if objects[key].get("name") == "Test Host Identity Guard"]
            assert len(guards) == 1 and guards[0].get("alwaysOutOfDate") == "1", name
            assert guards[0]["shellScript"] == 'python3 "$SRCROOT/scripts/check-build-identity.py" --test-host'


class BuildIdentityTests(unittest.TestCase):
    def test_checked_in_configurations_isolate_all_nonshipping_targets(self):
        document = json.loads(subprocess.check_output([
            "/usr/bin/plutil", "-convert", "json", "-o", "-", str(ROOT / "LLMini.xcodeproj/project.pbxproj")]))
        configuration_contract(document)

    def test_optimized_scheme_and_test_driver_select_nonshipping_configuration(self):
        acceptance_scheme_contract(ROOT / "LLMini.xcodeproj/xcshareddata/xcschemes/LLMiniReleaseAcceptance.xcscheme")
        driver_spec = importlib.util.spec_from_file_location("test_driver", ROOT / "scripts/test.py")
        driver = importlib.util.module_from_spec(driver_spec)
        driver_spec.loader.exec_module(driver)
        command = driver.command(ROOT, Path("unused"), [], True)
        self.assertEqual(command[command.index("-configuration") + 1], "OptimizedTests")

    def test_nonshipping_app_guard_rejects_shipping_identity(self):
        for configuration in ("Debug", "OptimizedTests", "FutureTestConfiguration"):
            with self.subTest(configuration=configuration):
                with self.assertRaises(ValueError):
                    IDENTITY.validate({"CONFIGURATION": configuration, "PRODUCT_BUNDLE_IDENTIFIER": IDENTITY.PRODUCTION})
                self.assertEqual(IDENTITY.validate({"CONFIGURATION": configuration,
                    "PRODUCT_BUNDLE_IDENTIFIER": IDENTITY.PRODUCTION + ".dev"}), IDENTITY.PRODUCTION + ".dev")
        self.assertEqual(IDENTITY.validate({"CONFIGURATION": "Release",
            "PRODUCT_BUNDLE_IDENTIFIER": IDENTITY.PRODUCTION}), IDENTITY.PRODUCTION)
        for setting in ("SWIFT_ACTIVE_COMPILATION_CONDITIONS", "OTHER_SWIFT_FLAGS"):
            with self.assertRaises(ValueError):
                IDENTITY.validate({"CONFIGURATION": "Release", "PRODUCT_BUNDLE_IDENTIFIER": IDENTITY.PRODUCTION,
                                   setting: "LLMINI_RELEASE_ACCEPTANCE"})

    def test_host_guard_reads_real_plist_and_refuses_production_preferences_domain(self):
        fixtures = ROOT / ".local/fixtures"
        fixtures.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="identity-", dir=fixtures) as temporary:
            contents = Path(temporary) / "Host.app/Contents"
            contents.mkdir(parents=True)
            environment = {"TEST_HOST": str(contents / "MacOS/LLMmini"),
                           "PRODUCT_BUNDLE_IDENTIFIER": IDENTITY.PRODUCTION + ".dev.tests"}
            for identifier in (IDENTITY.PRODUCTION, "org.example.unknown", None, IDENTITY.PRODUCTION + ".dev"):
                (contents / "Info.plist").write_bytes(plistlib.dumps({"CFBundleIdentifier": identifier} if identifier else {}))
                if identifier == IDENTITY.PRODUCTION + ".dev":
                    self.assertEqual(IDENTITY.validate(environment, test_host=True), identifier)
                else:
                    with self.assertRaisesRegex(ValueError, "development host"):
                        IDENTITY.validate(environment, test_host=True)
            (contents / "Info.plist").unlink()
            with self.assertRaises(OSError):
                IDENTITY.validate(environment, test_host=True)


if __name__ == "__main__":
    unittest.main()
