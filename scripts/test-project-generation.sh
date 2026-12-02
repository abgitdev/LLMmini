#!/usr/bin/env bash
set -euo pipefail

# Verify real XcodeGen output without rewriting the working project, resolving
# packages, compiling, or copying sources. Requires XcodeGen on PATH, or:
# XCODEGEN_BIN=/path/to/xcodegen bash scripts/test-project-generation.sh
# Generated projects/plists and the generator's temporary files stay in one
# identity-checked .local/builds workspace and are removed after the check.
generation_repo_root=$(cd "$(dirname "$0")/.." && pwd -P)
generation_binary=$(command -v "${XCODEGEN_BIN:-xcodegen}") || {
    echo "XcodeGen is required; install it or set XCODEGEN_BIN to its executable." >&2
    exit 1
}
source "$generation_repo_root/scripts/local-build-workspace.sh"
trap 'llmini_cleanup_build_workspace' EXIT
llmini_create_build_workspace "$generation_repo_root" project-generation-test
/bin/mkdir "$llmini_build_scratch/tmp"
export TMPDIR="$llmini_build_scratch/tmp/"

/usr/bin/python3 - "$generation_binary" "$generation_repo_root" "$llmini_build_scratch" <<'PY'
import copy
import difflib
import hashlib
import json
import plistlib
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
import importlib.util

binary, repository, scratch = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
identity_spec = importlib.util.spec_from_file_location("test_build_identity", repository / "scripts/test-build-identity.py")
identity = importlib.util.module_from_spec(identity_spec)
identity_spec.loader.exec_module(identity)
helper_name = "LLMiniGitSandboxHelper"
project_file = repository / "LLMini.xcodeproj/project.pbxproj"
protected = [project_file, repository / "LLMini/Info.plist", repository / "project.yml",
             repository / "LLMini.xcodeproj/xcshareddata/xcschemes/LLMini.xcscheme",
             repository / "LLMini.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved"]
before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def load_project(path):
    return json.loads(subprocess.check_output(
        ["/usr/bin/plutil", "-convert", "json", "-o", "-", str(path)]))


def contract(document, path):
    identity.configuration_contract(document)
    objects = document["objects"]
    project = objects[document["rootObject"]]
    targets = {objects[key]["name"]: (key, objects[key]) for key in project["targets"]}
    require(all(name in targets for name in ("LLMini", "LLMiniTests", helper_name)),
            "required app, test or Git helper target is missing")
    helper_id, helper = targets[helper_name]
    app = targets["LLMini"][1]
    product = helper["productReference"]
    require(helper["productType"] == "com.apple.product-type.tool", "helper must be an executable target")
    require(objects[product]["path"] == helper_name, "helper executable name changed")
    require(objects[product]["sourceTree"] == "BUILT_PRODUCTS_DIR", "helper must use its built product")
    require(sum(objects[key].get("target") == helper_id for key in app["dependencies"]) == 1,
            "app must have exactly one Git helper build dependency")
    copies = []
    for key in app["buildPhases"]:
        phase = objects[key]
        for file_key in phase.get("files", []):
            build_file = objects[file_key]
            if build_file.get("fileRef") != product:
                continue
            require(phase["isa"] == "PBXCopyFilesBuildPhase", "helper must be copied, never linked")
            copy_settings = dict(build_file.get("settings", {}))
            if copy_settings.get("ATTRIBUTES") == []:
                del copy_settings["ATTRIBUTES"]
            copies.append((phase.get("dstSubfolderSpec"), phase.get("dstPath", ""),
                           phase.get("runOnlyForDeploymentPostprocessing"), copy_settings))
    require(len(copies) == 1 and copies[0][:3] == ("6", "", "0"),
            "helper must be copied exactly once to Contents/MacOS in every build")
    signing_guards = [objects[key] for key in app["buildPhases"]
                      if objects[key].get("name") == "Release Signing Guard"]
    require(len(signing_guards) == 1 and signing_guards[0].get("alwaysOutOfDate") == "1"
            and signing_guards[0].get("shellScript") == 'python3 "$SRCROOT/scripts/check-release-signing.py"',
            "Release signing guard must run on every application build")
    guard_index = next(index for index, key in enumerate(app["buildPhases"])
                       if objects[key] == signing_guards[0])
    require(all(guard_index < index for index, key in enumerate(app["buildPhases"])
                if objects[key]["isa"] == "PBXSourcesBuildPhase"),
            "Release signing guard must precede application compilation")
    embedded_llama = [objects[file_key]
                      for key in app["buildPhases"] if objects[key]["isa"] == "PBXCopyFilesBuildPhase"
                      for file_key in objects[key].get("files", [])
                      if objects[objects[file_key].get("fileRef", "")].get("path") == "Vendor/llama.framework"]
    require(len(embedded_llama) == 1 and "CodeSignOnCopy" in
            embedded_llama[0].get("settings", {}).get("ATTRIBUTES", []),
            "embedded llama.framework must be re-signed with the application identity")
    adapter_resources = [objects[objects[file_key]["fileRef"]]
                         for key in app["buildPhases"]
                         if objects[key]["isa"] == "PBXResourcesBuildPhase"
                         for file_key in objects[key].get("files", [])
                         if objects[objects[file_key]["fileRef"]].get("path", "").endswith("ExternalAdapters")]
    require(len(adapter_resources) == 1
            and adapter_resources[0].get("lastKnownFileType") == "folder"
            and adapter_resources[0].get("path") == "LLMini/Resources/ExternalAdapters",
            "ExternalAdapters must remain an embedded folder, preserving runtime recipe paths")

    # Resolve actual compiled source references through the PBXGroup tree, not
    # just filenames or YAML text. The generated project refers to this same
    # source tree from its separate output directory.
    source_paths = {}

    def visit(key, parent):
        item = objects[key]
        tree = item.get("sourceTree", "<group>")
        if tree == "BUILT_PRODUCTS_DIR":
            return
        base = path.parent.parent if tree == "SOURCE_ROOT" else parent
        resolved = (base / item.get("path", "")).resolve()
        if item["isa"] == "PBXFileReference":
            source_paths[key] = resolved
        for child in item.get("children", []):
            visit(child, resolved)

    visit(project["mainGroup"], path.parent.parent)
    sources = [source_paths[objects[file_key]["fileRef"]]
               for phase_key in helper["buildPhases"]
               if objects[phase_key]["isa"] == "PBXSourcesBuildPhase"
               for file_key in objects[phase_key]["files"]]
    require(len(sources) == 3 and set(sources) == {
        repository / "LLMiniGitSandboxHelper/main.swift",
        repository / "LLMini/Services/GitHelperProtocol.swift",
        repository / "LLMini/Services/DarwinDirectoryEntry.swift"},
        "helper must compile its entry point, shared protocol and directory decoder exactly once")

    def configurations(item):
        return {objects[key]["name"]: objects[key]["buildSettings"]
                for key in objects[item["buildConfigurationList"]]["buildConfigurations"]}

    base_settings = configurations(project)
    selected_settings = {}
    shared_keys = ["SWIFT_VERSION", "MACOSX_DEPLOYMENT_TARGET", "CODE_SIGN_STYLE",
                   "CODE_SIGN_IDENTITY", "DEVELOPMENT_TEAM", "PRODUCT_BUNDLE_IDENTIFIER"]
    keys_by_target = {
        helper_name: shared_keys + ["PRODUCT_NAME", "SKIP_INSTALL", "ENABLE_HARDENED_RUNTIME",
            "GENERATE_INFOPLIST_FILE", "CREATE_INFOPLIST_SECTION_IN_BINARY", "CODE_SIGN_ENTITLEMENTS",
            "CODE_SIGN_INJECT_BASE_ENTITLEMENTS", "SWIFT_COMPILATION_MODE", "SWIFT_OPTIMIZATION_LEVEL"],
        "LLMini": shared_keys + ["PRODUCT_NAME", "PRODUCT_MODULE_NAME", "CURRENT_PROJECT_VERSION",
            "MARKETING_VERSION", "CODE_SIGN_ENTITLEMENTS", "CODE_SIGN_INJECT_BASE_ENTITLEMENTS",
            "ENABLE_APP_SANDBOX", "ENABLE_HARDENED_RUNTIME", "LLMINI_RELEASE_ENTITLEMENTS"],
        "LLMiniTests": shared_keys + ["PRODUCT_MODULE_NAME", "GENERATE_INFOPLIST_FILE", "TEST_HOST",
            "TEST_TARGET_NAME", "BUNDLE_LOADER"],
    }
    for name, keys in keys_by_target.items():
        selected_settings[name] = {}
        for config, settings in configurations(targets[name][1]).items():
            effective = dict(base_settings[config], **settings)
            selected_settings[name][config] = {key: effective.get(key) for key in keys}
    release = selected_settings["LLMini"]["Release"]
    require(release["CODE_SIGN_IDENTITY"] == "-"
            and release["DEVELOPMENT_TEAM"] == ""
            and release["ENABLE_HARDENED_RUNTIME"] == "YES"
            and release["CODE_SIGN_ENTITLEMENTS"] == "$(LLMINI_RELEASE_ENTITLEMENTS)"
            and release["LLMINI_RELEASE_ENTITLEMENTS"] == "LLMini/LLMini-AdHoc.entitlements",
            "default Release must use hardened ad-hoc signing without a team and allow the embedded framework")

    packages = sorted((item["repositoryURL"], json.dumps(item["requirement"], sort_keys=True))
                      for item in objects.values() if item["isa"] == "XCRemoteSwiftPackageReference")
    return {"copies": copies, "settings": selected_settings, "packages": packages}


baseline = contract(load_project(project_file), project_file)
spec = json.loads(subprocess.check_output(
    [binary, "dump", "--no-env", "--spec", str(repository / "project.yml"), "--type", "json"]))
require(not any(spec.get("options", {}).get(key) for key in ("preGenCommand", "postGenCommand")),
        "generation hooks need explicit isolation before this test can run")


def generate(candidate, label):
    directory = scratch / label
    directory.mkdir()
    candidate = copy.deepcopy(candidate)
    # XcodeGen writes declared plists even when only the project destination is
    # redirected. Relocate those outputs too; target/dependency/settings input
    # remains the real spec. No existing plist is overwritten.
    for name, target in candidate["targets"].items():
        for kind in ("info", "entitlements"):
            if kind in target:
                target[kind]["path"] = str(directory / (name + "." + kind + ".plist"))
    spec_path = directory / "project.json"
    spec_path.write_text(json.dumps(candidate))
    subprocess.run([binary, "generate", "--quiet", "--no-env", "--spec", str(spec_path),
                    "--project-root", str(repository), "--project", str(directory),
                    "--cache-path", str(directory / "cache")], check=True)
    return directory / (candidate["name"] + ".xcodeproj/project.pbxproj")


generated = generate(spec, "actual")
actual = contract(load_project(generated), generated)
identity.acceptance_scheme_contract(generated.parent / "xcshareddata/xcschemes/LLMiniReleaseAcceptance.xcscheme")
generated_info = plistlib.loads((generated.parent.parent / "LLMini.info.plist").read_bytes())
expected_info = plistlib.loads((repository / "LLMini/Info.plist").read_bytes())
for key in ("CFBundleShortVersionString", "CFBundleVersion", "NSMicrophoneUsageDescription",
            "NSSpeechRecognitionUsageDescription"):
    require(generated_info.get(key) == expected_info.get(key) and generated_info.get(key),
            "generation changed app version or privacy description: " + key)
if actual != baseline:
    difference = "\n".join(difflib.unified_diff(
        json.dumps(baseline, indent=2, sort_keys=True).splitlines(),
        json.dumps(actual, indent=2, sort_keys=True).splitlines(),
        fromfile="working project", tofile="generated project", lineterm=""))
    raise AssertionError("generated project contract differs:\n" + difference)
scheme = ET.parse(generated.parent / "xcshareddata/xcschemes/LLMini.xcscheme")
app_references = [node for node in scheme.iter("BuildableReference") if node.get("BlueprintName") == "LLMini"]
require(app_references and all(node.get("BuildableName") == "LLMmini.app" for node in app_references),
        "generated scheme must launch/test the actual LLMmini.app product")
require(any(node.get("key") == "LLMINI_TEST_HOST" and node.get("value") == "1"
            and node.get("isEnabled") == "YES" for node in scheme.iter("EnvironmentVariable")),
        "generated test scheme must retain isolated test-host mode")
print("PASS: real generated helper target, sources, dependency, executable copy, signing, test host and package pins")

# Reproduce the original regression through the generator, then two nearby
# failures. This proves the check rejects lost helper packaging and sources.
for label in ("production-debug-host", "production-optimized-host", "missing-host-guard",
              "missing-helper", "wrong-copy-destination", "missing-protocol", "missing-directory-decoder",
              "missing-signing-guard", "cached-signing-guard", "certificate-default", "unsigned-framework",
              "flattened-adapters"):
    broken = copy.deepcopy(spec)
    dependency = next(item for item in broken["targets"]["LLMini"]["dependencies"]
                      if item.get("target") == helper_name)
    if label in ("production-debug-host", "production-optimized-host"):
        config = "Debug" if label == "production-debug-host" else "OptimizedTests"
        broken["targets"]["LLMini"]["settings"]["configs"][config]["PRODUCT_BUNDLE_IDENTIFIER"] = identity.IDENTITY.PRODUCTION
    elif label == "missing-host-guard":
        broken["targets"]["LLMiniTests"]["preBuildScripts"] = []
    elif label == "missing-helper":
        del broken["targets"][helper_name]
        broken["targets"]["LLMini"]["dependencies"].remove(dependency)
    elif label == "wrong-copy-destination":
        dependency["copy"]["destination"] = "resources"
    elif label == "missing-protocol":
        broken["targets"][helper_name]["sources"].remove("LLMini/Services/GitHelperProtocol.swift")
    elif label == "missing-directory-decoder":
        broken["targets"][helper_name]["sources"].remove("LLMini/Services/DarwinDirectoryEntry.swift")
    elif label == "missing-signing-guard":
        broken["targets"]["LLMini"]["preBuildScripts"] = [script for script in
            broken["targets"]["LLMini"]["preBuildScripts"] if script["name"] != "Release Signing Guard"]
    elif label == "cached-signing-guard":
        guard = next(script for script in broken["targets"]["LLMini"]["preBuildScripts"]
                     if script["name"] == "Release Signing Guard")
        guard["basedOnDependencyAnalysis"] = True
    elif label == "certificate-default":
        broken["targets"]["LLMini"]["settings"]["base"]["CODE_SIGN_IDENTITY"] = "Apple Development"
    elif label == "flattened-adapters":
        broken["targets"]["LLMini"]["sources"] = [item for item in
            broken["targets"]["LLMini"]["sources"]
            if not isinstance(item, dict) or item.get("path") != "LLMini/Resources/ExternalAdapters"]
        root_source = next(item for item in broken["targets"]["LLMini"]["sources"]
                           if isinstance(item, dict) and item.get("path") == "LLMini")
        root_source.pop("excludes", None)
    else:
        framework = next(item for item in broken["targets"]["LLMini"]["dependencies"]
                         if item.get("framework") == "Vendor/llama.framework")
        framework["codeSign"] = False
    broken_path = generate(broken, label)
    try:
        contract(load_project(broken_path), broken_path)
    except AssertionError as error:
        print("PASS: rejected " + label + ": " + str(error))
    else:
        raise AssertionError("regression was not rejected: " + label)

require(all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in before.items()),
        "working project, spec, plist, scheme or lockfile changed during isolated generation")
print("PASS: working project, spec, plist, scheme and lockfile remain unchanged; no build or package resolution ran")
PY
llmini_cleanup_build_workspace
printf 'PASS: isolated project-generation workspace removed\n'
