#!/usr/bin/env python3
"""Build and accept a local Release; never install or publish.

Update archive signing: compile scripts/sign-update.swift
with swiftc, then run `sign-update generate` ONCE. It stores a 32-byte Ed25519
private key as a generic password in login.keychain-db (service
io.github.abgitdev.llmmini.release.ed25519.v1, account release-signing); only its public key is printed.
Keep that Keychain backed up: future releases need the SAME archive-signing key.
Certificate-signed app releases also need the same code-signing leaf.
This script never generates a key or falls back when one is missing. It reads the
public key before building (or accepts --update-public-key without Keychain lookup
or update assets), embeds it via LLMINI_UPDATE_PUBLIC_KEY, verifies the
signed bundle, and produces LLMmini-buildN.zip, its base64 detached .sig, and
update.json next to the app. Upload all three to one PUBLIC GitHub Release,
with the installer image that scripts/make-dmg.py makes from the same app.
A private/missing release is quietly unavailable to the app. No access token.

The app verifies Ed25519 over the entire immutable ZIP, then strict nested code
signatures, bundle id and greater build. Ad-hoc apps require the same helper set,
no additional entitlements and no version downgrade, and pin approved code hashes
through installation. Certificate-signed apps retain the running app's DR and
exact leaf certificate. URLSession/file writes do not add quarantine; these checks
do not perform notarization or confer Gatekeeper approval. Builds default to
ad-hoc signing; certificate-backed signing needs an explicit team.
First installation and replacement launch need acceptance on the target Mac.
"""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import time
import uuid

from build_documentation import atomic_write_text
from runtime_safety import (DEVELOPMENT_BUNDLE_ID, owner_home, protect_owner_store,
                            require_development_bundle)


ROOT = Path(__file__).resolve().parent.parent
BINARIES = (
    "Contents/MacOS/LLMmini",
    "Contents/MacOS/LLMiniGitSandboxHelper",
    "Contents/MacOS/LLMiniUpdateHelper",
    "Contents/Frameworks/llama.framework/Versions/A/llama",
)
TEST_ENVIRONMENT = ("LLMINI_TEST_HOST", "XCTestConfigurationFilePath", "XCTestBundlePath",
                    "XCTestSessionIdentifier", "XCInjectBundle")
REQUIRED_RUNTIME_RESOURCES = {
    "ExternalAdapters/prism-hadamard/manifest.json": "ExternalAdapters/prism-hadamard/manifest.json",
    "ExternalAdapters/prism-hadamard/adapter.py": "ExternalAdapters/prism-hadamard/adapter.py",
    "ExternalAdapters/prism-hadamard/requirements.lock": "ExternalAdapters/prism-hadamard/requirements.lock",
    "MemoryCalibrations.json": "MemoryCalibrations.json",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def output(args, **kwargs):
    return subprocess.check_output(args, cwd=ROOT, text=True, **kwargs).strip()


def write_json(path, value):
    atomic_write_text(path, json.dumps(value, indent=2) + "\n", expected_original=None)


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def owned_directory(path):
    path = Path(os.path.abspath(path))
    local = ROOT / ".local"
    require(path.is_relative_to(local), f"Release output must be under {local}")
    for parent in (path, *path.parents):
        if parent == ROOT:
            break
        require(not parent.is_symlink(), f"Refusing output symlink: {parent}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def diagnostic_snapshot(directory):
    # Include nested/retired reports and changed files, not just one filename glob.
    if not directory.exists():
        return {}
    return {str(p.relative_to(directory)): (p.stat().st_ino, p.stat().st_size,
                                            p.stat().st_mtime_ns)
            for p in directory.rglob("*") if p.is_file()}


def changed_reports(directory, baseline):
    return sorted(name for name, identity in diagnostic_snapshot(directory).items()
                  if baseline.get(name) != identity)


def observe_launch(process, reports, baseline, seconds=10):
    require(seconds >= 10, "Release launch observation must last at least 10 seconds")
    started = time.monotonic()
    while True:
        require(process.poll() is None, f"Release exited during launch (status {process.returncode})")
        changed = changed_reports(reports, baseline)
        require(not changed, f"New or changed diagnostic reports: {changed}")
        elapsed = time.monotonic() - started
        if elapsed >= seconds:
            return elapsed
        time.sleep(min(0.25, seconds - elapsed))


def signing_details(path):
    result = subprocess.run(["codesign", "-dvv", str(path)], capture_output=True,
                            text=True, check=True)
    text = result.stderr
    team = re.search(r"^TeamIdentifier=(.+)$", text, re.M)
    return {"teamIdentifier": team.group(1) if team else None,
            "adHoc": "Signature=adhoc" in text,
            "hardenedRuntime": bool(re.search(r"flags=.*\([^)]*runtime", text)),
            "authorities": re.findall(r"^Authority=(.+)$", text, re.M)}


def validate_signing(signatures, entitlements, signing, team):
    for name, signature in signatures.items():
        require(signature["hardenedRuntime"], f"Missing hardened runtime: {name}")
        if signing == "development":
            require(not signature["adHoc"] and signature["teamIdentifier"] == team
                    and any(a.startswith("Apple Development:") for a in signature["authorities"]),
                    f"Expected Apple Development / Team {team}: {name}: {signature}")
        else:
            require(signature["adHoc"] and signature["teamIdentifier"] in (None, "not set")
                    and not signature["authorities"], f"Expected explicit ad-hoc signature: {name}")
    disabled = entitlements.get("com.apple.security.cs.disable-library-validation", False)
    require(disabled is (signing == "adhoc"), "Library validation does not match signing mode")
    require(not entitlements.get("com.apple.security.get-task-allow", False),
            "Release must not allow debugger attachment")


def current_source_identity(root):
    spec = importlib.util.spec_from_file_location(
        "llmini_release_source_identity", Path(__file__).with_name("embed-source-identity.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.identity(root)


def verify_source_identity(app):
    path = app / "Contents/Resources/source-identity.json"
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 4096,
            "Missing or invalid embedded source identity")
    embedded = json.loads(path.read_bytes())
    require(embedded == current_source_identity(ROOT), "Release source identity differs from current build inputs")
    return embedded


def verify_runtime_resources(app):
    resources = app / "Contents/Resources"
    receipt = {}
    for bundled, source in REQUIRED_RUNTIME_RESOURCES.items():
        destination = resources / bundled
        original = ROOT / "LLMini/Resources" / source
        require(destination.is_file() and not destination.is_symlink(),
                f"Missing or linked runtime resource: {bundled}")
        require(original.is_file() and not original.is_symlink(),
                f"Missing source runtime resource: {source}")
        maximum_bytes = 2 * 1024 * 1024
        require(destination.stat().st_size <= maximum_bytes
                and original.stat().st_size <= maximum_bytes,
                f"Oversized runtime resource: {bundled}")
        with destination.open("rb") as stream:
            bundled_bytes = stream.read(maximum_bytes + 1)
        with original.open("rb") as stream:
            source_bytes = stream.read(maximum_bytes + 1)
        require(len(bundled_bytes) <= maximum_bytes and len(source_bytes) <= maximum_bytes,
                f"Oversized runtime resource: {bundled}")
        require(bundled_bytes == source_bytes, f"Stale runtime resource: {bundled}")
        receipt[bundled] = hashlib.sha256(bundled_bytes).hexdigest()
    return receipt


def verify_bundle(app, build, signing, team, expected_update_key=None):
    info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    import base64
    require(len(base64.b64decode(info.get("LLMiniUpdatePublicKey", ""), validate=True)) == 32, "Missing update public key")
    require(expected_update_key is None or info["LLMiniUpdatePublicKey"] == expected_update_key, "Embedded update key differs from expected public key")
    require(info["CFBundleVersion"] == build, "Unexpected build version")
    require(info["LSMinimumSystemVersion"] == "15.0", "Unexpected deployment target")
    subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True)
    signatures = {name: signing_details(app / name) for name in BINARIES}
    result = subprocess.run(["codesign", "-d", "--entitlements", "-", "--xml", str(app)],
                            capture_output=True, check=True)
    entitlements = plistlib.loads(result.stdout)
    validate_signing(signatures, entitlements, signing, team)
    architecture = {name: output(["lipo", "-archs", str(app / name)]) for name in BINARIES}
    require(all(value == "arm64" for value in architecture.values()), "Non-arm64 release binary")
    minimums = {}
    for name in BINARIES:
        minimum = re.search(r"\bminos (\S+)", output(["vtool", "-show-build", str(app / name)]))
        require(minimum is not None, f"Missing deployment target: {name}")
        minimums[name] = minimum.group(1)
        version = tuple(map(int, minimum.group(1).split(".")))
        require(version + (0,) * (3 - len(version)) <= (15, 0, 0),
                f"Binary requires newer than macOS 15: {name}")
    resources = app / "Contents/Resources"
    locales = sorted(p.stem for p in resources.glob("*.lproj"))
    catalog = json.loads((ROOT / "LLMini/Localizable.xcstrings").read_text())
    expected_locales = {catalog["sourceLanguage"]}
    for entry in catalog["strings"].values():
        expected_locales.update(entry.get("localizations", {}))
    require(locales == sorted(expected_locales),
            "Missing or extra release localizations")
    require((resources / "THIRD_PARTY_NOTICES.md").read_bytes() == (ROOT / "THIRD_PARTY_NOTICES.md").read_bytes(),
            "Missing or stale third-party notices")
    require((resources / "mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib").stat().st_size > 1000,
            "Missing Metal resource")
    runtime_resources = verify_runtime_resources(app)
    source_identity = verify_source_identity(app)
    linked = output(["otool", "-L", str(app / BINARIES[0])])
    require(not list(app.rglob("*.xctest")) and "XCTest" not in linked and "Testing.framework" not in linked,
            "Test-host content in Release")
    return {"build": build, "version": info["CFBundleShortVersionString"],
            "signatureVerified": True, "signature": signing, "signatures": signatures,
            "entitlements": entitlements, "architecture": architecture,
            "minimumOS": minimums, "locales": locales,
            "runtimeResourceSHA256": runtime_resources, **source_identity}


def prepare_launch_environment(evidence):
    home = evidence / "launch-home"
    (home / "Library/Preferences").mkdir(parents=True)
    temporary = home / "tmp"
    temporary.mkdir()
    nonce = uuid.uuid4().hex
    suite = "io.github.abgitdev.llmmini.release-probe." + nonce
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(home),
           "CFFIXED_USER_HOME": str(home), "TMPDIR": str(temporary) + "/",
           "PREFLIGHT_NONCE": nonce, "PREFLIGHT_WRITE_TEST_SUITE": suite}
    for name in ("USER", "LOGNAME", "LANG", "__CF_USER_TEXT_ENCODING"):
        if name in os.environ:
            env[name] = os.environ[name]
    # CFFIXED_USER_HOME redirects Foundation stores, but modern cfprefsd still
    # resolves the real user's preferences. Block both daemon names/scopes and
    # direct preference access; only argument/registration defaults remain.
    library = owner_home() / "Library"
    require(not home.is_relative_to(library), "Smoke home must be outside the owner's Library")
    profile = evidence / "launch.sb"
    profile.write_text("\n".join([
        "(version 1)", "(allow default)", "(deny user-preference-read)", "(deny user-preference-write)",
        '(deny mach-lookup (global-name "com.apple.cfprefsd.agent") (local-name "com.apple.cfprefsd.agent")',
        ' (global-name "com.apple.cfprefsd.daemon") (local-name "com.apple.cfprefsd.daemon"))',
        '(deny file-read* file-write* (subpath ' + json.dumps(str(library / "Preferences")) + '))',
        '(deny file-write* (subpath ' + json.dumps(str(library)) + '))', ""]))
    arguments = ["-releaseSmokeNonce", nonce, "-modelLibraryRootPaths", "()",
                 "-modelLibrarySecurityScopedBookmarks", "{}", "-localLifecycleJournalEnabled", "NO",
                 "-ApplePersistenceIgnoreState", "YES"]
    prefix = ["/usr/bin/sandbox-exec", "-f", str(profile)]
    probe_info = evidence / "probe-Info.plist"
    probe_info.write_bytes(plistlib.dumps({"CFBundleIdentifier": DEVELOPMENT_BUNDLE_ID}))
    env["PREFLIGHT_BUNDLE_ID"] = DEVELOPMENT_BUNDLE_ID
    probe = evidence / "launch-probe"
    with (evidence / "launch-home-preflight.log").open("x") as log:
        subprocess.run(["/usr/bin/xcrun", "swiftc", str(ROOT / "scripts/release-launch-probe.swift"),
                        "-module-cache-path", str(evidence / "probe-module-cache"),
                        "-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", "__info_plist",
                        "-Xlinker", str(probe_info), "-o", str(probe)], cwd=ROOT,
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=60)
        subprocess.run([*prefix, str(probe), *arguments], env=env, cwd=evidence,
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=15)
        outside = subprocess.run(["/usr/bin/defaults", "read", suite, "releaseSmokeWriteProbe"],
                                 stdout=log, stderr=subprocess.STDOUT)
        require(outside.returncode == 1, "Preference isolation failed: smoke write escaped its process")
    return home, env, prefix, arguments


def prepare_acceptance_bundle(app, evidence):
    """Never execute the owner-domain artifact, even with an isolated HOME."""
    destination = evidence / "acceptance-app/LLMmini.app"
    require(not destination.exists(), "Acceptance copy already exists")
    destination.parent.mkdir()
    subprocess.run(["/usr/bin/ditto", str(app), str(destination)], check=True)
    info_path = destination / "Contents/Info.plist"
    info = plistlib.loads(info_path.read_bytes())
    info["CFBundleIdentifier"] = DEVELOPMENT_BUNDLE_ID
    info_path.write_bytes(plistlib.dumps(info))
    signature = signing_details(app)
    identity = "-" if signature["adHoc"] else next(
        (authority for authority in signature["authorities"]
         if authority.startswith("Apple Development:")), None)
    require(identity is not None, "No matching signing identity for the acceptance copy")
    result = subprocess.run(["codesign", "-d", "--entitlements", "-", "--xml", str(app)],
                            capture_output=True, check=True)
    entitlement_path = evidence / "acceptance-entitlements.plist"
    entitlement_path.write_bytes(result.stdout)
    subprocess.run(["codesign", "--force", "--sign", identity, "--options", "runtime",
                    "--timestamp=none", "--entitlements", str(entitlement_path), str(destination)], check=True)
    subprocess.run(["codesign", "--verify", "--deep", "--strict", str(destination)], check=True)
    require_development_bundle(destination)
    return destination


def isolated_launch(app, evidence):
    acceptance_app = prepare_acceptance_bundle(app, evidence)
    with protect_owner_store(evidence / "owner-store-counts.json") as store:
        result = launch_development_bundle(acceptance_app, evidence)
    result["ownerStoreCounts"] = store
    result["artifactExecutedDirectly"] = False
    result["acceptanceBundleIdentifier"] = DEVELOPMENT_BUNDLE_ID
    return result


def launch_development_bundle(app, evidence):
    require_development_bundle(app)
    home, env, prefix, arguments = prepare_launch_environment(evidence)
    reports = owner_home() / "Library/Logs/DiagnosticReports"
    baseline = diagnostic_snapshot(reports)
    write_json(evidence / "diagnostics-before.json", baseline)
    started = datetime.now(timezone.utc).isoformat()
    with (evidence / "launch.log").open("x") as log:
        process = subprocess.Popen([*prefix, str(app / BINARIES[0]), *arguments],
                                   cwd=evidence, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            elapsed = observe_launch(process, reports, baseline)
            require((home / "Library/Application Support" / DEVELOPMENT_BUNDLE_ID / "Chats.store").is_file(),
                    "Normal production store was not created in the isolated home")
        finally:
            # Address only our owned child; never quit another running LLMmini.
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        # CrashReporter may publish after process exit. Acceptance is withheld
        # through this grace interval and the final snapshot, including shutdown.
        time.sleep(3)
    after = diagnostic_snapshot(reports)
    write_json(evidence / "diagnostics-after.json", after)
    changed = changed_reports(reports, baseline)
    require(not changed, f"New or changed diagnostic reports after shutdown: {changed}")
    return {"passed": True, "pid": process.pid, "startedUTC": started,
            "observedAliveSeconds": elapsed, "requiredAliveSeconds": 10,
            "diagnosticDirectory": str(reports), "newDiagnosticReports": changed,
            "postExitGraceSeconds": 3, "isolatedHome": str(home),
            "productionServices": True, "testHostEnvironment": False,
            "persistentPreferencesBlocked": True, "modelRoots": [],
            "exitAfterObservation": process.returncode}


def bundle_manifest(app):
    manifest = {}
    for path in sorted(app.rglob("*")):
        name = str(path.relative_to(app))
        if path.is_symlink():
            require(path.resolve().is_relative_to(app.resolve()), f"Bundle symlink escapes: {name}")
            manifest[name] = {"symlink": os.readlink(path)}
        elif path.is_file():
            manifest[name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    return manifest


def update_signer(evidence):
    tool = evidence / "sign-update"
    with (evidence / "update-signing-tool.log").open("x") as log:
        subprocess.run(["nice", "-n", "20", "/usr/bin/xcrun", "swiftc",
                        str(ROOT / "scripts/sign-update.swift"), "-o", str(tool)],
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
    public = subprocess.check_output([str(tool), "public-key"], text=True).strip()
    import base64
    require(len(base64.b64decode(public, validate=True)) == 32, "Invalid release public key")
    return tool, public


def write_update_assets(app, destination, build, tool):
    archive = destination / f"LLMmini-build{build}.zip"
    signature = destination / (archive.name + ".sig")
    require(not archive.exists() and not signature.exists(), "Update assets already exist")
    subprocess.run(["/usr/bin/ditto", "-c", "-k", "--keepParent", "--norsrc", str(app), str(archive)], check=True)
    require(0 < archive.stat().st_size <= 256 * 1024 * 1024, "Update ZIP exceeds app limit")
    subprocess.run([str(tool), "sign", str(archive), str(signature)], check=True)
    manifest = {"schema": 1, "build": build, "asset": archive.name, "size": archive.stat().st_size}
    write_json(destination / "update.json", manifest)
    return {**manifest, "sha256": sha256(archive), "signature": signature.name}


def validated_update_public_key(value):
    try:
        decoded = base64.b64decode(value, validate=True)
    except (ValueError, TypeError) as error:
        raise RuntimeError("Update public key must be canonical base64 for exactly 32 bytes") from error
    require(len(decoded) == 32 and base64.b64encode(decoded).decode("ascii") == value,
            "Update public key must be canonical base64 for exactly 32 bytes")
    return value


def build_release(args, evidence):
    explicit_key = getattr(args, "update_public_key", None)
    if explicit_key is not None:
        explicit_key = validated_update_public_key(explicit_key)
    require(not output(["git", "status", "--porcelain"]), "Commit intended source changes before releasing")
    if explicit_key is None:
        tool, public_key = update_signer(evidence)
    else:
        tool, public_key = None, explicit_key
    revision = output(["git", "rev-parse", "HEAD"])
    destination = getattr(args, "output_dir", None) or ROOT / f".local/builds/Release{args.build}"
    require(not destination.exists(), f"Release destination already exists: {destination}")
    derived = owned_directory(ROOT / ".local/dd")
    if args.signing == "development":
        require(bool(args.team.strip()), "Development signing requires an explicit --team")
        if explicit_key is None:
            identities = output(["security", "find-identity", "-v", "-p", "codesigning"])
            require('"Apple Development:' in identities, "No Apple Development identity with private key; no ad-hoc fallback")
        signing = ["CODE_SIGN_IDENTITY=Apple Development", f"DEVELOPMENT_TEAM={args.team}",
                   "LLMINI_ALLOW_ADHOC=NO", "LLMINI_RELEASE_ENTITLEMENTS=LLMini/LLMini.entitlements"]
    else:
        signing = ["CODE_SIGN_IDENTITY=-", "DEVELOPMENT_TEAM=", "LLMINI_ALLOW_ADHOC=YES",
                   "LLMINI_RELEASE_ENTITLEMENTS=LLMini/LLMini-AdHoc.entitlements"]
    command = ["nice", "-n", "20", "xcodebuild", "build", "-jobs", "4", "-project", "LLMini.xcodeproj", "-scheme", "LLMini",
               "-configuration", "Release", "-derivedDataPath", str(derived),
               "-destination", "platform=macOS,arch=arm64", "-skipPackagePluginValidation",
               "-skipMacroValidation", "-onlyUsePackageVersionsFromResolvedFile", "-skipPackageUpdates",
               "ARCHS=arm64", "ONLY_ACTIVE_ARCH=YES", "CODE_SIGN_STYLE=Manual",
               "CODE_SIGNING_ALLOWED=YES", "CODE_SIGNING_REQUIRED=YES", f"LLMINI_UPDATE_PUBLIC_KEY={public_key}", *signing,
               "-resultBundlePath", str(evidence / "release.xcresult")]
    command += ["-disableAutomaticPackageResolution"]
    if getattr(args, "source_packages", None) is not None:
        command += ["-clonedSourcePackagesDirPath", str(args.source_packages)]
    write_json(evidence / "build-command.json", command)
    print(f"Building {args.build} ({args.signing}); log: {evidence / 'release.log'}", flush=True)
    env = dict(os.environ, GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="lfs.fetchexclude",
               GIT_CONFIG_VALUE_0="docs/references/**")
    with (evidence / "release.log").open("x") as log:
        subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    source = derived / "Build/Products/Release/LLMmini.app"
    receipt = verify_bundle(source, args.build, args.signing, args.team, expected_update_key=public_key)
    owned_directory(destination)
    app = destination / "LLMmini.app"
    source.rename(app)
    if getattr(args, "skip_launch", False):
        launch = {"passed": False, "skipped": True, "reason": "explicit --skip-launch", "artifactExecutedDirectly": False}
    else:
        print("Signature verified; starting the distinct-ID Release acceptance copy", flush=True)
        launch = isolated_launch(app, evidence)
    require(output(["git", "rev-parse", "HEAD"]) == revision
            and not output(["git", "status", "--porcelain"]), "Source changed during release acceptance")
    # Recheck the untouched delivery artifact after its acceptance copy finishes.
    verify_bundle(app, args.build, args.signing, args.team, expected_update_key=public_key)
    update_assets = (write_update_assets(app, destination, args.build, tool) if explicit_key is None else {
        "skipped": True, "reason": "explicit --update-public-key; update signer and update assets skipped"})
    manifest = bundle_manifest(app)
    write_json(evidence / f"release{args.build}-bundle-manifest.json", manifest)
    receipt.update({"updateAssets": update_assets, "updatePublicKey": public_key, "sourceRevision": revision, "path": str(app), "createdUTC": datetime.now(timezone.utc).isoformat(),
                    "executableSHA256": sha256(app / BINARIES[0]), "desktopReplaced": False,
                    "bundleEntries": len(manifest), "launch": launch,
                    "packagePins": json.loads((ROOT / "LLMini.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved").read_text())["pins"]})
    write_json(evidence / f"release{args.build}-artifact.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, help="Expected CFBundleVersion (does not override the project)")
    parser.add_argument("--signing", choices=("development", "adhoc"), default="adhoc")
    parser.add_argument("--team", default="", help="Team ID for optional --signing development")
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--skip-launch", action="store_true", help="Static signed delivery only; do not copy or launch an app or read owner stores")
    parser.add_argument("--update-public-key", help="Embed this canonical 32-byte base64 public key; skip Keychain lookup and update-asset signing")
    parser.add_argument("--output-dir", type=Path, help="Stage a verified Release in a new directory under .local; existing destinations are never replaced")
    parser.add_argument("--source-packages", type=Path, help="Reuse a pinned shared SourcePackages checkout")
    args = parser.parse_args()
    require(args.build.isdecimal(), "Build number must contain only digits")
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d/%H%M%S")
    evidence = args.evidence or ROOT / f".local/verification/{timestamp}-release{args.build}"
    require(not evidence.exists(), f"Evidence directory already exists: {evidence}")
    evidence = owned_directory(evidence)
    try:
        build_release(args, evidence)
    except Exception as error:
        write_json(evidence / "failed.json", {"accepted": False, "error": str(error)})
        raise


if __name__ == "__main__":
    main()
