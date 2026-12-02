#!/usr/bin/env python3
"""Inspect the signed Release bundle without launching it or accessing user data."""

import argparse
import hashlib
import json
from pathlib import Path
import plistlib
import re
import struct
import subprocess
import zipfile


BINARIES = (
    "Contents/MacOS/LLMmini",
    "Contents/MacOS/LLMiniGitSandboxHelper",
    "Contents/MacOS/LLMiniUpdateHelper",
    "Contents/Frameworks/llama.framework/Versions/A/llama",
)
AUDIO = "com.apple.security.device.audio-input"
LIBRARY_VALIDATION = "com.apple.security.cs.disable-library-validation"
HOOK = re.compile(r"ForTesting|forTesting|simulateSaveFailure|simulatedSaveFailure|injectedSaveFailure|"
                  r"realCompactPreparedInputObserver|realMLXAgentPassObserver|"
                  r"GGUFPrefixTraceRecord|llmmini\.raw-protocol\.v1")
SWITCH = re.compile(r"LLMINI_(?:TEST_[A-Z_]+|USER_SHELL_IN_TESTS|RAW_PROTOCOL_TRACE|GGUF_PREFIX_TRACE|"
                    r"PROCESS_(?:LIFECYCLE|UPDATE_FULL)[A-Z_]*)")
# These source-compatible parameters have no storage/callback/override use in
# Release. OptimizedAuditTests exercise non-default values, throwing callbacks
# and EIO to prove they cannot affect a Release operation.
INERT_SIGNATURES = (
    "WorkspacePathPolicy.init(rootURL:fileManager:_directorySyncErrorForTesting:_afterCommitForTesting:)",
    "WorkspacePathPolicy.createFileExclusively(at:data:_beforeCommitForTesting:)",
    "WorkspacePathPolicy.overwriteFile(at:data:expectedIdentity:_beforeCommitForTesting:)",
    "WorkspacePathPolicy.enumerateRecursively(at:maximumEntries:maximumDepth:skipHidden:skipUnreadableDirectories:excludedDirectoryNames:excludedRelativePaths:_maximumResolvedSymbolicLinkTargetComponentsForTesting:)",
    "WorkspaceDigestObserver.capture(policy:maximumEntries:maximumDepth:excludedDirectoryNames:excludedRelativePaths:includeFileContents:maximumHashedContentBytes:_beforeCoherenceCheckForTesting:_maximumResolvedSymbolicLinkTargetComponentsForTesting:)",
    "PersistentMemoryStore.init(globalRootURL:_beforeSaveCommitForTesting:_directorySyncErrorForTesting:_maximumCachedProjectPoliciesForTesting:)",
)

# These two machine-independent macOS locations are not build-host identities.
# SDK/toolchain paths under /Applications, /Library/Developer, /System and /usr
# are also permitted. Explicit source/build/checkouts roots are always rejected.
SHARED_HOME = "/Users/Shared"
HOST_PATH = re.compile(r'/(?:Users|Volumes)/[^/\x00\r\n\t"<>\\]+')


def host_path_matches(data, roots):
    """Find literal paths in binary data, including UTF-16 and names with spaces."""
    matches = set()
    for encoding in ("utf-8", "utf-16-le", "utf-16-be"):
        for prefix in ("/Users/", "/Volumes/", *roots):
            encoded = prefix.encode(encoding)
            start = 0
            while (offset := data.find(encoded, start)) >= 0:
                start = offset + len(encoded)
                if prefix in roots:
                    matches.add((offset, encoding, prefix))
                    continue
                # A macOS directory component is bounded by NAME_MAX. Include
                # enough context for a multibyte component and its firmlink.
                system = "/System".encode(encoding)
                context = data[max(0, offset - len(system)):offset]
                text = data[offset:offset + 2048].decode(encoding, errors="ignore")
                match = HOST_PATH.match(text)
                if not match:
                    continue
                path = match[0]
                if path == SHARED_HOME:
                    continue
                if path == "/Volumes/Data" and context.endswith(system):
                    continue
                matches.add((offset, encoding, path))
    return sorted(matches)


def audit_host_paths(app, roots):
    """Scan every regular payload, not just the four known executable paths."""
    roots = sorted({str(path) for root in roots for path in
                    (Path(root).absolute(), Path(root).resolve())})
    findings, errors = [], []
    payloads = 0
    overlap = max(4096, *(len(root.encode("utf-16-le")) + 32 for root in roots))

    def record(name, data, base=0, stop=None):
        for offset, encoding, prefix in host_path_matches(data, roots):
            if stop is not None and offset >= stop:
                continue
            findings.append({"file": name, "offset": base + offset,
                             "encoding": encoding, "prefix": prefix})

    def scan(name, stream):
        nonlocal payloads
        payloads += 1
        tail, position = b"", 0
        while chunk := stream.read(64 * 1024):
            combined = tail + chunk
            # Defer the incomplete suffix until the next chunk (or EOF), so
            # an allowed /Users/Shared split at the boundary stays allowed.
            record(name, combined, position - len(tail), len(combined) - overlap)
            position += len(chunk)
            tail = combined[-overlap:]
        record(name, tail, position - len(tail))

    def structured(name, data):
        try:
            value = plistlib.loads(data)
        except (ValueError, plistlib.InvalidFileException):
            try:
                value = json.loads(data)
            except (ValueError, UnicodeError):
                return

        def visit(value):
            if isinstance(value, str):
                record(name + " (decoded metadata)", value.encode())
            elif isinstance(value, bytes):
                record(name + " (decoded data)", value)
            elif isinstance(value, dict):
                for key, child in value.items():
                    visit(key)
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)
        visit(value)

    for path in sorted(app.rglob("*")):
        name = path.relative_to(app).as_posix()
        try:
            if path.is_symlink():
                record(name + " (symlink)", str(path.readlink()).encode())
                if not path.resolve(strict=True).is_relative_to(app.resolve()):
                    errors.append(name + ": resource symlink escapes the application")
                continue
            if not path.is_file():
                continue
            with path.open("rb") as stream:
                scan(name, stream)
            if path.suffix in {".plist", ".json"}:
                structured(name, path.read_bytes())
            # Runtime wheels are shipped resources too. Scan their uncompressed
            # payloads without extracting files or executing package code.
            if zipfile.is_zipfile(path):
                with zipfile.ZipFile(path) as archive:
                    for member in archive.infolist():
                        if member.is_dir():
                            continue
                        member_name = name + "!" + member.filename
                        with archive.open(member) as stream:
                            scan(member_name, stream)
                        if Path(member.filename).suffix in {".plist", ".json"}:
                            structured(member_name, archive.read(member))
        except (OSError, ValueError, zipfile.BadZipFile) as error:
            errors.append(name + ": cannot complete host path audit: " + str(error))

    # Chunk overlap, encoding probes and decoded metadata may observe a path
    # more than once; keep deterministic individual findings for review.
    findings = [dict(row) for row in sorted({tuple(row.items()) for row in findings})]
    errors += [row["file"] + ": host path " + repr(row["prefix"])
               + " (" + row["encoding"] + ", byte " + str(row["offset"]) + ")" for row in findings]
    return {"roots": roots, "payloadsScanned": payloads,
            "findings": findings, "errors": sorted(set(errors))}


def command(arguments, *, data=None):
    result = subprocess.run(arguments, input=data, capture_output=True, check=True)
    return result.stdout.decode("utf-8", errors="replace")


def allowed_inert_signature(line):
    normalized = line.replace("PersistentMemoryStore.__allocating_init(", "PersistentMemoryStore.init(")
    remaining = normalized
    for signature in INERT_SIGNATURES:
        remaining = remaining.replace(signature, "")
    return remaining != normalized and HOOK.search(remaining) is None


def embedded_info(path):
    """Read the generated tool Info.plist from a little-endian Mach-O section."""
    data = path.read_bytes()
    if struct.unpack_from("<I", data)[0] != 0xFEEDFACF:
        raise ValueError("Expected a thin arm64 Mach-O: " + str(path))
    offset = 32
    for _ in range(struct.unpack_from("<I", data, 16)[0]):
        command_id, command_size = struct.unpack_from("<II", data, offset)
        if command_id == 0x19:  # LC_SEGMENT_64
            for index in range(struct.unpack_from("<I", data, offset + 64)[0]):
                section = offset + 72 + index * 80
                name = data[section:section + 16].rstrip(b"\0")
                segment = data[section + 16:section + 32].rstrip(b"\0")
                if (segment, name) == (b"__TEXT", b"__info_plist"):
                    _, size, file_offset = struct.unpack_from("<QQI", data, section + 32)
                    return plistlib.loads(data[file_offset:file_offset + size].rstrip(b"\0"))
        offset += command_size
    raise ValueError("Missing embedded helper Info.plist: " + str(path))


def audit(app, adhoc=False, *, source_roots=(), derived_data_roots=(), package_roots=()):
    errors, binaries = [], {}
    roots = [Path(__file__).resolve().parents[1], *source_roots, *derived_data_roots, *package_roots]
    # Ordinary Xcode products live at DERIVED_DATA/Build/Products/CONFIG/App.app.
    # Copied or archived products can supply their original roots explicitly.
    roots += [parent.parent for parent in app.parents if parent.name == "Build"]
    paths = audit_host_paths(app, roots)
    errors.extend(paths["errors"])
    info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    versions = {key: info[key] for key in ("CFBundleShortVersionString", "CFBundleVersion")}
    command(["codesign", "--verify", "--deep", "--strict", str(app)])
    for relative in BINARIES:
        path = app / relative
        result = subprocess.run(["codesign", "-dvv", "--requirements", "-", str(path)],
                                capture_output=True, check=True)
        signature = (result.stdout + result.stderr).decode("utf-8", errors="replace")
        if not re.search(r"flags=.*\([^)]*runtime", signature):
            errors.append(relative + ": missing hardened runtime")
        raw = subprocess.run(["codesign", "-d", "--entitlements", "-", "--xml", str(path)],
                             capture_output=True, check=True).stdout
        entitlements = plistlib.loads(raw) if raw.strip() else {}
        expected = {AUDIO: True} if relative == BINARIES[0] else {}
        if adhoc and relative == BINARIES[0]:
            expected[LIBRARY_VALIDATION] = True
        if entitlements != expected:
            errors.append(relative + ": unexpected entitlements " + repr(entitlements))
        symbols = command(["xcrun", "nm", "-j", str(path)])
        symbols = command(["xcrun", "swift-demangle", "--simplified"], data=symbols.encode())
        strings = command(["strings", "-a", str(path)])
        # Swift symbol names also appear in the string table. Demangle those
        # before applying the same narrow compatibility-signature exceptions.
        strings = command(["xcrun", "swift-demangle", "--simplified"], data=strings.encode())
        retained = set()
        for line in (symbols + "\n" + strings).splitlines():
            if HOOK.search(line):
                if allowed_inert_signature(line):
                    retained.add(line.strip())
                else:
                    errors.append(relative + ": test hook " + line.strip())
            if SWITCH.search(line):
                errors.append(relative + ": test environment switch " + line.strip())
        linked = command(["otool", "-L", str(path)])
        if "XCTest.framework" in linked or "Testing.framework" in linked:
            errors.append(relative + ": test framework linked")
        binaries[relative] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                              "entitlements": entitlements, "signature": signature,
                              "inertCompatibilitySymbols": sorted(retained)}
        if relative in BINARIES[1:3]:
            helper_info = embedded_info(path)
            helper_versions = {key: helper_info.get(key) for key in versions}
            binaries[relative]["versions"] = helper_versions
            if helper_versions != versions:
                errors.append(relative + ": version/build differs from app: " + repr(helper_versions))
    if list(app.rglob("*.xctest")):
        errors.append("Release bundle contains a test bundle")
    return {"app": str(app), "versions": versions, "binaries": binaries,
            "hostPaths": paths, "errors": sorted(set(errors))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("--adhoc", action="store_true", help="inspect an explicitly ad-hoc signed build")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source-root", type=Path, action="append", default=[],
                        help="additional original source root for a copied artifact")
    parser.add_argument("--derived-data-root", type=Path, action="append", default=[],
                        help="original derived-data root when it cannot be inferred from the app path")
    parser.add_argument("--package-checkout-root", type=Path, action="append", default=[],
                        help="additional original package cache outside the other build roots")
    arguments = parser.parse_args()
    result = audit(arguments.app.resolve(), arguments.adhoc, source_roots=arguments.source_root,
                   derived_data_roots=arguments.derived_data_root, package_roots=arguments.package_checkout_root)
    text = json.dumps(result, indent=2) + "\n"
    if arguments.output:
        arguments.output.write_text(text)
    print(text)
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
