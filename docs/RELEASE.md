# Release verification

Build the checked-in project using the Release command in
[Building from source](BUILDING.md).
The app and its two helper executables use hardened runtime. Verify an artifact
without launching it:

```sh
python3 -I scripts/check-release-hygiene.py --adhoc .local/builds/release/Build/Products/Release/LLMmini.app
python3 -I scripts/test-release-launch-policy.py
```

The bundle check verifies strict signatures, hardened runtime, entitlement
contents, absence of test bundles/frameworks, and test-hook symbols/strings.
It records each binary's digest and designated requirement. It does not change
signing identities or authorize publication.

Every regular bundle payload is also inspected for absolute build-host paths,
including nested frameworks/bundles, Metal libraries, UTF-16 and decoded
plist/JSON metadata, and compressed runtime-wheel resources. Relative framework
aliases are checked without following them outside the app. The checker rejects
user homes and volume identities, the source root containing the checker, and
derived data inferred from the ordinary `Build/Products` layout. For a copied
or archived artifact, supply its original roots with `--source-root`,
`--derived-data-root` and `--package-checkout-root` (each can be repeated).

Machine-independent system/SDK locations under `/System`, `/usr`,
`/Library/Developer` and `/Applications/Xcode.app` are allowed, as are the macOS
shared directory `/Users/Shared` and firmlink root `/System/Volumes/Data`.
User/volume paths beneath that firmlink are rejected. An explicitly supplied
build root is rejected even if it is under an otherwise permitted location.

Release compiler settings map checkout, derived-data and package roots to
readable relative `Project`, `Build`, `Dependencies` and package prefixes.
The local package manifests apply matching macOS Release-only mappings.
Swift 5 targets also use concise diagnostic file identifiers. Shipped Mach-O
files have debugging symbol records stripped after dSYM generation; their
separate dSYMs remain available for local debugging. Debug builds keep physical
source locations.

The Swift compiler's `-file-prefix-map` does not rewrite explicit `#filePath`
literals. The pinned local OpenComputerUse library therefore bundles its
byte-identical cursor reference image, preserves the main-bundle override and
uses the source-tree image fallback only in Debug. Release no longer depends on
the developer's checkout for that image. The library snapshot, image hashes and
local changes are recorded in its provenance manifest.

The source configuration defaults to ad-hoc signing with an empty Team ID.
For a certificate-signed build, select `LLMini/LLMini.entitlements` through
`LLMINI_RELEASE_ENTITLEMENTS`, provide the signing identity and team locally,
and omit `--adhoc` from the bundle check.

## Release assets

`scripts/release.py --build N` leaves the verified app in `.local/builds/ReleaseN/`
with the update archive `LLMmini-buildN.zip`, its detached signature
`LLMmini-buildN.zip.sig` and `update.json`. Make the installer for people who
download the app from that same app:

```sh
python3 -I scripts/make-dmg.py .local/builds/ReleaseN/LLMmini.app
python3 -I scripts/test-make-dmg.py
```

It writes `LLMmini-<version>.dmg` (the version is the app's
`CFBundleShortVersionString`) next to the app: `LLMmini.app` and an
`Applications` link on a compressed HFS+ volume named LLMmini. It refuses an app
whose signature does not verify, checks the image with `hdiutil verify`, mounts
it read-only once to verify the copied app's signature again, and prints the
image's size and SHA-256. It never signs, notarizes or replaces an existing
image, and it leaves no staging folder or mounted image behind. The test builds
a small ad-hoc signed app of its own and needs `hdiutil` but not a real build.

Upload the four files, `LLMmini-<version>.dmg`, `LLMmini-buildN.zip`,
`LLMmini-buildN.zip.sig` and `update.json`, to one public GitHub Release and put
the image's SHA-256 in the release notes. The app reads only the latest
release, and it rejects a release in which any asset is larger than 256 MiB
(`AppUpdateLimits.archive`), so the script refuses a larger image. The image
gets a new SHA-256 each time it is made, even from the same app.

Put the update text in the GitHub release description. The generated
`update.json` contains the schema number, build number, ZIP file name and ZIP
byte count.

The signed app contains `Contents/Resources/source-identity.json`, which records
the source revision and a SHA-256 fingerprint of the selected build inputs.
Release verification compares both values with the build checkout. The updater
authenticates the ZIP with its embedded Ed25519 public key.

Build 2 was made before the VirusTotal link for its disk image could be written
into the README. The build-time commit therefore differs from the release
commit in one line: its README has 64 zeroes in place of the SHA-256 in the
VirusTotal link. Parent, message, author, committer and dates are the same, so
the build-time commit can be reconstructed from the release commit, and the
recorded fingerprint of the build inputs can be checked against the release
tree.

## Entitlements

| Binary/configuration | Entitlements | Required by |
| --- | --- | --- |
| App, certificate signing | `com.apple.security.device.audio-input = true` | `SpeechDictation.swift`: `AVAudioEngine.inputNode` captures microphone audio for dictation. |
| App, default ad-hoc signing | Audio input, plus `com.apple.security.cs.disable-library-validation = true` | Ad-hoc code has no team identity with which hardened runtime can validate the embedded `llama.framework`. |
| Git sandbox helper | Empty dictionary | `main.swift` executes approved Git/command operations with explicit process sandbox policies; it needs no hardened-runtime exceptions. |
| Update helper | Empty dictionary | `UpdateTransaction.swift` validates and replaces an update, and `main.swift` reopens it through LaunchServices. It needs no hardened-runtime exceptions. |
| Embedded llama framework | Empty dictionary | Native GGUF/Metal execution requires no process entitlement exception. |
| Explicit optimized acceptance host only | Audio input, library-validation exception for ad-hoc signing, and injected `com.apple.security.get-task-allow = true` | XCTest debugger attachment in `OptimizedTests`, with `CODE_SIGN_INJECT_BASE_ENTITLEMENTS=YES`; distribution Release disables base-entitlement injection. |

Certificate-signed distribution builds retain library validation. Distribution
binaries do not need `get-task-allow`, CPU JIT, unsigned executable memory, executable-memory
protection exceptions or dyld environment exceptions. Metal shader compilation
uses the Metal APIs and is not a reason to grant CPU JIT entitlements.

App Sandbox is disabled because approved project commands run developer tools,
including `xcrun`, which cannot operate in an inherited App Sandbox. Built-in
file tools use `WorkspacePathPolicy`; process operations retain their explicit
approval and sandbox policies. Network client/server entitlements apply to App
Sandbox and are unnecessary for these unsandboxed executables. Accessibility,
screen capture and speech permissions are requested through their respective
system APIs and usage descriptions.

## Test isolation

Run optimized acceptance from the repository root with the dedicated configuration:

```sh
mkdir -p .local/verification
xcodebuild test \
  -project LLMini.xcodeproj -scheme LLMiniReleaseAcceptance \
  -configuration OptimizedTests \
  -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath .local/builds/optimized-tests \
  -resultBundlePath .local/verification/optimized-acceptance.xcresult \
  -parallel-testing-enabled NO \
  -onlyUsePackageVersionsFromResolvedFile -skipPackageUpdates \
  -skipPackagePluginValidation -skipMacroValidation \
  ENABLE_TESTABILITY=YES CODE_SIGN_INJECT_BASE_ENTITLEMENTS=YES \
  ARCHS=arm64 ONLY_ACTIVE_ARCH=YES
```

Use a new result-bundle path for each run. `OptimizedTests` uses the development
bundle namespace and supplies `LLMINI_RELEASE_ACCEPTANCE`, testability and
base-entitlement injection for the test host. Debug and these explicitly compiled
acceptance hosts can request isolation before XCTest injection. These are test build
options; an ordinary Release recognizes only a loaded XCTest runtime, and
environment flags alone cannot change its startup. Release keeps no mutable engine test seams, fault-injection
storage, acceptance trace sink or MTP testing SPI. A few compatibility parameters
remain in internal method signatures and are ignored in Release. The optimized
acceptance target passes non-default fault codes, throwing callbacks and
capacity/traversal overrides to verify this behavior.
