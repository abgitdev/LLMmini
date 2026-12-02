# Building from source

Use an Apple Silicon Mac running macOS 15 or later, Xcode with a Swift toolchain
supporting `swift-tools-version: 6.3;(experimentalCGen)`, Python 3 and ripgrep
(`rg`). Open the checked-in `LLMini.xcodeproj`; XcodeGen is optional and is not
needed for a normal build.

The repository contains local `LocalMLXLM`, `LocalTokenizers`, `mlx-swift`,
`OpenComputerUse` and `SwiftTerm` packages and the pinned arm64
`Vendor/llama.framework`. Preserve these sources and resources. Remote Swift
dependencies are pinned in
`LLMini.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved`.
A clean checkout needs network access to those repositories or a complete
matching Xcode SourcePackages cache.

From the repository root, build Release with:

```sh
xcodebuild build \
  -project LLMini.xcodeproj -scheme LLMini -configuration Release \
  -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath .local/builds/release \
  -onlyUsePackageVersionsFromResolvedFile -skipPackageUpdates \
  -skipPackagePluginValidation -skipMacroValidation \
  ARCHS=arm64 ONLY_ACTIVE_ARCH=YES
```

The app is produced at
`.local/builds/release/Build/Products/Release/LLMmini.app`. The default Release
configuration uses hardened ad-hoc signing (`-`) without a developer account or
Team ID. It enables hardened runtime with microphone access and disabled library
validation so the embedded framework can load without a Team ID. Both helpers
have empty entitlements; the app is unsandboxed. Building does not publish or
notarize the app.

`scripts/release.py` makes a verified Release (see `--help` for its required
options): it embeds the update public key, checks the signed bundle, launches an
isolated copy, and writes the signed update archive and `update.json`.
`scripts/make-dmg.py` then makes the installer `LLMmini-<version>.dmg` from that
app. [Release verification](RELEASE.md) lists the release assets. An
ordinary source build has no update public key: it cannot authenticate updates,
so quit and replace it by hand, keeping the data locations listed in
[Uninstall](UNINSTALL.md#where-llmmini-keeps-data).

The bundled Git/command helper runs as your user and has no Developer ID
requirement or privileged installation. The in-app updater supports ad-hoc
builds: approved code signatures stay pinned through installation and rollback,
and entitlements cannot expand. Certificate-signed builds retain the running
app's designated requirement and exact signing certificate. These checks do not
notarize the app or confer Gatekeeper approval.

An existing pinned package cache can be selected by adding
`-clonedSourcePackagesDirPath /path/to/SourcePackages`. Add
`-disableAutomaticPackageResolution` only when that cache is complete. To build
an unsigned development app, use `-configuration Debug`, a separate derived-data
directory, and `CODE_SIGNING_ALLOWED=NO`. Ad-hoc rebuilds can require macOS
permissions to be granted again.

The app and helpers inherit their version/build numbers from the project-level
settings in `project.yml` and the checked-in Xcode project. The vendor framework
retains its own upstream version. For dependency updates and binary provenance,
see [Vendor/README](../Vendor/README.md) and
[THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES.md). Optional Python runtimes require
their separate installation and consent in the app.

## Verification

The `LLMini` scheme contains the Debug tests. Select focused classes with
`-only-testing:LLMiniTests/ClassName`; model and physical acceptance tests require
their documented opt-in fixtures. The `LLMiniReleaseAcceptance` scheme runs the
optimized acceptance target with the separate `OptimizedTests` configuration:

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

Use a new result-bundle path for each run. `OptimizedTests` selects the development
bundle namespace, enables `LLMINI_RELEASE_ACCEPTANCE` and testability, and permits
XCTest attachment through injected test-host entitlements. Do not substitute
`-configuration Release`: distribution builds use the ordinary command above.
The small-context tile test exports its PNG only when
`TEST_RUNNER_LLMINI_CONTEXT_TILE_EVIDENCE` names an explicit output directory.

Physical tests require explicit opt-in and local fixtures. Set the test-specific
package variable or `LLMINI_TEST_MODELS_ROOT` to an absolute directory containing
the registered model packages; media tests also require their input path
variables. Unconfigured physical tests skip with an explanation. No model
downloads are performed by these tests.

```sh
python3 -I scripts/localization.py audit
python3 -I scripts/check-third-party-notices.py
python3 -I scripts/check-release-hygiene.py --adhoc .local/builds/release/Build/Products/Release/LLMmini.app
```

[Release verification](RELEASE.md) describes entitlements, hardened runtime
and test-hook checks. Historical report tools require their original reports
and are not dependencies of an ordinary app build.
