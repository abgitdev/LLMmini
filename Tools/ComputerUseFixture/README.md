# Harmless native Computer Use target

Build `main.swift` as a standalone arm64 AppKit executable inside a private
`.local` app bundle. Its `CFBundleIdentifier` must be
`io.github.abgitdev.llmmini.computer-use-fixture`; use a distinct executable and bundle
from the LLMmini test host. A same-process target or a second LLMmini bundle is
rejected by the production Computer Use policy.

Launch the fixture app with:

```text
--receipt-directory <existing canonical directory under repository .local>
--nonce <fresh 1–64 character ASCII letters/digits/hyphens>
```

The receipt directory must exist. Each nonce owns exactly one
`fixture-<nonce>.json`, and startup refuses an existing receipt. The fixture
rewrites only its own bounded receipt as AppKit actions occur. There is no
network, shell, IPC command endpoint, model, database, or production-data access.
An independent two-hour hard expiry stops the disposable process even if its
controlling host disappears or the application run loop stops responding.

The main window title includes the nonce. `Increment primary counter` is the
harmless action target; `Fixture text value` is a normal text field. The target
records actual AppKit counter actions and independently observed text changes,
along with PID, launch date, window IDs and a bounded chronological event list.
Text changes are polled because an external AX set-value need not generate the
same delegate notification as keyboard editing.

The application menu has a standard Command-Q Quit action. Its independent
receipt records `quit-menu-action` followed by `terminating`; external cleanup
termination records only `terminating`. The opt-in
`PhysicalComputerAppQuitAcceptanceTests/testNativeQuitTargetsOnlyOwnedFixtureAndNeverRelaunchesIt`
uses this distinction to verify one real native quit, terminal re-observation,
no relaunch and an unchanged controlling host. Set `LLMINI_COMPUTER_NATIVE_QUIT=1`,
`LLMINI_TEST_HOST=1`, `LLMINI_MATRIX_EXCLUSIVE_HOST=1`,
`LLMINI_COMPUTER_FIXTURE_APP` and `LLMINI_COMPUTER_EVIDENCE_ROOT` to fresh canonical
repository `.local` paths. The test launches its own fixture and refuses if
another fixture process is already running. It does not request OS permissions.

Two explicit fixture controls permit target-boundary verification. `Create
secondary window` opens a second window. `Move primary control to secondary`
reparents the original button while preserving its screen rectangle; a correct
AX membership check must reject an old snapshot even though the button's role,
title and screen frame can still match. This control itself never increments
either counter.

TCC Screen Recording and Accessibility grants belong to the controlling test
host, not this target. Obtain them only through explicit native permission UI.
Do not reset system permissions or touch the installed app's grants. A second
host process proves restart only when the prior host has exited and the same
signed test-host identity is reused. Keep the fixture alive for host-restart
reselection; restart the fixture separately to verify stale target rejection.

All generated app bundles, receipts, screenshots and durable acceptance stores
belong under repository `.local`. The fixture is a test target, not a shipping
LLMmini feature.

Add `--calculator` after the nonce to expose a small independent button
calculator. Each press destroys and recreates its display and buttons in a
changed traversal order. The bounded receipt records `calculatorPresses` and
`calculatorDisplay` from the actual AppKit actions. The opt-in
`PhysicalComputerAppQuitAcceptanceTests/testNativeCalculatorButtonsRecreateAndReturnVerified84WithoutModel`
uses the production backend with no model or injected native worker. Set
`LLMINI_COMPUTER_NATIVE_CALCULATOR=1` plus the same host, fixture and evidence
variables as the native Quit case. Existing OS grants are required; the test
never requests or changes permissions.
