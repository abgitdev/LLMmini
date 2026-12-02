# Thinking picker specimens

From the repository root:

```sh
python3 -I scripts/preview-thinking-picker.py \
  --before BASELINE_REVISION --output .local/verification/thinking-picker/screenshots
```

The renderer compiles the production picker file and extracts its independent
policy, numeric editor and design-token dependencies from the repository. No
runtime, model library, app services, preferences or chat store are constructed.
The before menu uses the baseline revision's actual row; composer and Settings
scaffolds reproduce the old text trigger, segmented budget and number field.
The after panels, chip, budget picker and custom editor are production views.

English and Russian specimens cover both appearances at a 304-point panel width
and a 420-point composer width. AppKit captures hidden, offscreen hosting views,
including the real native number field; it never orders a window onto the screen.
The harness also sends local key events to its own views and checks accessibility
button roles/names/press actions, read-only navigation, Return, Space, Tab, arrows,
Escape, invalid numeric input and a custom-budget commit. It never requests
Accessibility or Screen Recording access to another app.

Compiler scratch is created under `.local/DerivedData/ThinkingPickerPreview` and
removed on success or failure. PNGs and the test summary remain in the chosen
output directory/stdout. The full app's mapping/persistence tests are in
`Build290SamplingTests` and `ChatSettingsPersistenceTests`.

Gauge and memory icon coverage (no historical revision required):

```sh
python3 -I scripts/preview-thinking-picker.py --gauge-only \
  --output .local/verification/p25/screenshots
```

This mode captures every effort level, Auto, 2K/4K/8K, custom 6000/16384 and
unlimited budgets, menus, Settings and memory entry points in EN/RU light/dark.
The memory layouts use expressions extracted from the production entry points;
they are isolated specimens rather than screenshots of the installed app.
It also runs the three gauge XCTest methods extracted unchanged from
`Build290SamplingTests`, against production gauge and composer-presentation code
(only the unrelated provider factory is omitted). Use `--gauge-only --tests-only`
to run those cases without constructing an application or snapshots. The preview
uses the selected Xcode's XCTest frameworks and needs no Metal compiler.
Acquire the global `gui` lock before snapshot mode under the day task rules.
