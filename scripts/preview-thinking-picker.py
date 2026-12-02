#!/usr/bin/env python3
"""Render isolated native Thinking picker specimens; never construct app services.

Uses production SwiftUI controls and token definitions, with small source slices
for their independent dependencies. The before specimens use the supplied git
revision. Run with --output inside .local/verification; compiler scratch is removed.
Uses offscreen NSHostingView capture only: no visible windows, GUI automation,
LLMmini app launch or user store.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent.parent


def between(source, start, end):
    return source[source.index(start):source.index(end, source.index(start))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--before', help='Baseline git revision (required unless --gauge-only)')
    parser.add_argument('--gauge-only', action='store_true', help='Render gauge and memory icon coverage from current production sources')
    parser.add_argument('--tests-only', action='store_true', help='Run gauge XCTest cases without constructing an app or snapshots')
    args = parser.parse_args()
    if args.tests_only and not args.gauge_only:
        parser.error('--tests-only requires --gauge-only')
    if not args.gauge_only and not args.before:
        parser.error('--before is required unless --gauge-only')
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / '.local/verification'):
        parser.error('Output must be inside .local/verification')
    output.mkdir(parents=True, exist_ok=True)
    scratch = ROOT / '.local/DerivedData/ThinkingPickerPreview'
    scratch.mkdir(parents=True, exist_ok=False)
    try:
        design = (ROOT / 'LLMini/Views/DesignSystem.swift').read_text()
        store = (ROOT / 'LLMini/Models/Store.swift').read_text()
        engine = (ROOT / 'LLMini/Services/LLMEngine.swift').read_text()
        slices = [
            between(design, 'enum LLMiniType {', 'enum SamplingStylePreset:'),
            between(design, 'enum LLMiniUI {', 'private struct WorkspaceWallpaperEnabledKey:'),
            between(design, 'struct LLMiniSheetRow<', '/// Numeric drafts'),
            between(design, 'enum LLMiniNumericInput {', '    /// Only slider actions snap;') + '}\n',
            between(design, 'struct LLMiniNumberField:', '/// Tabular read-out'),
            between(design, 'struct LLMiniSegmentedControl<', 'enum LLMiniModeControlMetrics').replace('.llminiUnavailable(!item.isEnabled)', ''),
            between(store, 'enum ReasoningStrength:', '/// The mutually-exclusive'),
            between(engine, 'enum ReasoningBudgetPolicy {', '    static func agentTokens(') + '}\n',
        ]
        if not args.gauge_only:
            baseline = subprocess.check_output(['git', 'show', args.before + ':LLMini/Views/ComposerModelControl.swift'], cwd=ROOT, text=True)
            slices.append(between(baseline, 'private struct ThinkingMenuRow:', 'struct ComposerThinkingControl:').replace('private struct', 'struct'))
        # Exact production expressions, surrounded only by static layout scaffolds.
        if args.gauge_only:
            content = (ROOT / 'LLMini/Views/ContentView.swift').read_text()
            memory = (ROOT / 'LLMini/Views/StructuredMemoryFactsView.swift').read_text()
            approval = (ROOT / 'LLMini/Views/AgentControls.swift').read_text()
            composer = (ROOT / 'LLMini/Views/ComposerModelControl.swift').read_text()
            presentation = between(composer, 'enum ComposerThinkingPresentation:', 'struct ComposerThinkingControl:')
            presentation = presentation.replace(between(presentation, '    static func make(', '    var stateLabel:'), '')
            tests = (ROOT / 'LLMiniTests/Build290SamplingTests.swift').read_text()
            gauge_tests = between(tests, '    func testThinkingGaugeStrengthsAndComposerPresentation()', '    func testNonpositiveCustomReasoningInput')
            slices += [
                'import XCTest\n' + presentation,
                'final class GaugeMappingTests: XCTestCase {\n' + gauge_tests + '}\n',
                'struct MemoryEntrySpecimen: View { var body: some View { ' +
                between(content, 'Label("Memory…",', '\n') + ' } }',
                'struct MemoryUnavailableSpecimen: View { var body: some View { ' +
                between(memory, 'ContentUnavailableView("Memory is unavailable",', '\n            }') + ' } }',
                'struct MemoryApprovalSymbols { enum Scope { case structuredMemoryMutation, projectMemoryMutation, fileMutation, computerUse, gitRead, gitMutation, commandExecution, mcpExecution, scheduledTask }; struct Request { let scope: Scope }; let request: Request; ' +
                between(approval, 'private var scopeSymbol: String {', '\n}\n').replace('private var scopeSymbol', 'var scopeSymbol') + ' }',
            ]
        dependency = scratch / 'Dependencies.swift'
        dependency.write_text('import SwiftUI\nimport AppKit\n' + '\n'.join(slices))
        # Build ordinary .strings bundles so the native renderer uses real catalog
        # translations (including dynamic String(localized:) calls) for RU too.
        catalog = json.loads((ROOT / 'LLMini/Localizable.xcstrings').read_text())
        for language in ['en', 'ru']:
            folder = scratch / (language + '.lproj')
            folder.mkdir()
            lines = []
            for key, entry in catalog['strings'].items():
                unit = entry.get('localizations', {}).get(language, {}).get('stringUnit', {})
                value = unit.get('value', key)
                lines.append(json.dumps(key, ensure_ascii=False) + ' = ' + json.dumps(value, ensure_ascii=False) + ';')
            (folder / 'Localizable.strings').write_text('\n'.join(lines))
        binary = scratch / 'preview'
        test_flags = []
        if args.gauge_only:
            platform = Path(subprocess.check_output(['xcrun', '--sdk', 'macosx', '--show-sdk-platform-path'], text=True).strip()) / 'Developer'
            frameworks, libraries = platform / 'Library/Frameworks', platform / 'usr/lib'
            test_flags = ['-F', str(frameworks), '-I', str(libraries), '-L', str(libraries),
                          '-Xlinker', '-rpath', '-Xlinker', str(frameworks),
                          '-Xlinker', '-rpath', '-Xlinker', str(libraries)]
        subprocess.run(['xcrun', 'swiftc', '-parse-as-library', '-swift-version', '5', '-strict-concurrency=complete',
                        '-target', 'arm64-apple-macosx15.0', '-module-cache-path', str(scratch / 'ModuleCache'), str(dependency),
                        str(ROOT / 'LLMini/Views/ThinkingPicker.swift'),
                        str(ROOT / 'Tools/ThinkingPickerPreview/Preview.swift'),
                        *([str(ROOT / 'Tools/ThinkingPickerPreview/GaugeSpecimens.swift')] if args.gauge_only else []),
                        *(['-D', 'GAUGE_SPECIMENS'] if args.gauge_only else []), *test_flags, '-o', str(binary)], check=True)
        if args.gauge_only:
            subprocess.run([str(binary), '--gauge-tests'], check=True)
            if args.tests_only:
                return
        for language in ['en', 'ru']:
            subprocess.run([str(binary), str(output), language, '-AppleLanguages', '(' + language + ')'], check=True)
    finally:
        shutil.rmtree(scratch)


if __name__ == '__main__':
    main()
