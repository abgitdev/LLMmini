import Foundation
import XCTest
@testable import LLMini

final class AppIntroductionTests: XCTestCase {
    @MainActor func testFirstVisiblePresentationIsConsumedBeforeShowingAndNeverRepeats() {
        let defaults = MemoryOnlyTestDefaults()
        let first = AppIntroduction(defaults: defaults, existingInstallation: false)
        XCTAssertEqual(first.state, .pending)
        XCTAssertFalse(first.claimAutomatic(eligible: false))
        // A background launch may create stores before the first visible launch.
        let reopened = AppIntroduction(defaults: defaults, existingInstallation: true)
        XCTAssertEqual(reopened.state, .pending)
        XCTAssertTrue(reopened.claimAutomatic(eligible: true))
        XCTAssertEqual(defaults.string(forKey: AppIntroduction.preferenceKey), "consumed")
        XCTAssertFalse(reopened.claimAutomatic(eligible: true), "Another window cannot claim the same presentation")
        reopened.dismissed()
        XCTAssertFalse(reopened.claimAutomatic(eligible: true))
        XCTAssertFalse(AppIntroduction(defaults: defaults, existingInstallation: false).claimAutomatic(eligible: true), "Erasing chats does not erase this flag")
    }
    @MainActor func testUpgradesSkipAutomaticAndReplayDoesNotResetConsumption() {
        let defaults = MemoryOnlyTestDefaults()
        let upgraded = AppIntroduction(defaults: defaults, existingInstallation: true)
        XCTAssertEqual(upgraded.state, .consumed)
        XCTAssertFalse(upgraded.claimAutomatic(eligible: true))
        XCTAssertTrue(upgraded.claimReplay())
        XCTAssertFalse(upgraded.claimReplay())
        upgraded.dismissed()
        XCTAssertTrue(upgraded.claimReplay())
        upgraded.dismissed()
        XCTAssertFalse(AppIntroduction(defaults: defaults, existingInstallation: false).claimAutomatic(eligible: true))
    }
    func testEveryAutomaticPresentationConditionIsRequired() {
        let eligible = IntroductionEligibility(interactiveWindow: true, activeScene: true, idle: true,
            unobstructed: true, lifecycleEnabled: true, testHost: false)
        XCTAssertTrue(eligible.canPresent)
        for key in [\IntroductionEligibility.interactiveWindow, \.activeScene, \.idle, \.unobstructed, \.lifecycleEnabled] {
            var blocked = eligible; blocked[keyPath: key] = false; XCTAssertFalse(blocked.canPresent)
        }
        var testHost = eligible; testHost.testHost = true; XCTAssertFalse(testHost.canPresent)
    }
    func testEveryAppLanguageHasACompleteIntroductionThatQuotesControlsAsTheAppShowsThem() throws {
        func table(_ name: String, _ language: String) throws -> [String: String] {
            let path = try XCTUnwrap(Bundle.main.path(forResource: name, ofType: "strings", inDirectory: nil, forLocalization: language), language)
            return try XCTUnwrap(NSDictionary(contentsOfFile: path) as? [String: String], language)
        }
        let english = try table("Introduction", "en")
        XCTAssertEqual(english.count, 63)
        let used = Set(IntroductionPage.all.flatMap { [$0.title] + $0.lines } + ["Open in Settings", "Back", "Skip", "Next", "Done", "Page %d of %d",
            "This Mac has %@ of installed RAM.", "Selected model: %@ (%@ on disk).", "No model selected. Choose one in Models to see its size.",
            "Model size on disk is only part of its RAM use.", "A large model with little free RAM can slow down or pause.",
            "Its size on disk is smaller than installed RAM. Running it also needs working memory.",
            "Its size on disk meets or exceeds installed RAM. Running it also needs working memory."])
        XCTAssertTrue(used.isSubset(of: english.keys), "\(used.subtracting(english.keys))")
        // Quoted control names come from the Russian text: each «name» is the Russian
        // label of a main-catalog key the English sentence names. A title that is itself
        // a control label (Council, Computer Use) must equal that label.
        let russian = try table("Introduction", "ru"), russianUI = try table("Localizable", "ru")
        var quoted: [String: [String]] = [:], whole: [String] = []
        for (key, value) in russian {
            let names = value.split(separator: "«").dropFirst().compactMap { $0.split(separator: "»").first.map(String.init) }
            quoted[key] = try names.map { name in
                try XCTUnwrap(russianUI.filter { $0.value == name && key.contains($0.key.trimmingCharacters(in: ["…"])) }
                    .keys.max { $0.count < $1.count }, "\(key): «\(name)»")
            }
            if russianUI[key] == value { whole.append(key) }
        }
        XCTAssertEqual(quoted.values.map(\.count).reduce(0, +), 19)
        XCTAssertEqual(Set(whole), ["Ask about documents", "Computer Use", "Council", "Done"])
        func placeholders(_ value: String) -> [String] { value.matches(of: /%[@d]/).map { String($0.output) } }
        for language in AppLanguagePolicy.languages.map(\.id) {
            let introduction = try table("Introduction", language)
            // The source-language table omits labels that equal their keys.
            let catalog = try table("Localizable", language)
            func label(_ key: String) -> String? { catalog[key] ?? (language == "en" ? key : nil) }
            XCTAssertEqual(Set(introduction.keys), Set(english.keys), language)
            XCTAssertEqual(IntroductionCopy.language(language), language)
            for (key, value) in introduction {
                XCTAssertFalse(value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, "\(language): \(key)")
                XCTAssertEqual(placeholders(value), placeholders(key), "\(language): \(key)")
                if language != "en" { XCTAssertNotEqual(value, key, "\(language): \(key)") }
                XCTAssertEqual(IntroductionCopy.text(key, language: language), value, "\(language): \(key)")
                for name in quoted[key] ?? [] where language != "en" {
                    let shown = try XCTUnwrap(label(name), "\(language): \(name)")
                    XCTAssertTrue(value.contains(shown), "\(language): \(key) must quote \(shown)")
                }
                if whole.contains(key) { XCTAssertEqual(value, label(key), "\(language): \(key)") }
            }
            XCTAssertEqual(IntroductionCopy.ui("Council", language: language), label("Council"), language)
        }
        for (identifier, expected) in [("ru-RU", "ru"), ("de-AT", "de"), ("pt-BR", "pt-BR"), ("pt_BR", "pt-BR"), ("zh-Hans-CN", "zh-Hans"),
                                       ("zh-Hant-TW", "zh-Hant"), ("ja-JP", "ja"), ("xx", "en"), ("", "en"), ("pt-PT", "en"), ("zh", "en")] {
            XCTAssertEqual(IntroductionCopy.language(identifier), expected, identifier)
        }
        XCTAssertEqual(IntroductionCopy.text("Skip", language: "ru-RU"), "Пропустить")
        XCTAssertEqual(IntroductionCopy.text("Skip", language: "xx"), "Skip")
        XCTAssertEqual(IntroductionCopy.ui("Council", language: "xx"), "Council")
        XCTAssertEqual(IntroductionPage.all.count, 11)
        XCTAssertEqual(IntroductionPage.all.first(where: { $0.id == 4 })?.title, "Council")
        XCTAssertTrue(IntroductionPage.all.filter { $0.id != 8 }.allSatisfy { (2...4).contains($0.lines.count) })
    }
    func testSkillsAndLastPagesDescribeSavedMCPServersBuiltInGuidesUpdatesAndUninstall() throws {
        let stale = "MCP adds tools from servers configured for the project. Review each tool request before it runs."
        let mcp = "MCP adds tools from servers you save in Settings > MCP. Turn a server on for a chat from MCP servers… in the composer add menu. A server asks before its tools run unless you choose Always allow."
        let guides = "Six language guides come built in. Delete any you do not need in Settings > Skills."
        let end = "Settings > General checks for updates. Uninstall LLMmini… in Settings > Privacy removes the app and its data."
        XCTAssertEqual(IntroductionPage.all.first { $0.id == 3 }?.lines.dropFirst().map { $0 }, [guides, mcp])
        XCTAssertEqual(IntroductionPage.all.last?.lines.last, end)
        XCTAssertFalse(IntroductionPage.all.contains { $0.lines.contains(stale) })
        // Where the last line must fit on one line, it names the Settings pages without the path.
        let named: [(key: String, labels: [String], sections: [String])] = [
            (mcp, ["MCP servers…", "Always allow"], ["MCP"]), (guides, [], ["Skills"]), (end, ["Uninstall LLMmini…", "General", "Privacy"], [])]
        func table(_ name: String, _ language: String) throws -> [String: String] {
            let path = try XCTUnwrap(Bundle.main.path(forResource: name, ofType: "strings", inDirectory: nil, forLocalization: language), language)
            return try XCTUnwrap(NSDictionary(contentsOfFile: path) as? [String: String], language)
        }
        for language in AppLanguagePolicy.languages.map(\.id) {
            let introduction = try table("Introduction", language), catalog = try table("Localizable", language)
            // The sidebar never translates "MCP"; the source-language table omits labels that equal their keys.
            func label(_ key: String) throws -> String {
                try XCTUnwrap(catalog[key] ?? (language == "en" || key == "MCP" ? key : nil), "\(language): \(key)")
            }
            XCTAssertNil(introduction[stale], language)
            for (key, labels, sections) in named {
                let value = try XCTUnwrap(introduction[key], "\(language): \(key)")
                for name in labels {
                    let shown = try label(name)
                    XCTAssertTrue(value.contains(shown), "\(language): \(key) must quote \(shown)")
                }
                // Russian declines "Settings" before the arrow, as its other Settings path does.
                for section in sections {
                    let path = language == "ru" ? "Настройках → " + (try label(section)) : (try label("Settings")) + " > " + (try label(section))
                    XCTAssertTrue(value.contains(path), "\(language): \(key) must name \(path)")
                }
            }
        }
    }
    func testALanguageWithAnIncompleteIntroductionTableFallsBackWhollyToEnglish() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("IntroductionFixture-\(UUID().uuidString).bundle")
        defer { try? FileManager.default.removeItem(at: root) }
        for (language, table) in [("en", ["Back": "Back", "Skip": "Skip"]), ("de", ["Back": "Zurück", "Skip": "Überspringen"]),
                                  ("fr", ["Back": "Retour"]), ("it", ["Back": "Indietro", "Skip": ""])] {
            let folder = root.appendingPathComponent("Contents/Resources/\(language).lproj")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            XCTAssertTrue((table as NSDictionary).write(to: folder.appendingPathComponent("Introduction.strings"), atomically: true))
        }
        let complete = IntroductionCopy.completeLanguages(in: try XCTUnwrap(Bundle(url: root)))
        XCTAssertEqual(complete, ["en", "de"])
        XCTAssertEqual(IntroductionCopy.language("de-CH", complete: complete), "de")
        XCTAssertEqual(IntroductionCopy.language("fr", complete: complete), "en")
        XCTAssertEqual(IntroductionCopy.language("it", complete: complete), "en")
        XCTAssertEqual(IntroductionCopy.language("ru", complete: ["en"]), "en")
    }
    func testMemoryPageUsesInstalledRAMAndKnownDiskSizeWithoutClaimingItIsRuntimeRAM() {
        let memory = IntroductionMemory(installedRAM: 32 * 1_024 * 1_024 * 1_024, modelName: "Fixture model", modelBytes: 4_000_000_000)
        for language in AppLanguagePolicy.languages.map(\.id) {
            let lines = memory.lines(language: language)
            XCTAssertEqual(lines.count, 4)
            XCTAssertTrue(lines[0].contains("32")); XCTAssertTrue(lines[1].contains("Fixture model")); XCTAssertTrue(lines[1].contains("4"))
            XCTAssertEqual(lines[2], IntroductionCopy.text("Its size on disk is smaller than installed RAM. Running it also needs working memory.", language: language))
        }
        let larger = IntroductionMemory(installedRAM: 1_000_000_000, modelName: "Larger fixture", modelBytes: 4_000_000_000)
        XCTAssertEqual(larger.lines(language: "en")[2], "Its size on disk meets or exceeds installed RAM. Running it also needs working memory.")
        XCTAssertEqual(memory.lines(language: "xx"), memory.lines(language: "en"))
        for language in AppLanguagePolicy.languages.map(\.id) where language != "en" {
            XCTAssertNotEqual(memory.lines(language: language)[3], memory.lines(language: "en")[3], language)
        }
        XCTAssertEqual(IntroductionMemory(installedRAM: ProcessInfo.processInfo.physicalMemory, modelName: nil, modelBytes: nil).lines(language: "en")[1], "No model selected. Choose one in Models to see its size.")
    }
}

extension AppIntroductionTests {
    @MainActor func testExistingInstallEvidenceAndUnknownFlagNeverReintroduceAnUpgrade() {
        XCTAssertFalse(AppIntroduction.hasExistingInstallation(preferences: [:], currentDataExists: false))
        XCTAssertFalse(AppIntroduction.hasExistingInstallation(preferences: [AppIntroduction.preferenceKey: "pending"], currentDataExists: false))
        XCTAssertTrue(AppIntroduction.hasExistingInstallation(preferences: ["AppleLanguages": ["ru"]], currentDataExists: false))
        XCTAssertTrue(AppIntroduction.hasExistingInstallation(preferences: [:], currentDataExists: true))
        let defaults = MemoryOnlyTestDefaults(values: [AppIntroduction.preferenceKey: "future-state"])
        XCTAssertFalse(AppIntroduction(defaults: defaults, existingInstallation: false).claimAutomatic(eligible: true))
    }
}


extension AppIntroductionTests {
    @MainActor
    func testBuild293PlanProgressUsesCurrentPositionAndHonestCompletedCounts() {
        func progress(_ statuses: [AgentRuntime.TaskStatus]) -> AgentPlanChecklistProgress {
            AgentPlanChecklistProgress(tasks: statuses.enumerated().map {
                .init(title: "Item \($0.offset + 1)", status: $0.element)
            })
        }
        for (statuses, expected, current) in [
            ([.done, .running, .pending], "Step 2 of 3", "Item 2"),
            ([.pending, .blocked, .running], "Step 3 of 3", "Item 3"),
            ([.running, .running], "Step 1 of 2", "Item 1"),
            ([.done, .done, .done], "3 of 3 done", nil),
            ([.pending, .pending, .pending], "0 of 3 done", nil),
            ([.done, .blocked, .pending], "1 of 3 done", nil),
            ([], "0 of 0 done", nil),
        ] as [([AgentRuntime.TaskStatus], String, String?)] {
            let value = progress(statuses)
            XCTAssertEqual(value.label(stepFormat: "Step %d of %d", doneFormat: "%d of %d done"), expected)
            XCTAssertEqual(value.current?.title, current)
        }
    }

    @MainActor
    func testBuild293PlanFormatsArePresentInAllShippedCatalogsAndIntroductionUsesThem() throws {
        let tasks: [AgentRuntime.TaskItem] = [
            .init(title: "Inspect", status: .done), .init(title: "Change", status: .running),
            .init(title: "Verify", status: .pending)]
        for language in AppLanguagePolicy.languages.map(\.id) {
            let bundle = try XCTUnwrap(Bundle(path: try XCTUnwrap(Bundle.main.path(forResource: language, ofType: "lproj"))))
            for key in ["Step %d of %d", "%d of %d done"] {
                let format = bundle.localizedString(forKey: key, value: "MISSING", table: nil)
                XCTAssertNotEqual(format, "MISSING", language)
                XCTAssertEqual(format.components(separatedBy: "%d").count, 3, language)
                for count in [0, 1, 2, 18] {
                    let value = String.localizedStringWithFormat(format, count, 18)
                    XCTAssertTrue(value.contains(String(count)) && value.contains("18"), language)
                    XCTAssertFalse(value.contains("%"), language)
                }
            }
        }
        for (language, expected) in [("en", "Step 2 of 3"), ("ru", "Шаг 2 из 3")] {
            let step = IntroductionCopy.ui("Step %d of %d", language: language)
            let done = IntroductionCopy.ui("%d of %d done", language: language)
            XCTAssertEqual(AgentPlanChecklistProgress(tasks: tasks).label(stepFormat: step, doneFormat: done), expected)
            XCTAssertEqual(AgentPlanChecklistProgress(tasks: tasks.map { .init(title: $0.title, status: .done) })
                .label(stepFormat: step, doneFormat: done), language == "ru" ? "Готово 3 из 3" : "3 of 3 done")
        }
    }
}
