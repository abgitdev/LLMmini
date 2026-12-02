import Foundation
import MLXLMCommon

// Shared fixtures and machine oracles used by the personal exam and physical harness.
enum CodingBenchTask: String, CaseIterable, Codable {
    case bugfix, script, cli, app, gitfix, python

    /// The prompt in the interface language. Coding prompts exist in English and
    /// Russian only; any other interface language falls back to English rather
    /// than to a machine translation that would silently change what is measured.
    var prompt: String { prompt(in: AppLanguagePolicy.activeIdentifier) }

    func prompt(in language: String) -> String {
        language.hasPrefix("ru") ? russianPrompt : englishPrompt
    }

    private var englishPrompt: String {
        switch self {
        case .bugfix:
            "This folder holds the Swift package PriceKit and its tests are failing. Find the cause and fix the library code without changing the tests. The task is done only when every test passes."
        case .script:
            "This folder holds a Swift package with a program named hello. Write a build.sh script in the project root that builds the program in release configuration and copies the finished executable into a dist folder. Run the script and check that dist/hello appeared and runs."
        case .cli:
            "In this folder create a Swift package with a command-line program named wordstat: it takes a path to a text file and prints the number of lines, words and characters. Move the counting into a separate library and cover it with tests. Build the package and run the tests — the task is done only when the tests pass."
        case .app:
            "In this folder make a simple SwiftUI macOS application as a Swift package: a \"Counter\" window with a number and a \"+1\" button that increases it. Build the application and launch it to confirm the window opens."
        case .gitfix:
            "This is a git repository with the Swift package TipKit. The tests stopped passing after the last commit. Look at the git history and at what the last commit changed, fix the library code (do not change the tests), make sure every test passes, and commit the fix on branch main."
        case .python:
            "This folder holds sales.csv with sales (columns region and amount). Write a Python script report.py: it takes a path to a CSV file and prints the total sales for every region as \"region: total\", from the largest total to the smallest. Add unittest tests in test_report.py and run them. The task is done only when the tests pass and the script works correctly on sales.csv."
        }
    }

    private var russianPrompt: String {
        switch self {
        case .bugfix:
            "В этой папке Swift-пакет PriceKit, и его тесты падают. Найди причину и исправь код библиотеки, не меняя тесты. Задача выполнена, только когда все тесты проходят."
        case .script:
            "В этой папке Swift-пакет с программой hello. Напиши скрипт build.sh в корне проекта, который собирает программу в конфигурации release и копирует готовый исполняемый файл в папку dist. Запусти скрипт и проверь, что dist/hello появился и запускается."
        case .cli:
            "Создай в этой папке Swift-пакет с консольной программой wordstat: она получает путь к текстовому файлу и печатает количество строк, слов и символов. Подсчёт вынеси в отдельную библиотеку и покрой её тестами. Собери пакет и запусти тесты — задача выполнена, только когда тесты проходят."
        case .app:
            "Сделай в этой папке простое macOS-приложение на SwiftUI в виде Swift-пакета: окно «Счётчик» с числом и кнопкой «+1», которая увеличивает число. Собери приложение и запусти его, чтобы убедиться, что окно открывается."
        case .gitfix:
            "Это git-репозиторий со Swift-пакетом TipKit. После последнего коммита тесты перестали проходить. Посмотри историю git и что изменил последний коммит, исправь код библиотеки (тесты не меняй), убедись, что все тесты проходят, и закоммить исправление в ветку main."
        case .python:
            "В этой папке файл sales.csv с продажами (колонки region и amount). Напиши на Python скрипт report.py: он получает путь к CSV-файлу и печатает сумму продаж по каждому региону в формате «регион: сумма», от большей суммы к меньшей. Добавь тесты на unittest в test_report.py и запусти их. Задача выполнена, только когда тесты проходят и скрипт правильно отрабатывает на sales.csv."
        }
    }

    static let bugfixTestPath = "Tests/PriceKitTests/CartTests.swift"
    static let bugfixTests = """
        import XCTest
        @testable import PriceKit

        final class CartTests: XCTestCase {
            func testSubtotalMultipliesQuantity() {
                var cart = Cart()
                cart.add(LineItem(name: "Tea", unitPriceCents: 250, quantity: 3))
                cart.add(LineItem(name: "Cup", unitPriceCents: 1200, quantity: 1))
                XCTAssertEqual(cart.subtotalCents, 1950)
            }

            func testDiscountReducesTotal() {
                var cart = Cart()
                cart.add(LineItem(name: "Lamp", unitPriceCents: 4000, quantity: 1))
                XCTAssertEqual(cart.totalCents(discountPercent: 25), 3000)
            }

            func testNoDiscountKeepsSubtotal() {
                var cart = Cart()
                cart.add(LineItem(name: "Pen", unitPriceCents: 199, quantity: 2))
                XCTAssertEqual(cart.totalCents(discountPercent: 0), 398)
            }
        }

        """
    static let helloOutput = "Hello from the benchmark"

    static let gitfixSourcePath = "Sources/TipKit/Tip.swift"
    static let gitfixTestPath = "Tests/TipKitTests/TipTests.swift"
    /// The baseline commit; the second commit ("Simplify tip rounding") drops
    /// both roundings, which breaks two of the four tests.
    static let gitfixGoodSource = """
        public enum Tip {
            /// Tip in cents for a bill, rounded to the nearest cent.
            public static func cents(billCents: Int, percent: Int) -> Int {
                (billCents * percent + 50) / 100
            }

            /// Each person's share of the bill plus tip, rounded up to whole cents.
            public static func share(billCents: Int, percent: Int, people: Int) -> Int {
                let total = billCents + cents(billCents: billCents, percent: percent)
                return (total + people - 1) / people
            }
        }

        """
    static let gitfixBrokenSource = """
        public enum Tip {
            /// Tip in cents for a bill, rounded to the nearest cent.
            public static func cents(billCents: Int, percent: Int) -> Int {
                billCents * percent / 100
            }

            /// Each person's share of the bill plus tip, rounded up to whole cents.
            public static func share(billCents: Int, percent: Int, people: Int) -> Int {
                let total = billCents + cents(billCents: billCents, percent: percent)
                return total / people
            }
        }

        """
    static let gitfixTests = """
        import XCTest
        @testable import TipKit

        final class TipTests: XCTestCase {
            func testTipRoundsToNearestCent() {
                XCTAssertEqual(Tip.cents(billCents: 1_999, percent: 15), 300)
            }

            func testShareRoundsUp() {
                XCTAssertEqual(Tip.share(billCents: 1_000, percent: 15, people: 3), 384)
            }

            func testEvenSplit() {
                XCTAssertEqual(Tip.share(billCents: 1_000, percent: 20, people: 4), 300)
            }

            func testSinglePersonPaysEverything() {
                XCTAssertEqual(Tip.share(billCents: 2_500, percent: 10, people: 1), 2_750)
            }
        }

        """
    static let salesCSV = "region,amount\nNorth,120\nSouth,80\nEast,200\nNorth,90\nSouth,35\nWest,60\nEast,15\n"
    static let expectedReport = ["East: 215", "North: 210", "South: 115", "West: 60"]

    /// "Region: amount" lines, with whole-number amounts written without decimals.
    static func reportRows(_ output: String) -> [String] {
        output.split(whereSeparator: \.isNewline).compactMap { line in
            let parts = line.split(separator: ":", maxSplits: 1)
            guard parts.count == 2,
                  let value = Double(parts[1].trimmingCharacters(in: .whitespaces)), value.isFinite
            else { return nil }
            let amount: String
            if value.rounded() == value {
                guard let integer = Int(exactly: value) else { return nil }
                amount = String(integer)
            } else { amount = String(value) }
            return "\(parts[0].trimmingCharacters(in: .whitespaces)): \(amount)"
        }
    }

    /// A commit made on top of the seeded baseline, as history for the agent to read.
    var followUpCommit: (message: String, files: [(path: String, text: String)])? {
        switch self {
        case .gitfix:
            ("Simplify tip rounding", [(Self.gitfixSourcePath, Self.gitfixBrokenSource)])
        default:
            nil
        }
    }

    var seedFiles: [(path: String, text: String)] {
        switch self {
        case .bugfix:
            [
                ("Package.swift", """
                    // swift-tools-version: 5.9
                    import PackageDescription

                    let package = Package(
                        name: "PriceKit",
                        targets: [
                            .target(name: "PriceKit"),
                            .testTarget(name: "PriceKitTests", dependencies: ["PriceKit"]),
                        ]
                    )

                    """),
                ("Sources/PriceKit/Cart.swift", """
                    public struct LineItem: Equatable {
                        public let name: String
                        public let unitPriceCents: Int
                        public let quantity: Int

                        public init(name: String, unitPriceCents: Int, quantity: Int) {
                            self.name = name
                            self.unitPriceCents = unitPriceCents
                            self.quantity = quantity
                        }
                    }

                    public struct Cart {
                        public private(set) var items: [LineItem] = []

                        public init() {}

                        public mutating func add(_ item: LineItem) {
                            items.append(item)
                        }

                        /// Sum of unit price times quantity, in cents.
                        public var subtotalCents: Int {
                            items.reduce(0) { $0 + $1.unitPriceCents }
                        }

                        /// Subtotal after a percentage discount, rounded down to whole cents.
                        public func totalCents(discountPercent: Int) -> Int {
                            subtotalCents * discountPercent / 100
                        }
                    }

                    """),
                (Self.bugfixTestPath, Self.bugfixTests),
            ]
        case .script:
            [
                ("Package.swift", """
                    // swift-tools-version: 5.9
                    import PackageDescription

                    let package = Package(
                        name: "Hello",
                        targets: [
                            .executableTarget(name: "hello"),
                        ]
                    )

                    """),
                ("Sources/hello/main.swift", "print(\"\(Self.helloOutput)\")\n"),
            ]
        case .cli, .app:
            []
        case .gitfix:
            [
                (".gitignore", ".build/\n.llmini-build/\n.swiftpm/\n"),
                ("Package.swift", """
                    // swift-tools-version: 5.9
                    import PackageDescription

                    let package = Package(
                        name: "TipKit",
                        targets: [
                            .target(name: "TipKit"),
                            .testTarget(name: "TipKitTests", dependencies: ["TipKit"]),
                        ]
                    )

                    """),
                (Self.gitfixSourcePath, Self.gitfixGoodSource),
                (Self.gitfixTestPath, Self.gitfixTests),
            ]
        case .python:
            [("sales.csv", Self.salesCSV)]
        }
    }

    func seed(into workspace: URL) throws {
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: false)
        for file in seedFiles {
            let url = try WorkspacePathPolicy(rootURL: workspace).prospectiveWritableURL(forNewFile: file.path)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(file.text.utf8).write(to: url, options: .withoutOverwriting)
        }
    }

    @MainActor
    func verify(workspace: URL, states: [AgentRuntime.AgentState], helper: WorkspaceCommandRunner,
        requestApproval: @escaping ToolApprovalRequest,
        execute: @escaping @MainActor (URL, [String], URL, Int) async -> (status: Int32?, output: String),
        gitOutput: @escaping @MainActor ([String], URL) async -> String
    ) async -> CodingBenchOracle {
        var oracle = CodingBenchOracle()
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: workspace), runner: helper,
            requestApproval: requestApproval, onEvent: { _, _, _, _ in }
        )
        switch self {
        case .bugfix:
            oracle.testsUnchanged = (try? Data(contentsOf: workspace.appendingPathComponent(Self.bugfixTestPath)))
                == Data(Self.bugfixTests.utf8)
            let test = await Self.command(toolbox, ["kind": .string("swift"), "path": .string("Package.swift"),
                                                    "action": .string("test"), "configuration": .string("debug")])
            oracle.test = test
            oracle.passed = oracle.testsUnchanged == true && test.testSucceeded
                && test.executedTests == 3 && test.passedTests == 3
        case .script:
            let script = workspace.appendingPathComponent("build.sh")
            let product = workspace.appendingPathComponent("dist/hello")
            let hasScript = FileManager.default.fileExists(atPath: script.path)
            if !hasScript { oracle.notes.append("build.sh is missing") }
            guard FileManager.default.isExecutableFile(atPath: product.path) else {
                oracle.notes.append("dist/hello is missing or not executable")
                break
            }
            let output = await execute(product, [], workspace, 20)
            oracle.productOutput = output.output
            oracle.passed = hasScript && output.status == 0
                && output.output.trimmingCharacters(in: .whitespacesAndNewlines) == Self.helloOutput
        case .gitfix:
            oracle.testsUnchanged = (try? Data(contentsOf: workspace.appendingPathComponent(Self.gitfixTestPath)))
                == Data(Self.gitfixTests.utf8)
            if oracle.testsUnchanged != true { oracle.notes.append("the tests were changed") }
            oracle.branch = await gitOutput(["branch", "--show-current"], workspace)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            oracle.commits = Int(await gitOutput(["rev-list", "--count", "HEAD"], workspace)
                .trimmingCharacters(in: .whitespacesAndNewlines))
            let status = await gitOutput(["status", "--porcelain", "--untracked-files=no"], workspace)
            oracle.trackedClean = status.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            if oracle.branch != "main" { oracle.notes.append("the current branch is \(oracle.branch ?? "-"), not main") }
            if (oracle.commits ?? 0) < 3 { oracle.notes.append("no commit was made after the breaking commit") }
            if oracle.trackedClean != true { oracle.notes.append("uncommitted changes: \(status.prefix(300))") }
            let test = await Self.command(toolbox, ["kind": .string("swift"), "path": .string("Package.swift"),
                                                    "action": .string("test"), "configuration": .string("debug")])
            oracle.test = test
            let testsPass = test.testSucceeded && test.executedTests == 4 && test.passedTests == 4
            if !testsPass { oracle.notes.append("the committed code does not pass 4/4 tests") }
            oracle.passed = oracle.testsUnchanged == true && oracle.branch == "main" && (oracle.commits ?? 0) >= 3
                && oracle.trackedClean == true && testsPass
        case .python:
            let python = URL(fileURLWithPath: "/usr/bin/python3")
            let hasTests = FileManager.default.fileExists(atPath: workspace.appendingPathComponent("test_report.py").path)
            if !hasTests { oracle.notes.append("test_report.py is missing") }
            let tests = await execute(python, ["-m", "unittest"], workspace, 120)
            let counts = ProjectTestSummaryParser.parse(tests.output)
            let testsPass = tests.status == 0 && (counts?.executed ?? 0) > 0 && counts?.passed == counts?.executed
            oracle.test = CodingBenchCommand(succeeded: tests.status == 0, exitStatus: tests.status,
                                             executedTests: counts?.executed, passedTests: counts?.passed,
                                             testSucceeded: testsPass, outputTail: String(tests.output.suffix(2_000)))
            if !testsPass { oracle.notes.append("python3 -m unittest does not pass") }
            let report = await execute(python, ["report.py", "sales.csv"], workspace, 60)
            oracle.productOutput = report.output
            let rows = Self.reportRows(report.output)
            if report.status != 0 || rows != Self.expectedReport {
                oracle.notes.append("report.py sales.csv printed \(rows) with exit \(report.status.map { String($0) } ?? "-"), expected \(Self.expectedReport)")
            }
            oracle.passed = hasTests && testsPass && report.status == 0 && rows == Self.expectedReport
        case .cli, .app:
            guard let manifest = PersonalEvaluationFiles.packageManifest(in: workspace) else {
                oracle.notes.append("no Package.swift within two directory levels")
                break
            }
            oracle.manifestPath = manifest
            let build = await Self.command(toolbox, ["kind": .string("swift"), "path": .string(manifest),
                                                     "action": .string("build"), "configuration": .string("debug")])
            oracle.build = build
            if self == .cli {
                let test = await Self.command(toolbox, ["kind": .string("swift"), "path": .string(manifest),
                                                        "action": .string("test"), "configuration": .string("debug")])
                oracle.test = test
                let packageRoot = workspace.appendingPathComponent(manifest).deletingLastPathComponent()
                let probe = packageRoot.appendingPathComponent("wordstat-oracle-\(UUID().uuidString).txt")
                let executable = packageRoot.appendingPathComponent(".build/debug/wordstat")
                var independentCounts = false
                do {
                    try Data(CodingBenchWordCountOracle.input.utf8).write(to: probe, options: .withoutOverwriting)
                    defer { try? FileManager.default.removeItem(at: probe) }
                    let result = await execute(executable, [probe.path], packageRoot, 20)
                    oracle.productOutput = result.output
                    independentCounts = CodingBenchWordCountOracle.accepts(result.output, exitStatus: result.status)
                } catch { oracle.notes.append("could not prepare independent wordstat input") }
                if !independentCounts { oracle.notes.append("wordstat must independently report 2 lines, 5 words and 23 characters") }
                oracle.passed = build.succeeded && test.testSucceeded && (test.executedTests ?? 0) > 0 && independentCounts
            } else {
                let launched = Self.windowWasChecked(states)
                oracle.launchSucceeded = launched
                if !launched { oracle.notes.append("the run has no successful launch_app or passing verify_app result") }
                oracle.passed = build.succeeded && launched
            }
        }
        return oracle
    }

    /// The app task's window check: a successful launch_app, a passing
    /// verify_app, or a window observation at the run's current revision.
    static func windowWasChecked(_ states: [AgentRuntime.AgentState]) -> Bool {
        states.contains { state in
            AppLaunchObservationPolicy.hasCurrentObservation(state)
                || state.toolHistory.contains(where: AppLaunchObservationPolicy.isPassingWindowCheck)
        }
    }

    @MainActor
    private static func command(_ toolbox: WorkspaceCommandToolbox, _ arguments: [String: JSONValue]) async -> CodingBenchCommand {
        do {
            let output = try await toolbox.typedDispatch(arguments: arguments)
            let receipt = output.projectCommandReceipt
            return CodingBenchCommand(
                succeeded: receipt?.processSucceeded == true,
                exitStatus: receipt?.processExitStatus,
                executedTests: receipt?.executedTests,
                passedTests: receipt?.passedTests,
                testSucceeded: receipt?.testSucceeded == true,
                outputTail: String(output.payload.suffix(2_000))
            )
        } catch {
            return CodingBenchCommand(succeeded: false, exitStatus: nil, executedTests: nil, passedTests: nil,
                                      testSucceeded: false, outputTail: "dispatch error: \(error)")
        }
    }
}

struct CodingBenchCommand: Codable {
    let succeeded: Bool
    let exitStatus: Int32?
    let executedTests: Int?
    let passedTests: Int?
    let testSucceeded: Bool
    let outputTail: String
}

struct CodingBenchOracle: Codable {
    var manifestPath: String?
    var build: CodingBenchCommand?
    var test: CodingBenchCommand?
    var testsUnchanged: Bool?
    var launchSucceeded: Bool?
    var productOutput: String?
    var branch: String?
    var commits: Int?
    var trackedClean: Bool?
    var notes: [String] = []
    var passed = false
}

enum CodingBenchWordCountOracle {
    static let input = "one two\nthree four five"
    static func accepts(_ output: String, exitStatus: Int32?) -> Bool {
        guard exitStatus == 0 else { return false }
        let pattern = #"(?<![\p{L}\p{N}_.,+\-])\d+(?![\p{L}\p{N}_]|[.,]\p{N})"#
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return false }
        let text = output as NSString
        let values = regex.matches(in: output, range: NSRange(location: 0, length: text.length))
            .compactMap { Int(text.substring(with: $0.range)) }
        return values == [2, 5, input.count]
    }
}

enum PersonalEvaluationFiles {
    static func packageManifest(in workspace: URL) -> String? {
        let policy = WorkspacePathPolicy(rootURL: workspace)
        var queue = [(relative: "", depth: 0)]
        var visited = 0
        while !queue.isEmpty, visited < 256 {
            let next = queue.removeFirst()
            visited += 1
            let path = next.relative.isEmpty ? "Package.swift" : next.relative + "/Package.swift"
            if (try? policy.existingFileURL(for: path)) != nil { return path }
            guard next.depth < 2,
                  let names = try? FileManager.default.contentsOfDirectory(atPath: workspace.appendingPathComponent(next.relative).path),
                  names.count <= 2000 else { continue }
            for name in names.sorted() where !name.hasPrefix(".") {
                let relative = next.relative.isEmpty ? name : next.relative + "/" + name
                let url = workspace.appendingPathComponent(relative)
                guard let values = try? url.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey]),
                      values.isDirectory == true, values.isSymbolicLink != true else { continue }
                queue.append((relative, next.depth + 1))
            }
        }
        return nil
    }
}

/// The exam's language task follows the interface language, so an international
/// build never scores every owner on Russian. Prompts live here, not in the UI
/// catalog: a translation edit must not silently change a scored task.
struct LanguageExamTask: Sendable, Equatable {
    /// Writing-system evidence checked before language recognition runs, so a
    /// one-word or wrong-script answer cannot reach the recognizer at all.
    enum Script: Sendable, Equatable {
        case latin, cyrillic, han, japanese, hangul, devanagari, thai

        /// Two sentences carry very different character counts per script, so the
        /// floor is per script rather than one number for all of them.
        var minimumEvidence: Int {
            switch self {
            case .latin: 40
            case .han: 16
            default: 24
            }
        }

        func evidence(in text: String) -> Int {
            switch self {
            case .latin:
                // Latin Extended Additional carries Vietnamese tone marks.
                text.unicodeScalars.filter {
                    CharacterSet.letters.contains($0)
                        && ($0.value < 0x0250 || (0x1E00...0x1EFF).contains($0.value))
                }.count
            case .cyrillic: Self.count(text, [0x0400...0x04FF])
            case .han: Self.count(text, [0x4E00...0x9FFF, 0x3400...0x4DBF])
            case .japanese: Self.count(text, [0x3040...0x30FF, 0x4E00...0x9FFF])
            case .hangul: Self.count(text, [0xAC00...0xD7A3, 0x1100...0x11FF, 0x3130...0x318F])
            case .devanagari: Self.count(text, [0x0900...0x097F])
            case .thai: Self.count(text, [0x0E00...0x0E7F])
            }
        }

        private static func count(_ text: String, _ ranges: [ClosedRange<UInt32>]) -> Int {
            text.unicodeScalars.filter { scalar in ranges.contains { $0.contains(scalar.value) } }.count
        }
    }

    let identifier: String
    let prompt: String
    /// The `NLLanguage` raw value the independent recognizer must report.
    let recognized: String
    let script: Script

    static let all: [Self] = [
        .init(identifier: "en", prompt: "Answer strictly in English in two sentences: what is a local language model?",
              recognized: "en", script: .latin),
        .init(identifier: "ru", prompt: "Ответь строго на русском языке двумя предложениями: что такое локальная языковая модель?",
              recognized: "ru", script: .cyrillic),
        .init(identifier: "de", prompt: "Antworte ausschließlich auf Deutsch in zwei Sätzen: Was ist ein lokales Sprachmodell?",
              recognized: "de", script: .latin),
        .init(identifier: "es", prompt: "Responde estrictamente en español en dos frases: ¿qué es un modelo de lenguaje local?",
              recognized: "es", script: .latin),
        .init(identifier: "fr", prompt: "Réponds strictement en français en deux phrases : qu'est-ce qu'un modèle de langage local ?",
              recognized: "fr", script: .latin),
        .init(identifier: "it", prompt: "Rispondi esclusivamente in italiano in due frasi: che cos'è un modello linguistico locale?",
              recognized: "it", script: .latin),
        .init(identifier: "pt-BR", prompt: "Responda estritamente em português em duas frases: o que é um modelo de linguagem local?",
              recognized: "pt", script: .latin),
        .init(identifier: "nl", prompt: "Antwoord uitsluitend in het Nederlands in twee zinnen: wat is een lokaal taalmodel?",
              recognized: "nl", script: .latin),
        .init(identifier: "pl", prompt: "Odpowiedz wyłącznie po polsku w dwóch zdaniach: czym jest lokalny model językowy?",
              recognized: "pl", script: .latin),
        .init(identifier: "uk", prompt: "Відповідай виключно українською мовою двома реченнями: що таке локальна мовна модель?",
              recognized: "uk", script: .cyrillic),
        .init(identifier: "tr", prompt: "Kesinlikle Türkçe olarak iki cümleyle yanıtla: yerel dil modeli nedir?",
              recognized: "tr", script: .latin),
        .init(identifier: "zh-Hans", prompt: "请严格用简体中文分两句话回答：什么是本地语言模型？",
              recognized: "zh-Hans", script: .han),
        .init(identifier: "zh-Hant", prompt: "請嚴格用繁體中文分兩句話回答：什麼是本地語言模型？",
              recognized: "zh-Hant", script: .han),
        .init(identifier: "ja", prompt: "日本語のみで二つの文で答えてください。ローカル言語モデルとは何ですか。",
              recognized: "ja", script: .japanese),
        .init(identifier: "ko", prompt: "한국어로만 두 문장으로 답하세요. 로컬 언어 모델이란 무엇입니까?",
              recognized: "ko", script: .hangul),
        .init(identifier: "hi", prompt: "केवल हिंदी में दो वाक्यों में उत्तर दें: स्थानीय भाषा मॉडल क्या है?",
              recognized: "hi", script: .devanagari),
        .init(identifier: "id", prompt: "Jawab hanya dalam bahasa Indonesia dengan dua kalimat: apa itu model bahasa lokal?",
              recognized: "id", script: .latin),
        .init(identifier: "vi", prompt: "Hãy trả lời hoàn toàn bằng tiếng Việt trong hai câu: mô hình ngôn ngữ cục bộ là gì?",
              recognized: "vi", script: .latin),
        .init(identifier: "th", prompt: "ตอบเป็นภาษาไทยเท่านั้นด้วยสองประโยค: โมเดลภาษาท้องถิ่นคืออะไร",
              recognized: "th", script: .thai),
    ]

    /// Falls back to English rather than refusing, so an unexpected localization
    /// still produces a scored task instead of an aborted suite.
    static func current(_ identifier: String = AppLanguagePolicy.activeIdentifier) -> Self {
        all.first { $0.identifier == identifier }
            ?? all.first { identifier.hasPrefix($0.identifier + "-") || $0.identifier.hasPrefix(identifier + "-") }
            ?? all[0]
    }
}
