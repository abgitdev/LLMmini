import Foundation

/// Central configuration for Agent harness thresholds and budgets.
///
/// The defaults apply across tasks, prompts and models. An experiment can
/// override them with a JSON file named by `LLMINI_HARNESS_CONFIGURATION`, read once per
/// run, which names only what it changes. The installed app reads no hidden file:
/// a value the user should see is a setting in the app instead.
struct AgentHarnessConfiguration: Codable, Equatable, Sendable {
    /// The per-pass log (spec 8.3): one JSON line per pass, written when the pass's
    /// tools have run, and one summary line when the run ends.
    struct PassLog: Codable, Equatable, Sendable {
        var enabled = true
        /// The engine's memory receipts are long and rarely needed; only on request.
        var includesMemoryDecisions = false
        /// The newest logs kept; older ones are removed when a run starts.
        var keptRuns = 200
    }

    /// What the step fingerprint (spec 5.1) counts as the project's state.
    struct ProjectState: Codable, Equatable, Sendable {
        /// Folders that hold build output, caches or app data rather than the project.
        var excludedDirectoryNames: Set<String> = [
            ".git", ".build", ".swiftpm", ".llmini", ".llmini-build", ".llmini-command-logs", ".harness",
            "DerivedData", "build", "node_modules", "__pycache__", ".pytest_cache", ".venv", "venv", "Pods",
            "target", "dist", ".gradle", ".tox",
        ]
        /// Files that are output, not source: a log a command wrote with `tee`.
        var excludedFileSuffixes: [String] = [".log", ".DS_Store", ".pyc"]
        /// Files that are state, but that no build or test reads (the plan gate, spec 7.3).
        var buildNeutralFiles = BuildNeutralFiles()
        /// A file larger than this counts by size and modification time only.
        var maximumHashedFileBytes = 4 * 1_024 * 1_024
        /// Bytes read for one observation at most (the first one reads the project;
        /// later ones read only what changed).
        var maximumHashedBytesPerObservation = 64 * 1_024 * 1_024
        /// A project with more files than this is not fingerprinted (no detector
        /// that needs the state fires on it).
        var maximumFiles = 20_000
    }

    /// The loop detectors and their ladder (spec 5.2, 5.3). Counts are the
    /// ordinal of the repeat that reaches a level: `warn: 2` warns at the second
    /// identical call.
    struct Detectors: Codable, Equatable, Sendable {
        struct Ladder: Codable, Equatable, Sendable {
            var warn: Int
            var intervene: Int
            var stop: Int
        }

        struct ErrorStreak: Codable, Equatable, Sendable {
            /// Builds or test runs in a row with the same error, edits in between.
            var warn = 3
            /// Intervene earlier than this only when the edits brought the project
            /// back to a state it had before during the streak (going in circles).
            /// Qwen3.6-35B-A3B kept one failing test through 10 runs and then
            /// fixed it; TURBO's edits went in circles from its fourth run.
            var interveneWithoutCircling = 12
            /// Runs with the same error after the intervention before the files
            /// go back to the last passing build, and before the run stops.
            var rollbackAfterIntervention = 3
            var stopAfterIntervention = 5
        }

        struct Answers: Codable, Equatable, Sendable {
            /// The same answer and calls at the same project state.
            var warn = 2
            var intervene = 3
            var stop = 4
            /// How many earlier passes an answer is compared with.
            var window = 6
            /// Passes in a row that call no tool.
            var passesWithoutCallsWarn = 3
            var passesWithoutCallsIntervene = 5
            var passesWithoutCallsStop = 7
            /// Repetition cuts inside a generation (the run's exact-cycle cutter): the
            /// first warns, then the context is reset, then the run stops.
            var repetitionCutsIntervene = 2
            var repetitionCutsStop = 4
        }

        var d1 = Ladder(warn: 2, intervene: 3, stop: 4)
        var d2 = ErrorStreak()
        /// Builds failing in a row with any errors: runs that finished had at most 7,
        /// stuck ones 12–19.
        var failingBuilds = Ladder(warn: 8, intervene: 12, stop: 20)
        var d3 = Answers()
        /// Ping-pong A, B, A, B… between two calls at unchanged states, in steps.
        var d4 = Ladder(warn: 4, intervene: 6, stop: 8)
        /// A detector that needed a clean context and fires again within this many
        /// steps of it stops the run (D5).
        var stepsAfterRebase = 10
        /// D6. The default limits work based on lack of progress.
        /// Every count below starts again when the project changes.
        ///
        /// A limit on the run's active time, in seconds; 0 is none, the app's default. The
        /// spec's "any run within three hours" is a criterion of its benchmark: the bench
        /// sets it in its own configuration file.
        var runSeconds: TimeInterval = 0
        /// Failed tool calls (other than builds and tests) with no successful change of the
        /// project between them.
        var failedCallBudget = 25
        /// Looks at the app's window (launch, verify, scripted checks) of one build of the
        /// app: a sixth look at what has not changed shows nothing new and is refused. A
        /// passing build or test run after an edit earns the looks again; where the run
        /// builds nothing, any change of the project does.
        var guiCheckBudget = 5
        var passesPerPlanItem = 40
        /// Count passes after a failing check until a relevant check passes.
        /// Counting passes also detects stalls between check invocations.
        /// Reset context before stopping so a run has a chance to recover.
        var failingPasses = Ladder(warn: 20, intervene: 40, stop: 120)
        /// The answer and tool calls of one pass count toward this token limit.
        /// Reasoning has its own limit. Reaching this limit cuts the pass and
        /// counts toward D3. A value of 0 turns it off.
        var passAnswerTokens = 8_192
        /// D3 at L2: the presence penalty for the next passes, over a wide window
        /// (the chat's own window is 20 tokens: A1-4B looped with 1.1 over 20).
        /// Off by default: the reset that drops the repeated turns is the cure; a
        /// wide penalty also hits identifiers code repeats on purpose. An
        /// experiment turns it on (e.g. 3 passes) once a measurement shows it helps.
        var raisedPresencePasses = 0
        var raisedPresencePenalty: Float = 1.5
        var raisedPresenceContextTokens = 4_096
        /// Calls and states remembered for repeats.
        var historyLimit = 512
    }

    /// The clean context (spec 6.2–6.4). Where to compact is the chat's own
    /// setting (Automatic compaction ▸ Trigger): at 50 % of a 64K window it is the
    /// spec's 32K. Nothing here changes a run that keeps the default trigger.
    struct Rebase: Codable, Equatable, Sendable {
        /// Below this trigger, a compaction is followed by a small growth margin.
        var lowTriggerBelowTokens = 40_960
        var minimumGrowthTokens = 8_192
        /// Spec 6.4 `keep_reasoning: last_n`: at a compaction, the reasoning of
        /// kept turns other than the last N is dropped. Nil (the default) leaves it
        /// to the model's template, as before; an A/B on the dense 27B decides.
        var keepReasoningTurns: Int? = nil
    }

    /// What the model reads of a command's output and of a file (spec 6.6). The
    /// whole output of every command is kept in a log file that the result names.
    struct OutputFilters: Codable, Equatable, Sendable {
        /// Output over this many tokens, estimated as UTF-8 bytes / `bytesPerToken`,
        /// is shown as its first and last lines.
        var longOutputTokens = 2_000
        var bytesPerToken = 4
        var headLines = 40
        var tailLines = 80
        /// A shown line of a long output is cut after this many bytes.
        var maximumLineBytes = 400
        /// Error lines from the skipped middle of a long output that are still shown.
        var skippedErrorLines = 10
        /// A failed build shows this many distinct errors, in the compiler's order,
        /// each with its source line cut after `codeLineCharacters`.
        var buildErrors = 5
        var codeLineCharacters = 300
        /// A failed test run names this many failing tests in at most this many
        /// bytes, each message cut after `failureMessageCharacters`.
        var failingTests = 10
        var failingTestBytes = 3_000
        var failureMessageCharacters = 240
        /// The lines `read_file` shows when the call names no `line_count`.
        var readFileLines = 200
        /// A command's whole result (status line, summary, output, log path)
        /// never exceeds this. The run's own copy of it keeps it whole: the tool
        /// history the model reads after Resume and canonical recovery, and the
        /// progress and finish lines read, with `storedHeadroomBytes` for that
        /// copy's header, an error line before it and the app's notes after it.
        var maximumResultBytes = 12_000
        var storedHeadroomBytes = 2_048
        /// How far a failing test's file is looked for in the project when the
        /// runner printed only its name (Swift Testing).
        var sourceSearchEntries = 4_096
        var sourceSearchDepth = 8

        /// The size above which an output is cut to its head and tail.
        var longOutputBytes: Int { max(1, longOutputTokens) * max(1, bytesPerToken) }
        /// What the run's own copy of a command's result may take.
        var storedResultBytes: Int { max(1, maximumResultBytes) + max(0, storedHeadroomBytes) }
    }

    /// The tools' own numbers (spec 7.1, 7.4–7.6) and the terminal's guard for
    /// the project folder. A tool reads them when its run starts.
    struct Tools: Codable, Equatable, Sendable {
        /// What a failed `edit_file` shows (spec 7.5).
        struct EditErrors: Codable, Equatable, Sendable {
            /// The nearest fragment shown for an old_string that is not in the
            /// file has at least this share of old_string's lines.
            var nearestFragmentMinimumLineShare = 0.6
            /// Lines of the file shown before and after that fragment.
            var fragmentContextLines = 1
            /// The line numbers listed for an old_string found several times.
            var maximumListedMatches = 40
        }

        /// `swiftc -parse` after a Swift edit (spec 7.4).
        struct SyntaxLint: Codable, Equatable, Sendable {
            var enabled = true
            /// The parse is bounded; when it takes longer the edit stands.
            var timeoutSeconds = 2.0
            /// A new file is kept with its error reported: writing it again
            /// whole would cost the whole generation once more.
            var rollsBackNewFiles = false
            /// Errors named in a refused edit.
            var maximumShownErrors = 3
            /// Lines shown around the first new error, of the refused result
            /// and of the original.
            var contextLines = 3
        }

        /// `read_files` (spec 7.1): each file is read as `read_file` reads it.
        struct ReadFiles: Codable, Equatable, Sendable {
            var maximumPaths = 8
            /// The content of all pages of one call together; line numbers
            /// and continuation receipts come on top, as with read_file.
            var maximumTotalBytes = 48_000
        }

        /// SDK facts under a failed build's API errors (spec 7.6).
        struct APIFacts: Codable, Equatable, Sendable {
            var enabled = true
            var maximumErrors = 3
            var maximumLinesPerError = 8
            var maximumBytes = 1_200
            /// The lookup never holds a failed result longer than this.
            var budgetMilliseconds = 300
            /// Swift files searched for a type the project declares itself.
            var maximumWorkspaceFiles = 400
        }

        /// The terminal refuses, unless the user approved the exact command, a
        /// command that removes the project, its Git data or LLMmini's own
        /// folder, or a whole top-level source folder.
        struct ProjectGuard: Codable, Equatable, Sendable {
            var enabled = true
            /// A top-level folder holding a file with one of these extensions
            /// is a source folder.
            var sourceExtensions: Set<String> = [
                "swift", "m", "mm", "h", "c", "cc", "cpp", "hpp", "metal", "py", "js", "ts", "tsx", "jsx",
                "rs", "go", "java", "kt", "rb", "cs", "sh", "pbxproj", "xcworkspacedata",
            ]
            /// Build output and caches: removing them is ordinary.
            var outputFolderNames: Set<String> = [
                ".build", "build", "DerivedData", ".swiftpm", "node_modules", "dist", "out", "target",
                ".next", "coverage", "__pycache__", ".pytest_cache", "venv", ".venv", "Pods", "Carthage",
                ".llmini-build", ".llmini-command-logs",
            ]
            /// Entries looked at to tell whether a folder holds source files.
            var maximumScannedEntries = 5_000
        }

        var editErrors = EditErrors()
        var syntaxLint = SyntaxLint()
        var readFiles = ReadFiles()
        var apiFacts = APIFacts()
        var projectGuard = ProjectGuard()

        /// The tools' numbers for a run: the experiment's file, if one is named.
        static func forRun() -> Self { AgentHarnessConfiguration.load().value.tools }
    }

    var passLog = PassLog()
    var projectState = ProjectState()
    var detectors = Detectors()
    var rebase = Rebase()
    var outputFilters = OutputFilters()
    var tools = Tools()
    var verifyApp = VerifyApp()

    static let `default` = AgentHarnessConfiguration()

    /// Read once per process, for the places that are not tied to one run.
    static let processWide = load()

    static let environmentKey = "LLMINI_HARNESS_CONFIGURATION"

    /// The configuration a run starts with: the defaults, or the experiment's file
    /// laid over them. A file that cannot be read keeps the defaults and says so.
    static func load(environment: [String: String] = ProcessInfo.processInfo.environment) -> (value: Self, source: String) {
        guard let path = environment[environmentKey], !path.isEmpty else { return (.default, "default") }
        do {
            let override = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path)))
            guard let changes = override as? [String: Any],
                  let base = try JSONSerialization.jsonObject(with: JSONEncoder().encode(Self.default)) as? [String: Any]
            else { return (.default, "default (unreadable override)") }
            let merged = try JSONSerialization.data(withJSONObject: merge(base, changes))
            return (try JSONDecoder().decode(Self.self, from: merged), "file")
        } catch {
            return (.default, "default (unreadable override)")
        }
    }

    private static func merge(_ base: [String: Any], _ changes: [String: Any]) -> [String: Any] {
        var result = base
        for (key, value) in changes {
            if let nested = value as? [String: Any], let existing = base[key] as? [String: Any] {
                result[key] = merge(existing, nested)
            } else {
                result[key] = value
            }
        }
        return result
    }
}

extension AgentHarnessConfiguration.ProjectState {
    /// A plan step requires a passing check after the last change to inputs
    /// that check reads. Prose and Git-only changes can leave its verdict intact.
    ///
    /// These files stay part of the project's state for the loop detectors: writing
    /// one is a step that changed the project. Only the plan gate looks past them.
    /// Whatever is not named here counts as a build input, so an unknown file costs
    /// one more check and never saves one. Names are compared without their case.
    struct BuildNeutralFiles: Codable, Equatable, Sendable {
        /// Git's own files, at any depth: no compiler, package manager or test
        /// runner the harness takes for a check reads them.
        var gitFileNames: Set<String> = [".gitignore", ".gitattributes"]
        /// Prose by its extension…
        var proseExtensions: Set<String> = ["md", "txt"]
        /// …or, for a name without an extension, by the name: LICENSE, README,
        /// also LICENSE-MIT and README_ru.
        var proseNames: Set<String> = ["readme", "license", "licence", "copying", "notice", "authors", "changelog"]
        /// Text a build reads all the same: CMake's lists, pip's requirement lists.
        var buildTextNames: Set<String> = ["cmakelists.txt"]
        var buildTextPrefixes: [String] = ["requirements", "constraints"]
        /// Prose in a folder a build or a test reads files from is an input: a
        /// target's resources, a fixture beside a test, a bundle, a DocC catalog.
        var inputFolderNames: Set<String> = ["sources", "source", "src", "tests", "test", "resources", "fixtures", "testdata"]
        var inputFolderSuffixes: [String] = [
            ".xcassets", ".bundle", ".lproj", ".docc", ".xcodeproj", ".xcworkspace", ".playground", ".app", ".framework",
        ]

        /// Whether a change to the file at `relativePath` (from the project's
        /// root) cannot change what a build or a test run does.
        func contains(_ relativePath: String) -> Bool {
            let parts = relativePath.split(separator: "/").map { $0.lowercased() }
            guard let name = parts.last else { return false }
            if gitFileNames.contains(name) { return true }
            let fileExtension = (name as NSString).pathExtension
            let prose = fileExtension.isEmpty
                ? proseNames.contains { name == $0 || name.hasPrefix($0 + "-") || name.hasPrefix($0 + "_") }
                : proseExtensions.contains(fileExtension) && !buildTextNames.contains(name)
                    && !buildTextPrefixes.contains(where: name.hasPrefix)
            guard prose else { return false }
            return !parts.dropLast().contains { folder in
                inputFolderNames.contains(folder) || inputFolderSuffixes.contains(where: folder.hasSuffix)
            }
        }
    }
}

extension AgentHarnessConfiguration {
    /// verify_app (spec 6.7): how long it waits for a program and how much of
    /// its window it reports. Times are in seconds.
    struct VerifyApp: Codable, Equatable, Sendable {
        /// The longest wait for the program's first window (spec 6.7: ≤ 10 s).
        var windowWaitSeconds: Double = 10
        /// How often the wait looks for the window, and for its accessibility elements.
        var pollSeconds: Double = 0.25
        /// After the window appears, before the first reading: SwiftUI builds
        /// its accessibility elements after the window is on screen.
        var launchSettleSeconds: Double = 0.5
        /// A window that shows no accessibility elements is read again for this long.
        var elementWaitSeconds: Double = 2
        /// A program that does not answer a reading (busy or hung main thread)
        /// is asked again for this long before the check says it stopped answering.
        var unansweredWaitSeconds: Double = 3
        /// After each step, before the window is read again.
        var stepSettleSeconds: Double = 0.3
        /// The whole check from the launch to the last reading; steps after it
        /// are not run. It stays below the tool's own limit of 120 s, which
        /// leaves time to quit the program.
        var totalSeconds: Double = 90
        /// One accessibility request waits this long for the program.
        var requestTimeoutSeconds: Double = 1
        /// One reading of the windows stops after this long, this many
        /// elements or this depth, and says that it stopped.
        var readSeconds: Double = 3
        var maximumElementsRead = 1_500
        var maximumDepth = 40
        var maximumWindows = 4
        /// Steps in one call, and the text one step may type.
        var maximumSteps = 30
        var maximumTypedBytes = 1_024
        /// What the result shows: control labels, texts per reading, bytes of
        /// one label or text, labels named when a click finds no match, the
        /// program's last output after a crash, and the whole result.
        var maximumLabels = 60
        var maximumTexts = 30
        /// After a step, a reading with at most this many texts is shown
        /// whole; a longer one shows the texts that came and went.
        var maximumWholeTexts = 8
        var maximumTextBytes = 120
        var maximumLabelsInError = 40
        var maximumOutputBytes = 2_048
        var maximumResultBytes = 8 * 1_024
    }
}
