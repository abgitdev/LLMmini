import Foundation

/// A small, user-authored contract frozen at the beginning of an Agent run.
///
/// The resolver below deliberately recognizes only a narrow explicit grammar.
/// Repository content, system instructions, memory, and model output must never
/// be passed to it as authority for widening this contract.
struct AgentTaskContract: Codable, Hashable, Sendable {
    static let currentSchemaVersion = 1
    static let maximumRequiredReadPaths = 16
    static let maximumRequiredGitDiffScopes = 2
    static let maximumRequiredFileContents = 16

    enum GitDiffScope: String, Codable, Hashable, Sendable {
        case working
        case staged
    }

    /// A reviewed literal requirement, separate from permission to change the
    /// file. Runtime verification must read through WorkspacePathPolicy again;
    /// a historical read or a model completion claim cannot satisfy it.
    struct FileContentCriterion: Codable, Hashable, Sendable {
        static let maximumExpectedTextBytes = 16 * 1_024

        let path: String
        let expectedText: String

        init(path: String, expectedText: String) throws {
            let path = try AgentTaskContractPathPolicy.validatedReadPath(path)
            guard !expectedText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  !expectedText.contains("\0") else {
                throw AgentTaskContractError.invalidExpectedFileText
            }
            guard expectedText.utf8.count <= Self.maximumExpectedTextBytes else {
                throw AgentTaskContractError.expectedFileTextTooLarge
            }
            self.path = path
            self.expectedText = expectedText
        }

        // Swift String equality folds canonically equivalent Unicode. A literal
        // file requirement must retain distinct byte sequences during deduplication.
        static func == (lhs: Self, rhs: Self) -> Bool {
            lhs.path == rhs.path
                && lhs.expectedText.utf8.elementsEqual(rhs.expectedText.utf8)
        }

        func hash(into hasher: inout Hasher) {
            hasher.combine(path)
            hasher.combine(Data(expectedText.utf8))
        }

        private enum CodingKeys: CodingKey { case path, expectedText }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            do {
                try self.init(
                    path: container.decode(String.self, forKey: .path),
                    expectedText: container.decode(String.self, forKey: .expectedText)
                )
            } catch {
                throw DecodingError.dataCorrupted(.init(
                    codingPath: decoder.codingPath,
                    debugDescription: error.localizedDescription
                ))
            }
        }
    }

    struct ProjectCommand: Codable, Hashable, Sendable {
        enum Action: String, Codable, CaseIterable, Sendable { case build, test }
        let packageManifestPath: String
        let action: Action

        init(packageManifestPath: String, action: Action) throws {
            let path = try AgentTaskContractPathPolicy.validatedReadPath(packageManifestPath)
            guard path.split(separator: "/").last == "Package.swift" else {
                throw AgentTaskContractError.invalidSwiftPackageManifestPath(path)
            }
            self.packageManifestPath = path
            self.action = action
        }

        private enum CodingKeys: CodingKey { case packageManifestPath, action }
        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            try self.init(packageManifestPath: c.decode(String.self, forKey: .packageManifestPath),
                          action: c.decode(Action.self, forKey: .action))
        }

        func isSatisfied(by receipt: AgentRuntime.ProjectCommandReceipt) -> Bool {
            receipt.commandKind == "swift" && receipt.packageManifestPath == packageManifestPath
                && receipt.action == action.rawValue && receipt.verificationSucceeded
        }
    }

    struct SwiftFocusedTestConstraint: Codable, Hashable, Sendable {
        static let maximumFilterBytes = 256
        static let maximumRequiredTestCount = 10_000

        let packageManifestPath: String
        let filter: String
        let requiredPassingTestCount: Int

        var managedBuildDirectoryPath: String {
            let directory = packageManifestPath
                .split(separator: "/")
                .dropLast()
                .joined(separator: "/")
            return directory + "/.llmini-build"
        }

        init(
            packageManifestPath: String,
            filter: String,
            requiredPassingTestCount: Int
        ) throws {
            let manifest = try AgentTaskContractPathPolicy.validatedReadPath(
                packageManifestPath
            )
            guard manifest.split(separator: "/").last == "Package.swift" else {
                throw AgentTaskContractError.invalidSwiftPackageManifestPath(
                    packageManifestPath
                )
            }
            guard Self.isValidFilter(filter) else {
                throw AgentTaskContractError.invalidSwiftTestFilter(filter)
            }
            guard (1...Self.maximumRequiredTestCount)
                .contains(requiredPassingTestCount) else {
                throw AgentTaskContractError.requiredTestCountOutOfRange(
                    requiredPassingTestCount
                )
            }
            self.packageManifestPath = manifest
            self.filter = filter
            self.requiredPassingTestCount = requiredPassingTestCount
        }

        private enum CodingKeys: String, CodingKey {
            case packageManifestPath
            case filter
            case requiredPassingTestCount
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            let manifest = try container.decode(
                String.self,
                forKey: .packageManifestPath
            )
            let filter = try container.decode(String.self, forKey: .filter)
            let count = try container.decode(
                Int.self,
                forKey: .requiredPassingTestCount
            )
            do {
                self = try Self(
                    packageManifestPath: manifest,
                    filter: filter,
                    requiredPassingTestCount: count
                )
            } catch {
                throw DecodingError.dataCorrupted(.init(
                    codingPath: decoder.codingPath,
                    debugDescription: error.localizedDescription
                ))
            }
        }

        func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(packageManifestPath, forKey: .packageManifestPath)
            try container.encode(filter, forKey: .filter)
            try container.encode(
                requiredPassingTestCount,
                forKey: .requiredPassingTestCount
            )
        }

        private static func isValidFilter(_ filter: String) -> Bool {
            guard !filter.isEmpty,
                  filter.utf8.count <= maximumFilterBytes,
                  filter == filter.trimmingCharacters(in: .whitespacesAndNewlines)
            else { return false }
            let allowedPunctuation = CharacterSet(charactersIn: "_./:-")
            return filter.unicodeScalars.allSatisfy {
                CharacterSet.alphanumerics.contains($0)
                    || allowedPunctuation.contains($0)
            }
        }
    }

    /// App-owned repair data for a refused request, derived only from the
    /// validated frozen contract. Never retain model-supplied field values in
    /// recovery instructions or infer this authority from provider text.
    struct FocusedCommandCorrection: Codable, Hashable, Sendable {
        enum Field: String, Codable, CaseIterable, Hashable, Sendable {
            case kind, path, action, filter, configuration
        }

        enum Problem: String, Codable, Hashable, Sendable {
            case missing, wrongType, wrongValue

            var description: String {
                switch self {
                case .missing: "missing"
                case .wrongType: "must be a string"
                case .wrongValue: "does not match the frozen test"
                }
            }
        }

        struct Issue: Codable, Hashable, Sendable {
            let field: Field
            let problem: Problem
        }

        static let maximumObservationBytes = 12 * 1_024
        private static let maximumExampleBytes = 10 * 1_024

        let expected: SwiftFocusedTestConstraint
        let issues: [Issue]

        fileprivate init(expected: SwiftFocusedTestConstraint, issues: [Issue]) {
            self.expected = expected
            self.issues = Field.allCases.compactMap { field in
                issues.first { $0.field == field }
            }
        }

        private enum CodingKeys: CodingKey { case expected, issues }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            let expected = try container.decode(SwiftFocusedTestConstraint.self, forKey: .expected)
            let issues = try container.decode([Issue].self, forKey: .issues)
            guard !issues.isEmpty, issues.count <= Field.allCases.count,
                  Set(issues.map(\.field)).count == issues.count else {
                throw DecodingError.dataCorruptedError(
                    forKey: .issues, in: container,
                    debugDescription: "A frozen command correction needs one bounded issue per field."
                )
            }
            self.init(expected: expected, issues: issues)
        }

        var issueDescription: String {
            issues.map { "\($0.field.rawValue): \($0.problem.description)" }
                .joined(separator: "; ")
        }

        /// The example is a complete JSON object or is absent. A partial call
        /// must never be presented as an executable correction.
        var correctedCallJSON: String? {
            struct Example: Encodable {
                let name: String
                let arguments: [String: String]
            }
            let example = Example(name: WorkspaceCommandToolbox.toolName, arguments: [
                "kind": "swift", "path": expected.packageManifestPath,
                "action": "test", "filter": expected.filter, "configuration": "debug",
            ])
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
            guard let data = try? encoder.encode(example),
                  data.count <= Self.maximumExampleBytes else { return nil }
            return String(data: data, encoding: .utf8)
        }

        var modelInstruction: String {
            let explanation = """
                This request was not executed. Correct these typed fields: \(issueDescription).
                Submit a new call for the frozen test only if the task still requires it. Normal one-shot command approval is still required. Put the selector in filter; do not put flags in arguments. This guidance does not authorize another command or prove that a test ran.
                """
            guard let correctedCallJSON else {
                return explanation + "\nThe complete correction exceeds its display limit; use the original frozen contract. No partial call is provided."
            }
            return explanation + "\nCorrected typed call:\n" + correctedCallJSON
        }
    }

    let schemaVersion: Int
    /// Nil means that the prompt did not declare an exact mutation-path gate.
    /// A non-nil value is sorted and contains only unique qualified paths.
    let exactAllowedMutationPaths: [String]?
    /// Nil preserves the product's normal segmented action-budget policy.
    let hardLifetimeActionLimit: Int?
    let requiredSwiftFocusedTest: SwiftFocusedTestConstraint?
    /// Explicit model-requested reads required before completion. Automatic
    /// context snippets are not receipts. Nil also represents legacy contracts
    /// that predate this field; never rederive their reads during Resume.
    let requiredReadPaths: [String]?
    /// Explicit read-only Git inspection required before completion. A missing
    /// legacy field stays nil; Resume must not infer new scope obligations.
    let requiredGitDiffScopes: [GitDiffScope]?
    let requiredProjectCommand: ProjectCommand?
    /// Missing legacy data stays nil. Only explicit reviewed edits create these
    /// criteria; neither Resume nor natural-language inference invents them.
    let requiredFileContents: [FileContentCriterion]?
    /// Goal execution is explicitly enabled in review. Legacy and ordinary
    /// contracts retain nil instead of acquiring budgets during Resume.
    let goalPolicy: AgentGoalPolicy?

    init(
        exactAllowedMutationPaths: [String]? = nil,
        hardLifetimeActionLimit: Int? = nil,
        requiredSwiftFocusedTest: SwiftFocusedTestConstraint? = nil,
        requiredReadPaths: [String]? = nil,
        requiredGitDiffScopes: [GitDiffScope]? = nil,
        requiredProjectCommand: ProjectCommand? = nil,
        requiredFileContents: [FileContentCriterion]? = nil,
        goalPolicy: AgentGoalPolicy? = nil
    ) throws {
        self.requiredProjectCommand = requiredProjectCommand
        let paths = try exactAllowedMutationPaths.map { rawPaths in
            try rawPaths.map(AgentTaskContractPathPolicy.validatedQualifiedPath)
        }
        let normalizedPaths = paths.flatMap { values -> [String]? in
            let values = Array(Set(values)).sorted()
            return values.isEmpty ? nil : values
        }
        let reads = try requiredReadPaths.map { rawPaths -> [String] in
            guard rawPaths.count <= Self.maximumRequiredReadPaths else {
                throw AgentTaskContractError.tooManyRequiredReadPaths
            }
            return try Array(Set(rawPaths.map(
                AgentTaskContractPathPolicy.validatedReadPath
            ))).sorted()
        }
        let diffScopes = try requiredGitDiffScopes.map { scopes in
            guard scopes.count <= Self.maximumRequiredGitDiffScopes else {
                throw AgentTaskContractError.tooManyRequiredGitDiffScopes
            }
            return Array(Set(scopes)).sorted { $0.rawValue < $1.rawValue }
        }
        let contents = try requiredFileContents.map { criteria in
            guard criteria.count <= Self.maximumRequiredFileContents else {
                throw AgentTaskContractError.tooManyRequiredFileContents
            }
            return Array(Set(criteria)).sorted {
                if $0.path != $1.path { return $0.path < $1.path }
                return $0.expectedText.utf8.lexicographicallyPrecedes($1.expectedText.utf8)
            }
        }
        if let hardLifetimeActionLimit,
           !(1...256).contains(hardLifetimeActionLimit) {
            throw AgentTaskContractError.actionLimitOutOfRange(
                hardLifetimeActionLimit
            )
        }
        if goalPolicy != nil, requiredSwiftFocusedTest == nil,
           requiredProjectCommand == nil, contents?.isEmpty != false {
            throw AgentTaskContractError.goalRequiresVerifiableCriterion
        }
        self.schemaVersion = Self.currentSchemaVersion
        self.exactAllowedMutationPaths = normalizedPaths
        self.hardLifetimeActionLimit = hardLifetimeActionLimit
        self.requiredSwiftFocusedTest = requiredSwiftFocusedTest
        self.requiredReadPaths = reads.flatMap { $0.isEmpty ? nil : $0 }
        self.requiredGitDiffScopes = diffScopes.flatMap { $0.isEmpty ? nil : $0 }
        self.requiredFileContents = contents.flatMap { $0.isEmpty ? nil : $0 }
        self.goalPolicy = goalPolicy
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion
        case exactAllowedMutationPaths
        case hardLifetimeActionLimit
        case requiredSwiftFocusedTest
        case requiredReadPaths
        case requiredGitDiffScopes
        case requiredProjectCommand
        case requiredFileContents
        case goalPolicy
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let version = try container.decode(Int.self, forKey: .schemaVersion)
        guard version == Self.currentSchemaVersion else {
            throw DecodingError.dataCorruptedError(
                forKey: .schemaVersion,
                in: container,
                debugDescription: "Unsupported AgentTaskContract schema version \(version)"
            )
        }
        let paths = try container.decodeIfPresent(
            [String].self,
            forKey: .exactAllowedMutationPaths
        )
        let limit = try container.decodeIfPresent(
            Int.self,
            forKey: .hardLifetimeActionLimit
        )
        let focusedTest = try container.decodeIfPresent(
            SwiftFocusedTestConstraint.self,
            forKey: .requiredSwiftFocusedTest
        )
        let reads = try container.decodeIfPresent([String].self, forKey: .requiredReadPaths)
        let diffScopes = try container.decodeIfPresent(
            [GitDiffScope].self, forKey: .requiredGitDiffScopes
        )
        do {
            self = try Self(
                exactAllowedMutationPaths: paths,
                hardLifetimeActionLimit: limit,
                requiredSwiftFocusedTest: focusedTest,
                requiredReadPaths: reads,
                requiredGitDiffScopes: diffScopes,
                requiredProjectCommand: container.decodeIfPresent(ProjectCommand.self, forKey: .requiredProjectCommand),
                requiredFileContents: container.decodeIfPresent([FileContentCriterion].self, forKey: .requiredFileContents),
                goalPolicy: container.decodeIfPresent(AgentGoalPolicy.self, forKey: .goalPolicy)
            )
        } catch {
            throw DecodingError.dataCorrupted(.init(
                codingPath: decoder.codingPath,
                debugDescription: error.localizedDescription
            ))
        }
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(schemaVersion, forKey: .schemaVersion)
        try container.encodeIfPresent(
            exactAllowedMutationPaths,
            forKey: .exactAllowedMutationPaths
        )
        try container.encodeIfPresent(
            hardLifetimeActionLimit,
            forKey: .hardLifetimeActionLimit
        )
        try container.encodeIfPresent(
            requiredSwiftFocusedTest,
            forKey: .requiredSwiftFocusedTest
        )
        try container.encodeIfPresent(requiredReadPaths, forKey: .requiredReadPaths)
        try container.encodeIfPresent(requiredGitDiffScopes, forKey: .requiredGitDiffScopes)
        try container.encodeIfPresent(requiredProjectCommand, forKey: .requiredProjectCommand)
        try container.encodeIfPresent(requiredFileContents, forKey: .requiredFileContents)
        try container.encodeIfPresent(goalPolicy, forKey: .goalPolicy)
    }

    /// Read obligations constrain completion only. They must not opt an
    /// otherwise ordinary task into mutation/process/delegation restrictions.
    var isStrictlyBounded: Bool {
        exactAllowedMutationPaths != nil
            || hardLifetimeActionLimit != nil
            || requiredSwiftFocusedTest != nil
            || requiredProjectCommand != nil
    }

    /// Central fail-closed tool boundary for a frozen contract. This runs in
    /// ToolRuntime before any provider can request approval or touch disk.
    func validate(
        call: AgentRuntime.ToolCall,
        permission: AgentRuntime.ToolPermission
    ) throws {
        let delegates = call.name == SubagentToolProvider.toolName
            || call.name == CouncilToolProvider.toolName
        if delegates, isStrictlyBounded || goalPolicy != nil {
            throw AgentRuntime.ToolError.policyRejected(
                "Delegated inference is unavailable for a contract-bound task because child actions cannot bypass the shared file and action limits."
            )
        }
        guard isStrictlyBounded else { return }

        switch permission {
        case .readOnly:
            return
        case .workspaceMutation:
            try validateMutation(call)
        case .processExecution:
            try validateProcess(call)
        case .computerControl, .networkAccess, .destructive:
            throw AgentRuntime.ToolError.policyRejected(
                "This capability is unavailable for a contract-bound task."
            )
        }
    }

    func netMutationIsSatisfied(by snapshot: RunNetMutationSnapshot) -> Bool {
        let changed = Set(snapshot.changedPaths)
        guard !changed.isEmpty else { return false }
        guard let exactAllowedMutationPaths else { return true }
        return changed.isSubset(of: Set(exactAllowedMutationPaths))
    }

    func focusedTestIsSatisfied(
        by receipt: AgentRuntime.ProjectCommandReceipt
    ) -> Bool {
        guard let requiredSwiftFocusedTest else {
            return receipt.verificationSucceeded
        }
        return receipt.commandKind == WorkspaceCommandKind.swift.rawValue
            && receipt.action == XcodeBuildAction.test.rawValue
            && receipt.packageManifestPath
                == requiredSwiftFocusedTest.packageManifestPath
            && receipt.testFilter == requiredSwiftFocusedTest.filter
            && receipt.configuration == "debug"
            && receipt.processExitStatus == 0
            && receipt.terminationSignal == nil
            && receipt.executedTests
                == requiredSwiftFocusedTest.requiredPassingTestCount
            && receipt.passedTests
                == requiredSwiftFocusedTest.requiredPassingTestCount
            && (exactAllowedMutationPaths == nil
                || receipt.workspaceEffect == .unchanged)
    }

    private func validateMutation(_ call: AgentRuntime.ToolCall) throws {
        guard let allowed = exactAllowedMutationPaths else { return }
        let requested: [String]
        switch call.name {
        case "write_file", "edit_file", "replace_file_lines", "patch":
            guard let path = call.arguments["path"]?.asString() else {
                throw AgentRuntime.ToolError.policyRejected(
                    "A contract-bound mutation requires an explicit path."
                )
            }
            requested = [path]
        case "git_add", "git_restore":
            guard let paths = call.arguments["paths"]?.asStringArray(),
                  !paths.isEmpty else {
                throw AgentRuntime.ToolError.policyRejected(
                    "A contract-bound Git mutation requires explicit paths."
                )
            }
            requested = paths
        default:
            throw AgentRuntime.ToolError.policyRejected(
                "\(call.name) has no exact-path proof and is unavailable for a contract-bound task."
            )
        }
        let allowedSet = Set(allowed)
        guard requested.allSatisfy(allowedSet.contains) else {
            throw AgentRuntime.ToolError.policyRejected(
                "Mutation path is outside the frozen task allowlist: \(allowed.joined(separator: ", "))."
            )
        }
    }

    private func validateProcess(_ call: AgentRuntime.ToolCall) throws {
        var call = call
        if call.name == WorkspaceCommandToolbox.toolName,
           let arguments = try? WorkspaceCommandToolbox.normalizedArguments(call.arguments) {
            call = .init(id: call.id, name: call.name, arguments: arguments)
        }
        if let command = requiredProjectCommand, requiredSwiftFocusedTest == nil {
            guard call.name == WorkspaceCommandToolbox.toolName,
                  call.arguments["kind"]?.asString() == "swift",
                  call.arguments["path"]?.asString() == command.packageManifestPath,
                  call.arguments["action"]?.asString() == command.action.rawValue,
                  call.arguments["filter"]?.asString()?.isEmpty != false else {
                throw AgentRuntime.ToolError.policyRejected("Only the reviewed project command is available for this task.")
            }
            return
        }
        guard requiredSwiftFocusedTest != nil else {
            if exactAllowedMutationPaths != nil {
                throw AgentRuntime.ToolError.policyRejected(
                    "Process execution is unavailable with an exact file allowlist unless the task also declares one frozen focused test."
                )
            }
            return
        }
        guard call.name == WorkspaceCommandToolbox.toolName else {
            throw AgentRuntime.ToolError.policyRejected(
                "Only the frozen focused Swift test is available for this contract-bound task."
            )
        }
        if let correction = focusedCommandCorrection(for: call) {
            throw AgentRuntime.ToolError.frozenFocusedCommandMismatch(correction)
        }
    }

    /// Schema validation runs first in ToolRuntime. It may use this same
    /// projection for missing or mistyped frozen fields, after checking that
    /// the registered command and process permission are actually available.
    func focusedCommandCorrection(
        for call: AgentRuntime.ToolCall
    ) -> FocusedCommandCorrection? {
        var call = call
        if call.name == WorkspaceCommandToolbox.toolName,
           let arguments = try? WorkspaceCommandToolbox.normalizedArguments(call.arguments) {
            call = .init(id: call.id, name: call.name, arguments: arguments)
        }
        guard call.name == WorkspaceCommandToolbox.toolName,
              let required = requiredSwiftFocusedTest else { return nil }
        let expected: [(FocusedCommandCorrection.Field, String)] = [
            (.kind, "swift"), (.path, required.packageManifestPath),
            (.action, "test"), (.filter, required.filter), (.configuration, "debug"),
        ]
        let issues: [FocusedCommandCorrection.Issue] = expected.compactMap { field, value in
            guard let supplied = call.arguments[field.rawValue] else {
                return field == .configuration ? nil : .init(field: field, problem: .missing)
            }
            guard let string = supplied.asString() else {
                return .init(field: field, problem: .wrongType)
            }
            return string == value ? nil : .init(field: field, problem: .wrongValue)
        }
        guard !issues.isEmpty else { return nil }
        return .init(expected: required, issues: issues)
    }
}

/// Editable proposals are never parsed from model output. Confirmation creates
/// the same validated, Codable contract used by ToolRuntime and Resume.
struct AgentTaskContractDraft {
    struct FileContentDraft: Identifiable {
        let id = UUID()
        var path = ""
        var expectedText = ""
    }

    var mutationPaths = ""
    var readPaths = ""
    var command = ""
    var manifest = "Package.swift"
    var testFilter = ""
    var testCount = ""
    var actionLimit = ""
    var workingDiff = false
    var stagedDiff = false
    var fileContents: [FileContentDraft] = []
    var goalEnabled = false
    var goalMinutes = "30"
    var goalSteps = "48"
    var goalAttempts = "24"
    var goalRepeatedStates = "3"
    var parsingError: String?
    private var restoredGoalPolicy: AgentGoalPolicy?

    init(contract: AgentTaskContract) {
        mutationPaths = contract.exactAllowedMutationPaths?.joined(separator: "\n") ?? ""
        readPaths = contract.requiredReadPaths?.joined(separator: "\n") ?? ""
        actionLimit = contract.hardLifetimeActionLimit.map(String.init) ?? ""
        workingDiff = contract.requiredGitDiffScopes?.contains(.working) == true
        stagedDiff = contract.requiredGitDiffScopes?.contains(.staged) == true
        fileContents = contract.requiredFileContents?.map {
            FileContentDraft(path: $0.path, expectedText: $0.expectedText)
        } ?? []
        if let policy = contract.goalPolicy {
            goalEnabled = true
            goalMinutes = String(policy.maximumDurationSeconds / 60)
            goalSteps = String(policy.maximumSteps)
            goalAttempts = String(policy.maximumAttempts)
            goalRepeatedStates = String(policy.maximumRepeatedState)
            restoredGoalPolicy = policy
        }
        if let test = contract.requiredSwiftFocusedTest {
            command = "test"
            manifest = test.packageManifestPath
            testFilter = test.filter
            testCount = String(test.requiredPassingTestCount)
        } else if let required = contract.requiredProjectCommand {
            command = required.action.rawValue
            manifest = required.packageManifestPath
        }
    }

    init(prompt: String) {
        do {
            let parsed = try AgentTaskContractResolver.resolve(explicitUserPrompt: prompt)
            mutationPaths = parsed?.exactAllowedMutationPaths?.joined(separator: "\n") ?? ""
            readPaths = parsed?.requiredReadPaths?.joined(separator: "\n") ?? ""
            actionLimit = parsed?.hardLifetimeActionLimit.map(String.init) ?? ""
            workingDiff = parsed?.requiredGitDiffScopes?.contains(.working) == true
            stagedDiff = parsed?.requiredGitDiffScopes?.contains(.staged) == true
            if let test = parsed?.requiredSwiftFocusedTest {
                command = "test"; manifest = test.packageManifestPath
                testFilter = test.filter; testCount = String(test.requiredPassingTestCount)
            }
        } catch { parsingError = error.localizedDescription }
        // These are visible suggestions only; runtime parsing remains narrow.
        let text = AgentTaskContractResolver.authorityText(from: prompt)
        var recognizedLines = Set<String>()
        for clause in text.components(separatedBy: .newlines) {
            let line = clause.trimmingCharacters(in: .whitespaces)
            guard !line.contains("?"), !line.lowercased().contains("если") else { continue }
            for (pattern, isMutation) in [
                (#"(?i)^(?:измени|изменяй|редактируй|исправь)\s+только\s+(.+?)[.!]?$"#, true),
                (#"(?i)^(?:прочитай|прочти|изучи)\s+(.+?)[.!]?$"#, false)
            ] {
                guard let regex = try? NSRegularExpression(pattern: pattern),
                      let match = regex.firstMatch(in: line, range: NSRange(line.startIndex..., in: line)),
                      let range = Range(match.range(at: 1), in: line) else { continue }
                let raw = String(line[range]).replacingOccurrences(of: "`", with: "")
                    .replacingOccurrences(of: " и ", with: ",")
                let paths = raw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
                guard !paths.isEmpty,
                      paths.allSatisfy({ (try? AgentTaskContractPathPolicy.validatedReadPath($0)) != nil
                          && !$0.contains(" ") }) else { continue }
                recognizedLines.insert(line)
                if isMutation { mutationPaths = (mutationPaths.split(separator: "\n").map(String.init) + paths.filter { !mutationPaths.split(separator: "\n").contains(Substring($0)) }).joined(separator: "\n") }
                else { readPaths = (readPaths.split(separator: "\n").map(String.init) + paths.filter { !readPaths.split(separator: "\n").contains(Substring($0)) }).joined(separator: "\n") }
            }
        }
        for line in text.components(separatedBy: .newlines).map({ $0.trimmingCharacters(in: .whitespaces) }) {
            if line.range(of: #"(?i)^(?:после правки\s+)?(?:запусти|выполни|прогони)\s+`?swift (?:test|build)`?[.!]?$"#, options: .regularExpression) != nil {
                recognizedLines.insert(line)
            }
        }
        let nonemptyLines = Set(text.components(separatedBy: .newlines).map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty })
        if !nonemptyLines.isEmpty, nonemptyLines.isSubset(of: recognizedLines) { parsingError = nil }
        if command.isEmpty {
            let requirements = AgentRuntime.AgentCompletionGate.requirements(for: prompt)
            if text.range(of: #"(?im)^(?:после правки\s+)?(?:запусти|выполни|прогони)\s+`?swift test`?[.!]?$"#, options: .regularExpression) != nil {
                command = "test"
            } else if requirements.contains(.test) { command = "test" }
            else if requirements.contains(.build) { command = "build" }
        }
    }

    var isEmpty: Bool {
        [mutationPaths, readPaths, command, actionLimit].allSatisfy { $0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
            && !workingDiff && !stagedDiff && fileContents.isEmpty && !goalEnabled
    }

    func validated() throws -> AgentTaskContract {
        func paths(_ text: String) -> [String]? {
            let values = text.split(whereSeparator: { $0.isNewline }).map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
            return values.isEmpty ? nil : values
        }
        let limit: Int?
        if actionLimit.isEmpty { limit = nil }
        else {
            guard let number = Int(actionLimit), (1...256).contains(number) else { throw AgentTaskContractError.invalidActionLimit }
            limit = number
        }
        var focused: AgentTaskContract.SwiftFocusedTestConstraint?
        var projectCommand: AgentTaskContract.ProjectCommand?
        if !command.isEmpty {
            guard let action = AgentTaskContract.ProjectCommand.Action(rawValue: command) else {
                throw AgentTaskContractError.invalidSwiftFocusedTestCommand(command)
            }
            if action == .test, !testFilter.isEmpty || !testCount.isEmpty {
                guard let count = Int(testCount) else { throw AgentTaskContractError.missingRequiredSwiftTestCount }
                focused = try .init(packageManifestPath: manifest, filter: testFilter, requiredPassingTestCount: count)
            } else { projectCommand = try .init(packageManifestPath: manifest, action: action) }
        }
        let scopes: [AgentTaskContract.GitDiffScope] = (workingDiff ? [.working] : []) + (stagedDiff ? [.staged] : [])
        guard fileContents.count <= AgentTaskContract.maximumRequiredFileContents else {
            throw AgentTaskContractError.tooManyRequiredFileContents
        }
        let contents = try fileContents.map {
            try AgentTaskContract.FileContentCriterion(path: $0.path, expectedText: $0.expectedText)
        }
        let goal: AgentGoalPolicy?
        if goalEnabled {
            guard let minutes = Double(goalMinutes), minutes.isFinite,
                  let steps = Int(goalSteps), let attempts = Int(goalAttempts),
                  let repeated = Int(goalRepeatedStates) else {
                throw AgentTaskContractError.invalidGoalLimits
            }
            // Reopening a reviewed duration must not change its exact stored
            // seconds through a seconds/minutes floating-point round trip.
            let seconds: TimeInterval
            if let restored = restoredGoalPolicy,
               goalMinutes == String(restored.maximumDurationSeconds / 60) {
                seconds = restored.maximumDurationSeconds
            } else {
                seconds = minutes * 60
            }
            do {
                goal = try AgentGoalPolicy(maximumDurationSeconds: seconds,
                    maximumSteps: steps, maximumAttempts: attempts, maximumRepeatedState: repeated)
            } catch {
                throw AgentTaskContractError.invalidGoalLimits
            }
        } else {
            goal = nil
        }
        return try AgentTaskContract(exactAllowedMutationPaths: paths(mutationPaths), hardLifetimeActionLimit: limit,
            requiredSwiftFocusedTest: focused, requiredReadPaths: paths(readPaths),
            requiredGitDiffScopes: scopes.isEmpty ? nil : scopes, requiredProjectCommand: projectCommand,
            requiredFileContents: contents.isEmpty ? nil : contents, goalPolicy: goal)
    }
}

enum AgentTaskContractError: LocalizedError, Equatable, Sendable {
    case missingBacktickedMutationPath
    case missingRequiredReadPath
    case tooManyRequiredReadPaths
    case missingRequiredGitDiffScope
    case invalidRequiredGitDiffScope(String)
    case tooManyRequiredGitDiffScopes
    case tooManyRequiredFileContents
    case invalidExpectedFileText
    case expectedFileTextTooLarge
    case goalRequiresVerifiableCriterion
    case invalidGoalLimits
    case absolutePathNotAllowed(String)
    case pathTraversalNotAllowed(String)
    case pathMustBeQualified(String)
    case invalidPath(String)
    case invalidActionLimit
    case actionLimitOutOfRange(Int)
    case conflictingActionLimits
    case swiftFocusedTestCommandMustBeBackticked
    case invalidSwiftFocusedTestCommand(String)
    case missingRequiredSwiftTestCount
    case missingSwiftFocusedTestCommand
    case conflictingSwiftFocusedTests
    case invalidSwiftPackageManifestPath(String)
    case invalidSwiftTestFilter(String)
    case requiredTestCountOutOfRange(Int)
    case conflictingRequiredTestCounts
    case legacyRunRequiresNewTaskContract

    var errorDescription: String? {
        switch self {
        case .missingBacktickedMutationPath:
            "An exact mutation restriction must name a backticked workspace-relative path."
        case .missingRequiredReadPath:
            "An explicit read_file requirement must name one exact workspace-relative path."
        case .tooManyRequiredReadPaths:
            "An Agent task contract supports at most \(AgentTaskContract.maximumRequiredReadPaths) required read paths."
        case .missingRequiredGitDiffScope:
            "An explicit git_diff requirement must name one scope: with scope=working or with scope=staged."
        case .invalidRequiredGitDiffScope(let scope):
            "The required git_diff scope must be working or staged, not \(scope)."
        case .tooManyRequiredGitDiffScopes:
            "An Agent task contract supports at most \(AgentTaskContract.maximumRequiredGitDiffScopes) required Git diff scopes."
        case .tooManyRequiredFileContents:
            String(localized: "At most 16 expected file-content criteria are allowed.")
        case .invalidExpectedFileText:
            String(localized: "Expected file text must contain a non-whitespace character and cannot contain a null character.")
        case .expectedFileTextTooLarge:
            String(localized: "Expected file text cannot exceed 16 KiB.")
        case .goalRequiresVerifiableCriterion:
            String(localized: "Goal mode requires expected file text or a reviewed build or test.")
        case .invalidGoalLimits:
            String(localized: "Goal limits must be 0.5–1440 minutes, 1–256 steps, 1–256 attempts, and 2–16 repeated states.")
        case .absolutePathNotAllowed(let path):
            "Absolute paths are not allowed in an Agent task contract: \(path)"
        case .pathTraversalNotAllowed(let path):
            "Dot and parent traversal components are not allowed in an Agent task contract: \(path)"
        case .pathMustBeQualified(let path):
            "The contract path must be a full workspace-relative path, not a basename: \(path)"
        case .invalidPath(let path):
            "The Agent task contract contains an invalid path: \(path)"
        case .invalidActionLimit:
            "The explicit Agent action limit is not a supported integer or number word."
        case .actionLimitOutOfRange(let value):
            "The Agent action limit must be from 1 through 256, not \(value)."
        case .conflictingActionLimits:
            "The prompt declares conflicting Agent action limits."
        case .swiftFocusedTestCommandMustBeBackticked:
            "The required swift test --filter command must be written in one inline code span."
        case .invalidSwiftFocusedTestCommand(let command):
            "Unsupported focused Swift test command: \(command)"
        case .missingRequiredSwiftTestCount:
            "A focused Swift test contract must state exactly how many tests must pass."
        case .missingSwiftFocusedTestCommand:
            "An exact focused-test count requires a backticked swift test --filter command."
        case .conflictingSwiftFocusedTests:
            "The prompt declares conflicting focused Swift test commands."
        case .invalidSwiftPackageManifestPath(let path):
            "The focused Swift test must resolve to a qualified Package.swift path: \(path)"
        case .invalidSwiftTestFilter(let filter):
            "The focused Swift test filter is invalid: \(filter)"
        case .requiredTestCountOutOfRange(let value):
            "The required passing-test count is out of range: \(value)"
        case .conflictingRequiredTestCounts:
            "The prompt declares conflicting exact passing-test counts."
        case .legacyRunRequiresNewTaskContract:
            "This older Agent run predates frozen task contracts. Start a new Agent run so its file, action, test, and inspection constraints can be frozen before any tool is used."
        }
    }
}

/// Preserves the authority boundary across continuation and snapshot migration.
///
/// A frozen contract may be reused verbatim, including a frozen nil for an
/// ordinary current-generation task. An older snapshot cannot be upgraded by
/// reparsing a later render: if either its original task or the continuation
/// now expresses a controlled contract, the only safe path is a fresh run.
enum AgentTaskContractResumePolicy {
    static func resolve(
        frozenContract: AgentTaskContract?,
        originalExplicitUserPrompt: String?,
        isResuming: Bool,
        currentExplicitUserPrompt: String
    ) throws -> AgentTaskContract? {
        guard isResuming else {
            return try AgentTaskContractResolver.resolve(
                explicitUserPrompt: currentExplicitUserPrompt
            )
        }
        if let frozenContract {
            return frozenContract
        }

        if let originalExplicitUserPrompt,
           try AgentTaskContractResolver.resolve(
               explicitUserPrompt: originalExplicitUserPrompt
           ) != nil {
            throw AgentTaskContractError.legacyRunRequiresNewTaskContract
        }
        if try AgentTaskContractResolver.resolve(
            explicitUserPrompt: currentExplicitUserPrompt
        ) != nil {
            throw AgentTaskContractError.legacyRunRequiresNewTaskContract
        }
        return nil
    }
}

/// Resolves only constraints explicitly authored in the current user prompt.
/// Ambiguous or partially specified constraints fail closed instead of being
/// silently widened or inferred from repository contents.
enum AgentTaskContractResolver {
    static func resolve(
        explicitUserPrompt prompt: String
    ) throws -> AgentTaskContract? {
        let authorityPrompt = authorityText(from: prompt)
        let paths = try mutationPaths(in: authorityPrompt)
        let actionLimit = try hardActionLimit(in: authorityPrompt)
        let focusedTest = try swiftFocusedTest(in: authorityPrompt)
        let reads = try requiredReadPaths(in: authorityPrompt)
        let diffScopes = try requiredGitDiffScopes(in: authorityPrompt)
        guard paths != nil || actionLimit != nil || focusedTest != nil
                || reads != nil || diffScopes != nil else {
            return nil
        }
        return try AgentTaskContract(
            exactAllowedMutationPaths: paths,
            hardLifetimeActionLimit: actionLimit,
            requiredSwiftFocusedTest: focusedTest,
            requiredReadPaths: reads,
            requiredGitDiffScopes: diffScopes
        )
    }

    /// One explicitly named scope per imperative clause. Only the actual
    /// git_diff argument vocabulary is accepted; tool mentions, quoted tasks,
    /// questions and conditional suggestions do not create obligations.
    private static func requiredGitDiffScopes(
        in prompt: String
    ) throws -> [AgentTaskContract.GitDiffScope]? {
        let prefix = #"^\s*(?:(?:[-*+]\s+)|(?:[0-9]+[.)]\s+))?(?:(?:then|затем|потом)\s+)?(?:(?:please|пожалуйста),?\s+)?"#
        let directive = prefix + #"(?:call|use|вызови|используй)\s+git_diff(?=\s|[.!;]?$)"#
        var scopes: Set<AgentTaskContract.GitDiffScope> = []
        for clause in requiredReadAuthorityClauses(in: prompt) {
            guard !clause.contains("?"),
                  !hasMatch(pattern: #"\b(?:if|unless|если)\b"#, in: clause),
                  let match = firstMatch(pattern: directive, in: clause)
            else { continue }
            let tail = (clause as NSString).substring(from: NSMaxRange(match.range))
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard let scopeMatch = firstMatch(
                pattern: #"^(?:with|с(?:\s+параметром)?)\s+scope\s*=\s*(?:`([^`\r\n]+)`|([^\s,;`]+))(.*)$"#,
                in: tail
            ) else { throw AgentTaskContractError.missingRequiredGitDiffScope }
            let backticked = capture(scopeMatch, group: 1, in: tail)
            var rawScope = backticked ?? capture(scopeMatch, group: 2, in: tail) ?? ""
            if backticked == nil, rawScope.hasSuffix(".") || rawScope.hasSuffix("!") {
                rawScope.removeLast()
            }
            guard let scope = AgentTaskContract.GitDiffScope(rawValue: rawScope) else {
                throw AgentTaskContractError.invalidRequiredGitDiffScope(rawScope)
            }
            let suffix = (capture(scopeMatch, group: 3, in: tail) ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            // Preserve the coding prompt's "and inspect both patches" tail,
            // but never silently consume an additional scope or git_diff call.
            guard suffix.isEmpty || suffix == "." || suffix == "!" || suffix == ";"
                    || (!hasMatch(pattern: #"\b(?:scope\s*=|git_diff\b)"#, in: suffix)
                        && hasMatch(
                            pattern: #"^,?\s*(?:then\s+(?:return|answer)\b|and\s+inspect\b|затем\s+(?:верни|ответь)\b|и\s+(?:изучи|проверь|посмотри)\b)"#,
                            in: suffix
                        ))
            else { throw AgentTaskContractError.missingRequiredGitDiffScope }
            scopes.insert(scope)
        }
        return scopes.isEmpty ? nil : scopes.sorted { $0.rawValue < $1.rawValue }
    }

    /// A deliberately small imperative grammar, not generic file-name or
    /// semantic intent detection. Sentence boundaries permit a short task
    /// heading before "Call read_file for ...". Quoted/code spans cannot open
    /// a new directive, and examples/blockquote/indented-code lines are inert.
    private static func requiredReadPaths(in prompt: String) throws -> [String]? {
        let prefix = #"^\s*(?:(?:[-*+]\s+)|(?:[0-9]+[.)]\s+))?(?:(?:please|пожалуйста),?\s+)?"#
        let directive = prefix + #"(?:call\s+read_file\s+for|use\s+read_file\s+to\s+read|вызови\s+read_file\s+для|используй\s+read_file\s+для\s+чтения)(?:\s+|$)"#
        var paths: Set<String> = []
        for clause in requiredReadAuthorityClauses(in: prompt) {
            // Questions do not create an execution obligation, even when the
            // user quotes an imperative-like form without quotation marks.
            guard !clause.contains("?"),
                  let match = firstMatch(pattern: directive, in: clause)
            else { continue }
            let tail = (clause as NSString).substring(from: NSMaxRange(match.range))
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !tail.isEmpty,
                  let pathMatch = firstMatch(
                    pattern: #"^(?:`([^`\r\n]+)`|([^\s,;`]+))(.*)$"#,
                    in: tail
                  )
            else { throw AgentTaskContractError.missingRequiredReadPath }
            let backticked = capture(pathMatch, group: 1, in: tail)
            var path = backticked ?? capture(pathMatch, group: 2, in: tail) ?? ""
            if backticked == nil {
                if path.hasSuffix(".") || path.hasSuffix("!") { path.removeLast() }
                let barePunctuation = CharacterSet(charactersIn: "_./~:-")
                guard path.unicodeScalars.allSatisfy({
                    CharacterSet.alphanumerics.contains($0)
                        || barePunctuation.contains($0)
                }) else { throw AgentTaskContractError.invalidPath(path) }
            }
            let suffix = (capture(pathMatch, group: 3, in: tail) ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            // One directive names one path. Do not silently accept just the
            // first word of an unquoted spaced path or a multi-path list.
            guard suffix.isEmpty || suffix == "." || suffix == "!" || suffix == ";"
                    || hasMatch(
                        pattern: #"^,?\s*(?:then\b|start_line\b|line_count\b|затем\b|потом\b)"#,
                        in: suffix
                    )
            else { throw AgentTaskContractError.missingRequiredReadPath }
            paths.insert(try AgentTaskContractPathPolicy.validatedReadPath(path))
            guard paths.count <= AgentTaskContract.maximumRequiredReadPaths else {
                throw AgentTaskContractError.tooManyRequiredReadPaths
            }
        }
        return paths.isEmpty ? nil : paths.sorted()
    }

    private static func requiredReadAuthorityClauses(in prompt: String) -> [String] {
        var clauses: [String] = []
        var current = ""
        var closingQuote: Character?
        var exampleBlock = false
        var exampleHasContent = false
        var blockquoteBlock = false
        let quoteClosers: [Character: Character] = [
            "\"": "\"", "“": "”", "«": "»", "‘": "’", "`": "`",
        ]
        for line in prompt.components(separatedBy: .newlines) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { blockquoteBlock = false }
            if trimmed.hasPrefix(">") { blockquoteBlock = true }
            if trimmed.isEmpty, exampleHasContent {
                exampleBlock = false
                exampleHasContent = false
            }
            let isExampleIntroduction = hasMatch(
                pattern: #"^\s*(?:#{1,6}\s*)?(?:(?:(?:for|here\s+is|here\s+are|the\s+following(?:\s+is)?|this\s+is)\s+)?(?:an?\s+)?examples?\b|quoted\s+(?:text|prompt|task)\b|(?:please\s+)?(?:explain|translate|discuss|review)\b.*\b(?:example|quote|quoted)\b|(?:вот\s+)?пример[а-яё]*\b|например\b|цитат[а-яё]*\b|(?:объясни|переведи|разбери)\b.*\b(?:пример[а-яё]*|цитат[а-яё]*)\b)"#,
                in: trimmed
            )
            if isExampleIntroduction {
                exampleBlock = true
                exampleHasContent = !trimmed.hasSuffix(":")
            } else if exampleBlock, !trimmed.isEmpty {
                exampleHasContent = true
            }
            guard !exampleBlock, !blockquoteBlock,
                  !line.hasPrefix("    "), !line.hasPrefix("\t")
            else { continue }
            let characters = Array(line)
            for (offset, character) in characters.enumerated() {
                current.append(character)
                if let closer = closingQuote {
                    if character == closer { closingQuote = nil }
                    continue
                }
                if let closer = quoteClosers[character] {
                    closingQuote = closer
                    continue
                }
                // Apostrophes inside words are not quotation delimiters.
                if character == "'",
                   offset == 0 || !characters[offset - 1].isLetter {
                    closingQuote = "'"
                    continue
                }
                let nextIsBoundary = offset + 1 == characters.count
                    || characters[offset + 1].isWhitespace
                if (character == "." || character == "!" || character == "?"
                    || character == ";"), nextIsBoundary {
                    clauses.append(current)
                    current = ""
                }
            }
            if closingQuote == nil {
                clauses.append(current)
                current = ""
            } else {
                current += "\n"
            }
        }
        // An unclosed outer quote cannot open a new directive. Retain an
        // already-started clause so a direct command with an unterminated
        // backticked path fails closed instead of losing its obligation.
        if !current.isEmpty { clauses.append(current) }
        return clauses
    }

    /// Fenced Markdown is quoted/example content, not task authority. Keep line
    /// boundaries stable so the deliberately line-anchored grammar below sees
    /// only prose authored as an instruction outside a fence. An unclosed fence
    /// excludes the remainder of the prompt rather than failing open.
    static func authorityText(
        from prompt: String
    ) -> String {
        struct Fence {
            let marker: Character
            let length: Int
        }

        func markerRun(in line: Substring) -> (
            marker: Character,
            length: Int,
            remainder: Substring
        )? {
            var index = line.startIndex
            var leadingSpaces = 0
            while index < line.endIndex,
                  line[index] == " ",
                  leadingSpaces < 4 {
                leadingSpaces += 1
                index = line.index(after: index)
            }
            guard leadingSpaces <= 3,
                  index < line.endIndex,
                  line[index] == "`" || line[index] == "~"
            else { return nil }

            let marker = line[index]
            var length = 0
            while index < line.endIndex, line[index] == marker {
                length += 1
                index = line.index(after: index)
            }
            guard length >= 3 else { return nil }
            return (marker, length, line[index...])
        }

        var openFence: Fence?
        return prompt.split(
            separator: "\n",
            omittingEmptySubsequences: false
        ).map { line -> String in
            if let fence = openFence {
                if let candidate = markerRun(in: line),
                   candidate.marker == fence.marker,
                   candidate.length >= fence.length,
                   candidate.remainder.trimmingCharacters(
                       in: .whitespacesAndNewlines
                   ).isEmpty {
                    openFence = nil
                }
                return ""
            }

            guard let candidate = markerRun(in: line) else {
                return String(line)
            }
            // CommonMark does not recognize a backtick fence whose info string
            // contains another backtick. Treat it as ordinary prose as well.
            if candidate.marker == "`", candidate.remainder.contains("`") {
                return String(line)
            }
            openFence = Fence(
                marker: candidate.marker,
                length: candidate.length
            )
            return ""
        }.joined(separator: "\n")
    }

    private static let numberWords: [String: Int] = [
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "один": 1,
        "одна": 1,
        "одно": 1,
        "два": 2,
        "две": 2,
        "три": 3,
        "четыре": 4,
        "пять": 5,
        "шесть": 6,
        "семь": 7,
        "восемь": 8,
        "девять": 9,
        "десять": 10,
    ]

    private static let numberToken =
        #"(?:[0-9]{1,5}|one|two|three|four|five|six|seven|eight|nine|ten|один|одна|одно|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять)"#

    private static func mutationPaths(in prompt: String) throws -> [String]? {
        var sawDirective = false
        var paths: [String] = []
        for line in prompt.components(separatedBy: .newlines) {
            guard let clause = explicitMutationDirectiveClause(line) else {
                continue
            }
            sawDirective = true
            let spans = mutationPathSpans(in: clause)
            guard !spans.isEmpty else {
                throw AgentTaskContractError.missingBacktickedMutationPath
            }
            for span in spans {
                paths.append(
                    try AgentTaskContractPathPolicy.validatedQualifiedPath(span)
                )
            }
        }
        guard sawDirective else { return nil }
        guard !paths.isEmpty else {
            throw AgentTaskContractError.missingBacktickedMutationPath
        }
        return Array(Set(paths)).sorted()
    }

    private static func isExplicitMutationDirective(_ line: String) -> Bool {
        // A question anywhere in the same clause is informational, not write
        // authority. Literal task-contract paths reject '?' independently.
        guard !line.contains("?") else { return false }
        let prefix = #"^\s*(?:(?:[-*+]\s+)|(?:[0-9]+[.)]\s+))?"#
        let patterns = [
            prefix + #"allowed\s+mutation\s+paths?\s*:"#,
            prefix + #"разреш[её]нн[а-яё]*\s+пут[ьия][а-яё]*\s+мутаци[ия]\s*:"#,
            prefix + #"(?:please\s+)?(?:modify|edit|change|write|mutate)\s+only(?:\s+the)?(?:\s+files?)?"#,
            prefix + #"(?:please\s+)?only\s+(?:modify|edit|change|write|mutate)(?:\s+the)?(?:\s+files?)?"#,
            prefix + #"only\s+`[^`\r\n]+`\s+(?:may|can|must|should)\s+be\s+(?:modified|edited|changed|written)"#,
            prefix + #"(?:пожалуйста,?\s+)?(?:измени|изменяй|изменять|изменить|меняй|редактируй|редактировать|исправь|исправляй|исправлять|мутируй|мутировать)\s+только(?:\s+файлы?)?"#,
            prefix + #"только\s+`[^`\r\n]+`\s+(?:можно|разрешено)\s+(?:изменять|изменить|редактировать|исправлять)"#,
        ]
        return patterns.contains { hasMatch(pattern: $0, in: line) }
    }

    /// Keeps references and negative clauses on the same prose line out of
    /// the mutation allowlist. Multiple positive paths remain supported inside
    /// the first directive clause (`Only modify `A` and `B``).
    private static func explicitMutationDirectiveClause(
        _ line: String
    ) -> String? {
        guard isExplicitMutationDirective(line) else { return nil }
        let boundaryPhrases = [
            " but ", " however ", " do not ", " don't ",
            " failing test", " the failing test", " test file",
            " но ", " не измен", " не редакт", " падающ",
            " тестовый файл", " файл тест",
        ]
        var insideCode = false
        var index = line.startIndex
        while index < line.endIndex {
            let character = line[index]
            if character == "`" {
                insideCode.toggle()
            } else if !insideCode {
                if character == ";" {
                    return String(line[..<index])
                }
                let suffix = line[index...].lowercased()
                if boundaryPhrases.contains(where: suffix.hasPrefix) {
                    return String(line[..<index])
                }
            }
            index = line.index(after: index)
        }
        return line
    }

    /// After the first path, accept only list delimiters. Prose such as
    /// "and inspect `Tests/...`" or "use `Tests/...` as reference" is not an
    /// allowlist, even though it contains another inline-code path.
    private static func mutationPathSpans(in clause: String) -> [String] {
        let pattern = #"(?<!`)`([^`\r\n]+)`(?!`)"#
        guard let regex = try? NSRegularExpression(pattern: pattern) else {
            return []
        }
        let source = clause as NSString
        let matches = regex.matches(
            in: clause,
            range: NSRange(location: 0, length: source.length)
        )
        guard let first = matches.first,
              first.numberOfRanges > 1 else { return [] }
        var accepted = [source.substring(with: first.range(at: 1))]
        var previous = first.range
        let allowedDelimiters: Set<String> = [
            ",", "and", ", and", "и", ", и",
        ]
        for match in matches.dropFirst() {
            let start = NSMaxRange(previous)
            let interstitial = source.substring(
                with: NSRange(location: start, length: match.range.location - start)
            )
            let delimiter = interstitial
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
            guard allowedDelimiters.contains(delimiter),
                  match.numberOfRanges > 1 else { break }
            accepted.append(source.substring(with: match.range(at: 1)))
            previous = match.range
        }
        return accepted
    }

    private static func hardActionLimit(in prompt: String) throws -> Int? {
        var prose = prompt.lowercased()
        // Examples and quoted identifiers are data, not a lifetime dispatch
        // contract. Fenced examples have already been removed by authorityText.
        for pattern in [#"`[^`\n]*`"#, #"\"[^\"\n]*\""#, #"«[^»\n]*»"#, #"“[^”\n]*”"#,
            #"(?<![\p{L}\p{N}])'[^'\n]*'(?![\p{L}\p{N}])"#] {
            prose = prose.replacingOccurrences(of: pattern, with: " ", options: .regularExpression)
        }
        // Decimal punctuation remains inside its number token. Do not combine
        // a monetary limit in one clause with an action mention in another.
        let clauses = prose.replacingOccurrences(of:
            #"[;!?\n]+|[.,](?=\s|$)|\s+(?:and|и)\s+(?=(?:(?:hard\s+)?(?:tool[\s-]*calls?|actions?|dispatch(?:es)?)\s+limit\b|maximum\b|max\b|at\s+most\b|no\s+more\s+than\b|максимум\b|не\s+более\b|(?:ж[её]стк[а-яё]*\s+)?лимит\b))"#,
            with: "\n", options: .regularExpression).components(separatedBy: .newlines)
        let boundary = #"(?<![\p{L}\p{N}_])"#
        let number = "(" + numberToken + #")(?![\p{L}\p{N}_]|[.,/+\-][0-9]|\s+(?:and\s+)?(?:"#
            + numberToken + #"|hundred|thousand|million|dozen|тысяч[а-яё]*|миллион[а-яё]*)(?![\p{L}\p{N}_]))"#
        let englishAction = #"(?:tool[\s-]*calls?|actions?|dispatch(?:es)?)(?![\p{L}\p{N}_])(?!(?:\s+)(?:identifiers?|ids?|fields?|buttons?|labels?|names?)\b)"#
        let russianAction = #"(?:вызов(?:а|ов|ы|у|ом|ами|ах|ам)?(?:\s+инструмент(?:а|ов|ы|у|ом|ами|ах|ам)?)?|действ(?:ие|ия|ий|ию|ии|иями|иям|иях))(?![\p{L}\p{N}_])"#
        let patterns = [
            boundary + #"(?:maximum|max|at\s+most|no\s+more\s+than)\s+"#
                + number
                + #"\s+"# + englishAction,
            boundary + #"(?:hard\s+)?"# + englishAction
                + #"\s+limit\s*(?:is|of|:|=|-\s)?\s*"#
                + number,
            boundary + #"(?:максимум|не\s+более)\s+"#
                + number
                + #"\s+"# + russianAction,
            boundary + #"(?:ж[её]стк[а-яё]*\s+)?лимит\s+"# + russianAction
                + #"\s*(?:в|:|=|-\s)?\s*"#
                + number,
            boundary + #"ж[её]стк[а-яё]*\s+лимит\s*(?:в|:|=|-\s)?\s*"# + number,
            boundary + #"лимит\s*(?:в|:|=|-\s)?\s*"# + number + #"\s+"# + russianAction,
        ]
        var rawValues: [String] = []
        for clause in clauses {
            let values = patterns.flatMap { capturedValues(pattern: $0, in: clause) }
            if values.isEmpty, containsActionLimitCue(clause, englishAction: englishAction, russianAction: russianAction) {
                throw AgentTaskContractError.invalidActionLimit
            }
            rawValues.append(contentsOf: values)
        }
        guard !rawValues.isEmpty else { return nil }
        let values = try rawValues.map { raw -> Int in
            guard let value = numberValue(raw) else {
                throw AgentTaskContractError.invalidActionLimit
            }
            guard (1...256).contains(value) else {
                throw AgentTaskContractError.actionLimitOutOfRange(value)
            }
            return value
        }
        let unique = Set(values)
        guard unique.count == 1, let value = unique.first else {
            throw AgentTaskContractError.conflictingActionLimits
        }
        return value
    }

    private static func containsActionLimitCue(_ clause: String, englishAction: String, russianAction: String) -> Bool {
        let boundary = #"(?<![\p{L}\p{N}_])"#
        let candidate = #"(?:[^\s;!?]{1,64}\s+){0,2}"#
        let patterns = [
            boundary + #"(?:maximum|max|at\s+most|no\s+more\s+than)\s+"# + candidate + englishAction,
            boundary + englishAction + #"\s+limit(?![\p{L}\p{N}_])"#,
            boundary + #"(?:максимум|не\s+более)\s+"# + candidate + russianAction,
            boundary + #"лимит\s+"# + russianAction,
            boundary + #"лимит\s*(?:в|:|=|-\s)?\s*"# + candidate + russianAction,
            boundary + #"ж[её]стк[а-яё]*\s+лимит(?![\p{L}\p{N}_])"#,
        ]
        return patterns.contains { hasMatch(pattern: $0, in: clause) }
    }

    private static func swiftFocusedTest(
        in prompt: String
    ) throws -> AgentTaskContract.SwiftFocusedTestConstraint? {
        let directiveLines = prompt.components(separatedBy: .newlines).filter {
            let lower = $0.lowercased()
            return lower.contains("swift test")
                && lower.contains("--filter")
                && isExplicitSwiftTestExecutionDirective($0)
        }
        // Merely discussing a command must not turn a read-only question into
        // authority to execute it. Only an anchored imperative is a contract.
        guard !directiveLines.isEmpty else {
            if try standaloneRequiredTestCount(in: prompt) != nil {
                throw AgentTaskContractError.missingSwiftFocusedTestCommand
            }
            return nil
        }
        let directiveText = directiveLines.joined(separator: "\n")
        let commandSpans = inlineCodeSpans(in: directiveText).filter {
            let command = $0.lowercased()
            return command.contains("swift test") && command.contains("--filter")
        }
        if commandSpans.isEmpty {
            throw AgentTaskContractError.swiftFocusedTestCommandMustBeBackticked
        }

        let requiredCounts = try exactTestCounts(in: prompt)
        guard let requiredCount = requiredCounts else {
            throw AgentTaskContractError.missingRequiredSwiftTestCount
        }

        let constraints = try commandSpans.map {
            try parsedSwiftFocusedTestCommand(
                $0,
                requiredPassingTestCount: requiredCount
            )
        }
        let unique = Set(constraints)
        guard unique.count == 1, let constraint = unique.first else {
            throw AgentTaskContractError.conflictingSwiftFocusedTests
        }
        return constraint
    }

    private static func isExplicitSwiftTestExecutionDirective(
        _ line: String
    ) -> Bool {
        let prefix = #"^\s*(?:(?:[-*+]\s+)|(?:[0-9]+[.)]\s+))?"#
        let patterns = [
            prefix + #"(?:run|execute)\b"#,
            prefix + #"after\b.*\b(?:run|execute)\b"#,
            prefix + #"(?:выполни|запусти|прогони)\b"#,
            prefix + #"после\b.*\b(?:выполни|запусти|прогони)\b"#,
        ]
        return patterns.contains { hasMatch(pattern: $0, in: line.lowercased()) }
    }

    private static func parsedSwiftFocusedTestCommand(
        _ command: String,
        requiredPassingTestCount: Int
    ) throws -> AgentTaskContract.SwiftFocusedTestConstraint {
        let pattern = #"^\s*cd\s+([A-Za-z0-9._/-]+)\s*&&\s*swift\s+test\s+--filter(?:\s+|=)(?:\"([^\"\r\n]+)\"|'([^'\r\n]+)'|([A-Za-z0-9_./:-]+))\s*$"#
        guard let match = firstMatch(pattern: pattern, in: command),
              let packageDirectory = capture(match, group: 1, in: command),
              let filter = [2, 3, 4].compactMap({
                  capture(match, group: $0, in: command)
              }).first
        else {
            throw AgentTaskContractError.invalidSwiftFocusedTestCommand(command)
        }
        let directory = try AgentTaskContractPathPolicy.validatedQualifiedPath(
            packageDirectory
        )
        return try .init(
            packageManifestPath: directory + "/Package.swift",
            filter: filter,
            requiredPassingTestCount: requiredPassingTestCount
        )
    }

    private static func exactTestCounts(in prompt: String) throws -> Int? {
        let lower = prompt.lowercased()
        let number = "(" + numberToken + ")"
        let patterns = [
            #"exactly\s+"# + number + #"\s+(?:focused\s+)?tests?"#,
            #"ровно\s+"# + number + #"\s+(?:сфокусированн[а-яё]*\s+)?тест[а-яё]*"#,
        ]
        let rawValues = patterns.flatMap { capturedValues(pattern: $0, in: lower) }
        if rawValues.isEmpty {
            let hasExactTestCue = (lower.contains("exactly") || lower.contains("ровно"))
                && (lower.contains("test") || lower.contains("тест"))
            if hasExactTestCue {
                throw AgentTaskContractError.requiredTestCountOutOfRange(0)
            }
            return nil
        }
        let values = try rawValues.map { raw -> Int in
            guard let value = numberValue(raw),
                  (1...AgentTaskContract.SwiftFocusedTestConstraint
                    .maximumRequiredTestCount).contains(value)
            else {
                throw AgentTaskContractError.requiredTestCountOutOfRange(
                    numberValue(raw) ?? 0
                )
            }
            return value
        }
        let unique = Set(values)
        guard unique.count == 1, let value = unique.first else {
            throw AgentTaskContractError.conflictingRequiredTestCounts
        }
        return value
    }

    /// Recognizes only whole-line, declarative pass requirements. This closes
    /// the partial-contract case (an exact file gate plus an exact test count,
    /// but no executable command) without treating an informational question
    /// containing "exactly two tests" as process authority.
    private static func standaloneRequiredTestCount(
        in prompt: String
    ) throws -> Int? {
        let prefix = #"^\s*(?:(?:[-*+]\s+)|(?:[0-9]+[.)]\s+))?"#
        let suffix = #"\s*[.!]?\s*$"#
        let number = "(" + numberToken + ")"
        let patterns = [
            prefix + #"exactly\s+"# + number
                + #"\s+(?:focused\s+)?tests?\s+(?:must|should|need\s+to)\s+pass"#
                + suffix,
            prefix + number
                + #"\s+(?:focused\s+)?tests?\s+(?:must|should|need\s+to)\s+pass\s+exactly"#
                + suffix,
            prefix + #"ровно\s+"# + number
                + #"\s+(?:сфокусированн[а-яё]*\s+)?тест[а-яё]*\s+долж[а-яё]*\s+пройти"#
                + suffix,
            prefix + #"долж[а-яё]*\s+пройти\s+ровно\s+"# + number
                + #"\s+(?:сфокусированн[а-яё]*\s+)?тест[а-яё]*"#
                + suffix,
            prefix + #"exactly\s+"# + number
                + #"\s+(?:focused\s+)?tests?"# + suffix,
            prefix + #"ровно\s+"# + number
                + #"\s+(?:сфокусированн[а-яё]*\s+)?тест[а-яё]*"#
                + suffix,
        ]
        let rawValues = prompt.components(separatedBy: .newlines).flatMap { line in
            patterns.flatMap { capturedValues(pattern: $0, in: line.lowercased()) }
        }
        guard !rawValues.isEmpty else { return nil }
        let values = try rawValues.map { raw -> Int in
            guard let value = numberValue(raw),
                  (1...AgentTaskContract.SwiftFocusedTestConstraint
                    .maximumRequiredTestCount).contains(value)
            else {
                throw AgentTaskContractError.requiredTestCountOutOfRange(
                    numberValue(raw) ?? 0
                )
            }
            return value
        }
        let unique = Set(values)
        guard unique.count == 1, let value = unique.first else {
            throw AgentTaskContractError.conflictingRequiredTestCounts
        }
        return value
    }

    private static func numberValue(_ token: String) -> Int? {
        Int(token) ?? numberWords[token.lowercased()]
    }

    private static func inlineCodeSpans(in text: String) -> [String] {
        let pattern = #"(?<!`)`([^`\r\n]+)`(?!`)"#
        return capturedValues(pattern: pattern, in: text)
    }

    private static func capturedValues(
        pattern: String,
        in text: String
    ) -> [String] {
        guard let regex = try? NSRegularExpression(
            pattern: pattern,
            options: [.caseInsensitive]
        ) else { return [] }
        let source = text as NSString
        let range = NSRange(location: 0, length: source.length)
        return regex.matches(in: text, range: range).compactMap { match in
            guard match.numberOfRanges > 1,
                  match.range(at: 1).location != NSNotFound
            else { return nil }
            return source.substring(with: match.range(at: 1))
        }
    }

    private static func hasMatch(pattern: String, in text: String) -> Bool {
        firstMatch(pattern: pattern, in: text) != nil
    }

    private static func firstMatch(
        pattern: String,
        in text: String
    ) -> NSTextCheckingResult? {
        guard let regex = try? NSRegularExpression(
            pattern: pattern,
            options: [.caseInsensitive]
        ) else { return nil }
        let source = text as NSString
        return regex.firstMatch(
            in: text,
            range: NSRange(location: 0, length: source.length)
        )
    }

    private static func capture(
        _ match: NSTextCheckingResult,
        group: Int,
        in text: String
    ) -> String? {
        guard group < match.numberOfRanges,
              match.range(at: group).location != NSNotFound
        else { return nil }
        return (text as NSString).substring(with: match.range(at: group))
    }
}

enum AgentTaskContractPathPolicy {
    static let maximumPathBytes = 4_096
    static let maximumComponentBytes = 255
    static let maximumComponents = 128

    static func validatedQualifiedPath(_ raw: String) throws -> String {
        let path = try validatedReadPath(raw)
        guard path.components(separatedBy: "/").count >= 2 else {
            throw AgentTaskContractError.pathMustBeQualified(raw)
        }
        return path
    }

    /// The same lexical boundary as mutation paths, except explicit reads may
    /// name a file at the workspace root. Runtime WorkspacePathPolicy still
    /// validates the actual directory descriptors and rejects symlink escapes.
    static func validatedReadPath(_ raw: String) throws -> String {
        guard !raw.isEmpty,
              raw == raw.trimmingCharacters(in: .whitespacesAndNewlines),
              raw.utf8.count <= maximumPathBytes,
              !raw.contains("\\"),
              !raw.contains(where: { $0 == "*" || $0 == "?" }),
              !raw.contains("[") && !raw.contains("]"),
              !raw.contains("{") && !raw.contains("}"),
              !raw.unicodeScalars.contains(where: {
                  $0.value < 0x20 || $0.value == 0x7F
              })
        else { throw AgentTaskContractError.invalidPath(raw) }

        if raw.hasPrefix("/")
            || raw.hasPrefix("~")
            || raw.range(of: #"^[A-Za-z]:"#, options: .regularExpression) != nil {
            throw AgentTaskContractError.absolutePathNotAllowed(raw)
        }
        let components = raw.components(separatedBy: "/")
        if components.contains(where: { $0 == "." || $0 == ".." }) {
            throw AgentTaskContractError.pathTraversalNotAllowed(raw)
        }
        guard components.count <= maximumComponents,
              components.allSatisfy({
                  !$0.isEmpty && $0.utf8.count <= maximumComponentBytes
              })
        else { throw AgentTaskContractError.invalidPath(raw) }
        return raw
    }
}
