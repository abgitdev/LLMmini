import Foundation
import Synchronization
import AppKit
import SwiftUI
import MLXLMCommon
import XCTest

@testable import LLMini

final class AgentTaskContractTests: XCTestCase {
    private actor CallCounter {
        private var value = 0
        func increment() { value += 1 }
        func current() -> Int { value }
    }

    private func controlledContract(limit: Int = 6) throws -> AgentTaskContract {
        try AgentTaskContract(
            exactAllowedMutationPaths: [
                "Packages/GameCore/Sources/GameCore/Move.swift",
            ],
            hardLifetimeActionLimit: limit,
            requiredSwiftFocusedTest: .init(
                packageManifestPath: "Packages/GameCore/Package.swift",
                filter: "applyCastling",
                requiredPassingTestCount: 2
            )
        )
    }

    func testRequiredReadResolvesOriginalMatrixPromptWithoutMutationAuthority() throws {
        let prompt = "Matrix Agent read-only check. Call read_file for Sources/MatrixProbe.swift, then return only the string assigned to matrixProbeValue. You must obtain a successful read_file result before answering. Do not write or edit files, do not run commands, do not use Computer Use, and do not delegate."
        let contract = try XCTUnwrap(AgentTaskContractResolver.resolve(
            explicitUserPrompt: prompt
        ))

        XCTAssertEqual(contract.requiredReadPaths, ["Sources/MatrixProbe.swift"])
        XCTAssertNil(contract.exactAllowedMutationPaths)
        XCTAssertNil(contract.hardLifetimeActionLimit)
        XCTAssertNil(contract.requiredSwiftFocusedTest)
        XCTAssertFalse(contract.isStrictlyBounded)
    }

    func testRequiredReadResolvesRootProbeAndIgnoresPagingAsAdditionalPaths() throws {
        let contract = try XCTUnwrap(AgentTaskContractResolver.resolve(
            explicitUserPrompt: "Matrix Nemotron tool necessity. Use read_file to read matrix-tool-probe.probe, start_line 1, line_count 1. Return only the marker value from that tool result. Do not change files or run commands."
        ))
        XCTAssertEqual(contract.requiredReadPaths, ["matrix-tool-probe.probe"])
        XCTAssertFalse(contract.isStrictlyBounded)
    }

    func testRequiredReadPathsPreserveCaseAndSortDeduplicatedDirectives() throws {
        let contract = try XCTUnwrap(AgentTaskContractResolver.resolve(
            explicitUserPrompt: """
                1. Please call read_file for `Sources/Z.swift`.
                - Use read_file to read Sources/A.swift.
                Call read_file for `Sources/Z.swift`.
                Пожалуйста, вызови read_file для README.md.
                Используй read_file для чтения `Sources/Файл.swift`.
                """
        ))
        XCTAssertEqual(contract.requiredReadPaths, [
            "README.md", "Sources/A.swift", "Sources/Z.swift", "Sources/Файл.swift",
        ])
    }

    func testRequiredReadConstructorAcceptsRootFilesWithoutWeakeningMutationPaths() throws {
        let contract = try AgentTaskContract(requiredReadPaths: [
            "README", "matrix-tool-probe.probe", "Sources/File With Spaces.swift", "README",
        ])
        XCTAssertEqual(contract.requiredReadPaths, [
            "README", "Sources/File With Spaces.swift", "matrix-tool-probe.probe",
        ])
        XCTAssertNil(try AgentTaskContract(requiredReadPaths: []).requiredReadPaths)
        XCTAssertThrowsError(try AgentTaskContract(exactAllowedMutationPaths: ["README"])) {
            XCTAssertEqual($0 as? AgentTaskContractError, .pathMustBeQualified("README"))
        }
    }

    func testRequiredReadPathsRejectUnsafeOrOversizedLabels() {
        let invalid = [
            "", " README.md", "README.md ", "/tmp/secret", "~/secret", "C:/secret",
            ".", "..", "./README.md", "Sources/../README.md", "Sources/./README.md",
            "Sources//File.swift", "Sources/", "Sources\\File.swift", "Sources/*.swift",
            "Sources/?.swift", "Sources/[A].swift", "Sources/{A}.swift", "nul\0.txt",
            "line\nfile.txt", "tab\tfile.txt", "del\u{7F}.txt",
            String(repeating: "a", count: 256),
            Array(repeating: "a", count: 129).joined(separator: "/"),
            Array(repeating: String(repeating: "a", count: 200), count: 21)
                .joined(separator: "/"),
        ]
        for path in invalid {
            XCTAssertThrowsError(try AgentTaskContract(requiredReadPaths: [path]), path)
        }
    }

    func testRequiredReadPathCountIsBoundedInConstructorAndParser() throws {
        let paths = (1...AgentTaskContract.maximumRequiredReadPaths).map { "file-\($0).txt" }
        XCTAssertEqual(try AgentTaskContract(requiredReadPaths: paths).requiredReadPaths?.count, 16)
        XCTAssertThrowsError(try AgentTaskContract(requiredReadPaths: paths + ["extra.txt"])) {
            XCTAssertEqual($0 as? AgentTaskContractError, .tooManyRequiredReadPaths)
        }
        let prompt = (paths + ["extra.txt"]).map { "Call read_file for \($0)." }
            .joined(separator: "\n")
        XCTAssertThrowsError(try AgentTaskContractResolver.resolve(explicitUserPrompt: prompt)) {
            XCTAssertEqual($0 as? AgentTaskContractError, .tooManyRequiredReadPaths)
        }
    }

    func testRequiredReadMentionsQuestionsNegativesAndConditionsAreNotObligations() throws {
        for prompt in [
            "Read Sources/MatrixProbe.swift and explain it.",
            "What does read_file do for Sources/MatrixProbe.swift?",
            "Should I call read_file for Sources/MatrixProbe.swift?",
            "Call read_file for Sources/MatrixProbe.swift?",
            "Do not call read_file for Sources/MatrixProbe.swift.",
            "Never use read_file to read README.md.",
            "Не вызови read_file для README.md.",
            "Не используй read_file для чтения README.md.",
            "If needed, call read_file for README.md.",
            "The instruction is: Call read_file for README.md.",
        ] {
            XCTAssertNil(try AgentTaskContractResolver.resolve(explicitUserPrompt: prompt), prompt)
        }
    }

    func testRequiredReadQuotedAndExampleContentDoesNotCreateObligations() throws {
        for prompt in [
            "`Call read_file for README.md. Use read_file to read second.txt.`",
            "\"Call read_file for README.md. Use read_file to read second.txt.\"",
            "'Call read_file for README.md. Use read_file to read second.txt.'",
            "“Call read_file for README.md. Use read_file to read second.txt.”",
            "«Call read_file for README.md. Use read_file to read second.txt.»",
            "> Call read_file for README.md. Use read_file to read second.txt.",
            "> This is a quoted prompt.\nCall read_file for README.md.",
            "    Call read_file for README.md.",
            "\tCall read_file for README.md.",
            "Example: Call read_file for README.md.",
            "For example:\nCall read_file for README.md.",
            "Here is an example:\nCall read_file for README.md.",
            "Please explain this example:\nCall read_file for README.md.",
            "Example:\n\nCall read_file for README.md.",
            "Explain this example. Call read_file for README.md.",
            "Пример:\nВызови read_file для README.md.",
            "```text\nCall read_file for README.md.\n```",
            "~~~text\nCall read_file for README.md.\n~~~",
            "```text\nCall read_file for README.md.",
            "\"An unclosed quotation.\nCall read_file for README.md.",
        ] {
            XCTAssertNil(try AgentTaskContractResolver.resolve(explicitUserPrompt: prompt), prompt)
        }
    }

    func testRequiredReadAfterClosedExampleRetainsOnlyDirectUserPath() throws {
        let contract = try XCTUnwrap(AgentTaskContractResolver.resolve(explicitUserPrompt: """
            ```text
            Call read_file for Quoted.txt.
            ```

            Call read_file for `Actual File.txt`.
            """))
        XCTAssertEqual(contract.requiredReadPaths, ["Actual File.txt"])
    }

    func testMalformedExplicitRequiredReadFailsClosedInsteadOfTruncatingPath() {
        for prompt in [
            "Call read_file for",
            "Use read_file to read",
            "Call read_file for `unclosed.txt",
            "Call read_file for My File.txt.",
            "Call read_file for A.txt and B.txt.",
            "Call read_file for /tmp/secret.",
            "Call read_file for Sources/../secret.txt.",
        ] {
            XCTAssertThrowsError(try AgentTaskContractResolver.resolve(explicitUserPrompt: prompt), prompt)
        }
    }

    func testRequiredReadContractRoundTripsAndLegacyMissingFieldStaysNil() throws {
        let contract = try AgentTaskContract(requiredReadPaths: ["README.md", "Sources/A.swift"])
        let data = try JSONEncoder().encode(contract)
        XCTAssertEqual(try JSONDecoder().decode(AgentTaskContract.self, from: data), contract)
        XCTAssertEqual(contract.schemaVersion, 1)

        let legacy = try JSONDecoder().decode(AgentTaskContract.self, from: Data(
            #"{"schemaVersion":1,"exactAllowedMutationPaths":["Sources/A.swift"]}"#.utf8
        ))
        XCTAssertNil(legacy.requiredReadPaths)
        XCTAssertEqual(legacy.exactAllowedMutationPaths, ["Sources/A.swift"])
        XCTAssertNil(try AgentTaskContractResumePolicy.resolve(
            frozenContract: legacy,
            originalExplicitUserPrompt: "Call read_file for Original.txt.",
            isResuming: true,
            currentExplicitUserPrompt: "Call read_file for Replacement.txt."
        )?.requiredReadPaths)
    }

    func testRequiredReadDecodingValidatesPathsCountAndType() throws {
        let invalidValues: [Any] = [
            ["../secret.txt"],
            (1...17).map { "file-\($0).txt" },
            [1],
            "README.md",
        ]
        for raw in invalidValues {
            let data = try JSONSerialization.data(withJSONObject: [
                "schemaVersion": 1, "requiredReadPaths": raw,
            ])
            XCTAssertThrowsError(try JSONDecoder().decode(AgentTaskContract.self, from: data))
        }
    }

    func testRequiredReadsStayFrozenAcrossResumeAndAgentStateRoundTrip() throws {
        let frozen = try AgentTaskContract(requiredReadPaths: ["Original.txt"])
        var state = AgentRuntime.AgentState(task: "Call read_file for Original.txt.")
        state.taskContract = frozen
        let restored = try JSONDecoder().decode(
            AgentRuntime.AgentState.self, from: JSONEncoder().encode(state)
        )
        let resumed = try AgentTaskContractResumePolicy.resolve(
            frozenContract: restored.taskContract,
            originalExplicitUserPrompt: "Call read_file for Original.txt.",
            isResuming: true,
            currentExplicitUserPrompt: "Call read_file for Replacement.txt."
        )
        XCTAssertEqual(resumed, frozen)
        XCTAssertEqual(resumed?.requiredReadPaths, ["Original.txt"])
    }

    func testLegacyNilContractDoesNotGainReadObligationDuringResume() {
        for prompts in [
            ("Call read_file for Original.txt.", "Continue."),
            ("Explain the project.", "Call read_file for Replacement.txt."),
        ] {
            XCTAssertThrowsError(try AgentTaskContractResumePolicy.resolve(
                frozenContract: nil,
                originalExplicitUserPrompt: prompts.0,
                isResuming: true,
                currentExplicitUserPrompt: prompts.1
            )) {
                XCTAssertEqual($0 as? AgentTaskContractError, .legacyRunRequiresNewTaskContract)
            }
        }
    }

    func testReadOnlyContractDoesNotActivateStrictPermissionRestrictions() throws {
        let readOnly = try AgentTaskContract(requiredReadPaths: ["README.md"])
        XCTAssertFalse(readOnly.isStrictlyBounded)
        XCTAssertNoThrow(try readOnly.validate(
            call: .init(name: "read_file", arguments: ["path": .string("Other.txt")]),
            permission: .readOnly
        ))
        // These checks only prove that the contract does not invent new policy;
        // normal runtime tool permissions/approvals still govern each call.
        XCTAssertNoThrow(try readOnly.validate(
            call: .init(name: SubagentToolProvider.toolName), permission: .readOnly
        ))
        XCTAssertNoThrow(try readOnly.validate(
            call: .init(name: "write_file", arguments: ["path": .string("Other.txt")]),
            permission: .workspaceMutation
        ))
        let mixed = try AgentTaskContract(
            exactAllowedMutationPaths: ["Sources/A.swift"], requiredReadPaths: ["README.md"]
        )
        XCTAssertTrue(mixed.isStrictlyBounded)
        XCTAssertThrowsError(try mixed.validate(
            call: .init(name: "write_file", arguments: ["path": .string("Other.txt")]),
            permission: .workspaceMutation
        ))
    }

    func testRequiredGitDiffResolvesOriginalPausePromptWithoutMutationAuthority() throws {
        let prompt = "Call git_diff with scope=staged. After its successful result, return exactly PAUSE-B168-AGENTS-FVGS9C and nothing else. Do not write files, run commands, change Git state, use memory, or delegate."
        let contract = try XCTUnwrap(AgentTaskContractResolver.resolve(explicitUserPrompt: prompt))
        XCTAssertEqual(contract.requiredGitDiffScopes, [.staged])
        XCTAssertNil(contract.requiredReadPaths)
        XCTAssertNil(contract.exactAllowedMutationPaths)
        XCTAssertNil(contract.hardLifetimeActionLimit)
        XCTAssertNil(contract.requiredSwiftFocusedTest)
        XCTAssertFalse(contract.isStrictlyBounded)
    }

    func testRequiredGitDiffRecognizesExplicitEnglishRussianAndCodingClauses() throws {
        let prompts: [(String, AgentTaskContract.GitDiffScope)] = [
            ("Call git_diff with scope=working.", .working),
            ("Please use git_diff with scope = `staged`!", .staged),
            ("Then call git_diff with scope=staged and inspect both patches.", .staged),
            ("Then git_add both allowed files. Then call git_diff with scope=staged and inspect both patches.", .staged),
            ("2. Then please call git_diff with scope=working, then return the result.", .working),
            ("Вызови git_diff с scope=staged.", .staged),
            ("Пожалуйста, используй git_diff с параметром scope=working.", .working),
            ("Затем вызови git_diff с scope=staged и изучи оба патча.", .staged),
        ]
        for (prompt, scope) in prompts {
            XCTAssertEqual(
                try AgentTaskContractResolver.resolve(explicitUserPrompt: prompt)?.requiredGitDiffScopes,
                [scope], prompt
            )
        }
    }

    func testRequiredGitDiffScopesNormalizeDeduplicateAndStayBounded() throws {
        XCTAssertEqual(
            try AgentTaskContract(requiredGitDiffScopes: [.working, .staged]).requiredGitDiffScopes,
            [.staged, .working]
        )
        XCTAssertEqual(
            try AgentTaskContract(requiredGitDiffScopes: [.working, .working]).requiredGitDiffScopes,
            [.working]
        )
        XCTAssertNil(try AgentTaskContract(requiredGitDiffScopes: []).requiredGitDiffScopes)
        XCTAssertThrowsError(try AgentTaskContract(requiredGitDiffScopes: [.working, .staged, .working])) {
            XCTAssertEqual($0 as? AgentTaskContractError, .tooManyRequiredGitDiffScopes)
        }
        let contract = try XCTUnwrap(AgentTaskContractResolver.resolve(explicitUserPrompt: """
            Call git_diff with scope=working.
            Then call git_diff with scope=staged and inspect both patches.
            Call git_diff with scope=working.
            """))
        XCTAssertEqual(contract.requiredGitDiffScopes, [.staged, .working])
    }

    func testRequiredGitDiffMentionsNegativesQuestionsAndConditionsAreNotObligations() throws {
        for prompt in [
            "Inspect the staged changes.",
            "What does git_diff with scope=staged do?",
            "Should I call git_diff with scope=staged?",
            "Call git_diff with scope=staged?",
            "Do not call git_diff with scope=staged.",
            "Never use git_diff with scope=working.",
            "Then do not call git_diff with scope=staged.",
            "Не вызови git_diff с scope=staged.",
            "Затем не используй git_diff с scope=working.",
            "If needed, call git_diff with scope=staged.",
            "Call git_diff with scope=staged if needed.",
            "Call git_diff with scope=working unless it is unnecessary.",
            "Если нужно, вызови git_diff с scope=staged.",
            "Вызови git_diff с scope=staged, если нужно.",
            "The instruction is: Call git_diff with scope=staged.",
        ] {
            XCTAssertNil(try AgentTaskContractResolver.resolve(explicitUserPrompt: prompt), prompt)
        }
    }

    func testRequiredGitDiffQuotedAndExampleContentCannotCreateObligations() throws {
        for prompt in [
            "`Call git_diff with scope=staged. Then call git_diff with scope=working.`",
            "\"Call git_diff with scope=staged. Then call git_diff with scope=working.\"",
            "'Call git_diff with scope=staged.'",
            "“Call git_diff with scope=staged.”",
            "«Вызови git_diff с scope=working.»",
            "> Call git_diff with scope=staged.",
            "> Quoted task:\nThen call git_diff with scope=working.",
            "    Call git_diff with scope=staged.",
            "\tCall git_diff with scope=working.",
            "Example: Call git_diff with scope=staged.",
            "Here is an example:\nCall git_diff with scope=working.",
            "Example:\n\nThen call git_diff with scope=staged.",
            "Please explain this example. Call git_diff with scope=staged.",
            "Пример:\nВызови git_diff с scope=working.",
            "```text\nCall git_diff with scope=staged.\n```",
            "~~~text\nCall git_diff with scope=working.\n~~~",
            "```text\nCall git_diff with scope=staged.",
            "\"An unclosed quote.\nThen call git_diff with scope=working.",
        ] {
            XCTAssertNil(try AgentTaskContractResolver.resolve(explicitUserPrompt: prompt), prompt)
        }
        XCTAssertEqual(try AgentTaskContractResolver.resolve(explicitUserPrompt: """
            ```text
            Call git_diff with scope=working.
            ```

            Call git_diff with scope=staged.
            """)?.requiredGitDiffScopes, [.staged])
    }

    func testMalformedExplicitGitDiffScopesFailClosed() {
        for prompt in [
            "Call git_diff", "Call git_diff.", "Use git_diff with",
            "Call git_diff with scope=", "Call git_diff with scope",
            "Call git_diff with scope:staged", "Call git_diff with scope=all.",
            "Call git_diff with scope=STAGED.", "Call git_diff with scope=staged-extra.",
            "Call git_diff with scope=`staged", "Call git_diff with scope=`staged `.",
            "Call git_diff with scope=staged or working.",
            "Call git_diff with scope=working and scope=staged.",
            "Call git_diff with scope=working then call git_diff with scope=staged.",
            "Call git_diff with scope=staged and inspect scope=working.",
            "Вызови git_diff с scope=все.",
        ] {
            XCTAssertThrowsError(try AgentTaskContractResolver.resolve(explicitUserPrompt: prompt), prompt)
        }
    }

    func testRequiredGitDiffCodableIsSchemaOneAndLegacyMissingFieldStaysNil() throws {
        let contract = try AgentTaskContract(requiredReadPaths: ["README.md"], requiredGitDiffScopes: [.working, .staged])
        let data = try JSONEncoder().encode(contract)
        XCTAssertEqual(try JSONDecoder().decode(AgentTaskContract.self, from: data), contract)
        XCTAssertEqual(contract.schemaVersion, 1)
        let legacy = try JSONDecoder().decode(AgentTaskContract.self, from: Data(
            #"{"schemaVersion":1,"requiredReadPaths":["README.md"]}"#.utf8
        ))
        XCTAssertNil(legacy.requiredGitDiffScopes)
        XCTAssertEqual(legacy.requiredReadPaths, ["README.md"])
        let encodedLegacy = try XCTUnwrap(try JSONSerialization.jsonObject(with: JSONEncoder().encode(legacy)) as? [String: Any])
        XCTAssertNil(encodedLegacy["requiredGitDiffScopes"])
        XCTAssertNil(try AgentTaskContractResumePolicy.resolve(
            frozenContract: legacy,
            originalExplicitUserPrompt: "Call git_diff with scope=staged.",
            isResuming: true,
            currentExplicitUserPrompt: "Call git_diff with scope=working."
        )?.requiredGitDiffScopes)
    }

    func testRequiredGitDiffDecodingRejectsUnknownScopeTypeAndOversizedArray() throws {
        let invalid: [Any] = [
            ["all"], ["STAGED"], ["staged "], [1], [true], "staged",
            ["working", "staged", "working"],
        ]
        for raw in invalid {
            let data = try JSONSerialization.data(withJSONObject: [
                "schemaVersion": 1, "requiredGitDiffScopes": raw,
            ])
            XCTAssertThrowsError(try JSONDecoder().decode(AgentTaskContract.self, from: data))
        }
    }

    func testRequiredGitDiffStaysFrozenAndLegacyNilResumeCannotAcquireIt() throws {
        let frozen = try AgentTaskContract(requiredGitDiffScopes: [.staged])
        var state = AgentRuntime.AgentState(task: "Call git_diff with scope=staged.")
        state.taskContract = frozen
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
        XCTAssertEqual(try AgentTaskContractResumePolicy.resolve(
            frozenContract: restored.taskContract,
            originalExplicitUserPrompt: state.task,
            isResuming: true,
            currentExplicitUserPrompt: "Call git_diff with scope=working."
        ), frozen)
        for prompts in [
            ("Call git_diff with scope=staged.", "Continue."),
            ("Explain the project.", "Call git_diff with scope=working."),
        ] {
            XCTAssertThrowsError(try AgentTaskContractResumePolicy.resolve(
                frozenContract: nil, originalExplicitUserPrompt: prompts.0,
                isResuming: true, currentExplicitUserPrompt: prompts.1
            )) {
                XCTAssertEqual($0 as? AgentTaskContractError, .legacyRunRequiresNewTaskContract)
            }
        }
    }

    func testRequiredGitDiffDoesNotInventPermissionPolicyOrWeakenExistingConstraints() throws {
        let inspection = try AgentTaskContract(requiredGitDiffScopes: [.staged])
        XCTAssertFalse(inspection.isStrictlyBounded)
        // The contract adds completion proof, not permission. Existing tool
        // permissions and fresh approval still decide whether calls may run.
        XCTAssertNoThrow(try inspection.validate(call: .init(name: "git_diff"), permission: .readOnly))
        XCTAssertNoThrow(try inspection.validate(call: .init(name: "run_command"), permission: .processExecution))
        let mixed = try AgentTaskContract(
            exactAllowedMutationPaths: ["Sources/Allowed.swift"], requiredGitDiffScopes: [.staged]
        )
        XCTAssertTrue(mixed.isStrictlyBounded)
        XCTAssertThrowsError(try mixed.validate(
            call: .init(name: "write_file", arguments: ["path": .string("Other.swift")]),
            permission: .workspaceMutation
        ))
        XCTAssertThrowsError(try mixed.validate(call: .init(name: "run_command"), permission: .processExecution))
    }

    func testResolvesRussianControlledCodingContract() throws {
        let prompt = """
            Изменяй только `Packages/GameCore/Sources/GameCore/Move.swift`.
            После мутации выполни `cd Packages/GameCore && swift test --filter applyCastling`.
            Должны пройти ровно 2 теста.
            Максимум шесть вызовов инструментов.
            """

        let contract = try XCTUnwrap(
            AgentTaskContractResolver.resolve(explicitUserPrompt: prompt)
        )

        XCTAssertEqual(contract.schemaVersion, 1)
        XCTAssertEqual(
            contract.exactAllowedMutationPaths,
            ["Packages/GameCore/Sources/GameCore/Move.swift"]
        )
        XCTAssertEqual(contract.hardLifetimeActionLimit, 6)
        XCTAssertEqual(
            contract.requiredSwiftFocusedTest,
            try .init(
                packageManifestPath: "Packages/GameCore/Package.swift",
                filter: "applyCastling",
                requiredPassingTestCount: 2
            )
        )
    }

    func testResolvesEnglishContractAndSortsPaths() throws {
        let prompt = """
            Only modify `Sources/Z.swift` and `Sources/A.swift`.
            Run `cd Packages/GameCore && swift test --filter=applyCastling`.
            Exactly two tests must pass.
            At most 6 tool calls.
            """

        let contract = try XCTUnwrap(
            AgentTaskContractResolver.resolve(explicitUserPrompt: prompt)
        )
        XCTAssertEqual(
            contract.exactAllowedMutationPaths,
            ["Sources/A.swift", "Sources/Z.swift"]
        )
        XCTAssertEqual(contract.hardLifetimeActionLimit, 6)
        XCTAssertEqual(contract.requiredSwiftFocusedTest?.filter, "applyCastling")
        XCTAssertEqual(
            contract.requiredSwiftFocusedTest?.requiredPassingTestCount,
            2
        )
    }

    func testNewRunResolvesAndFreezesCurrentExplicitContract() throws {
        let prompt = "Only modify `Sources/Game/Move.swift`."

        let contract = try XCTUnwrap(AgentTaskContractResumePolicy.resolve(
            frozenContract: nil,
            originalExplicitUserPrompt: nil,
            isResuming: false,
            currentExplicitUserPrompt: prompt
        ))

        XCTAssertEqual(
            contract.exactAllowedMutationPaths,
            ["Sources/Game/Move.swift"]
        )
    }

    func testLegacyControlledRunRequiresFreshContractSnapshot() {
        XCTAssertThrowsError(try AgentTaskContractResumePolicy.resolve(
            frozenContract: nil,
            originalExplicitUserPrompt: "Only modify `Sources/Game/Move.swift`.",
            isResuming: true,
            currentExplicitUserPrompt: "Continue."
        )) { error in
            XCTAssertEqual(
                error as? AgentTaskContractError,
                .legacyRunRequiresNewTaskContract
            )
        }
    }

    func testLegacyOrdinaryRunCannotGainContractOnContinuation() {
        XCTAssertThrowsError(try AgentTaskContractResumePolicy.resolve(
            frozenContract: nil,
            originalExplicitUserPrompt: "Explain the move generator.",
            isResuming: true,
            currentExplicitUserPrompt: "Only modify `Sources/Game/Move.swift`."
        )) { error in
            XCTAssertEqual(
                error as? AgentTaskContractError,
                .legacyRunRequiresNewTaskContract
            )
        }
    }

    func testLegacyOrdinaryRunMayResumeWithoutContract() throws {
        XCTAssertNil(try AgentTaskContractResumePolicy.resolve(
            frozenContract: nil,
            originalExplicitUserPrompt: "Explain the move generator.",
            isResuming: true,
            currentExplicitUserPrompt: "Continue the explanation."
        ))
    }

    func testResumeKeepsFrozenContractWithoutReparsingLaterPrompt() throws {
        let frozen = try controlledContract(limit: 5)

        let resolved = try AgentTaskContractResumePolicy.resolve(
            frozenContract: frozen,
            originalExplicitUserPrompt: "Only modify `Sources/Old.swift`.",
            isResuming: true,
            currentExplicitUserPrompt: "Only modify `Sources/New.swift`."
        )

        XCTAssertEqual(resolved, frozen)
    }

    func testIncidentalMentionsDoNotCreateAContract() throws {
        XCTAssertNil(try AgentTaskContractResolver.resolve(
            explicitUserPrompt: "Read Move.swift and explain six possible tests."
        ))
        XCTAssertNil(try AgentTaskContractResolver.resolve(
            explicitUserPrompt: "Should I modify only `Sources/Game/Move.swift`?"
        ))
        XCTAssertNil(try AgentTaskContractResolver.resolve(
            explicitUserPrompt: "Explain why we should modify only `Sources/Game/Move.swift`."
        ))
        XCTAssertNil(try AgentTaskContractResolver.resolve(
            explicitUserPrompt: "Only `Sources/Game/Move.swift` may be modified?"
        ))
        XCTAssertNil(try AgentTaskContractResolver.resolve(
            explicitUserPrompt: "Только `Sources/Game/Move.swift` можно изменять?"
        ))
        XCTAssertNil(try AgentTaskContractResolver.resolve(
            explicitUserPrompt: "Only `Sources/Game/Move.swift` may be modified? Explain."
        ))
        XCTAssertNil(try AgentTaskContractResolver.resolve(
            explicitUserPrompt: "Только `Sources/Game/Move.swift` можно изменять? Объясни."
        ))
        XCTAssertNil(try AgentTaskContractResolver.resolve(
            explicitUserPrompt: "Disallowed mutation path: `Tests/GameTests.swift`."
        ))
    }

    func testMarkdownFenceCannotCreateMutationAuthority() throws {
        let prompt = """
            Explain this quoted task:
            ```text
            Only modify `Sources/Game/Move.swift`.
            ```
            """

        XCTAssertNil(try AgentTaskContractResolver.resolve(
            explicitUserPrompt: prompt
        ))
    }

    func testMarkdownFenceCannotCreateFocusedProcessAuthority() {
        let prompt = """
            ```text
            Run `cd Packages/GameCore && swift test --filter applyCastling`.
            ```
            Exactly 2 tests.
            """

        XCTAssertThrowsError(try AgentTaskContractResolver.resolve(
            explicitUserPrompt: prompt
        )) { error in
            XCTAssertEqual(
                error as? AgentTaskContractError,
                .missingSwiftFocusedTestCommand
            )
        }
    }

    func testMarkdownFenceCannotSupplyExactFocusedTestCount() {
        let prompt = """
            Run `cd Packages/GameCore && swift test --filter applyCastling`.
            ~~~text
            Exactly 2 tests.
            ~~~
            """

        XCTAssertThrowsError(try AgentTaskContractResolver.resolve(
            explicitUserPrompt: prompt
        )) { error in
            XCTAssertEqual(
                error as? AgentTaskContractError,
                .missingRequiredSwiftTestCount
            )
        }
    }

    func testUnsafeOrAmbiguousMutationPathsFailClosed() {
        for (path, expected) in [
            ("Move.swift", AgentTaskContractError.pathMustBeQualified("Move.swift")),
            ("/tmp/Move.swift", .absolutePathNotAllowed("/tmp/Move.swift")),
            ("Sources/../Move.swift", .pathTraversalNotAllowed("Sources/../Move.swift")),
        ] {
            XCTAssertThrowsError(try AgentTaskContractResolver.resolve(
                explicitUserPrompt: "Only modify `\(path)`."
            )) { error in
                XCTAssertEqual(error as? AgentTaskContractError, expected)
            }
        }
    }

    func testUnbacktickedMutationPathFailsClosed() {
        XCTAssertThrowsError(try AgentTaskContractResolver.resolve(
            explicitUserPrompt: "Only modify Sources/Game/Move.swift."
        )) { error in
            XCTAssertEqual(
                error as? AgentTaskContractError,
                .missingBacktickedMutationPath
            )
        }
    }

    func testActionLimitOutsideOneThrough256FailsClosed() {
        XCTAssertThrowsError(try AgentTaskContractResolver.resolve(
            explicitUserPrompt: "Maximum 257 tool calls."
        )) { error in
            XCTAssertEqual(
                error as? AgentTaskContractError,
                .actionLimitOutOfRange(257)
            )
        }
    }

    func testMonetaryFractionAndActionIdentifiersDoNotInventAgentLimits() throws {
        for prompt in [
            "Amounts are positive decimal strings with at most two fractional digits and no sign or exponent.",
            "Сумма имеет не более двух дробных разрядов. Сохрани идентификатор действия.",
            "Limit amounts to a maximum of two decimal places. Keep transaction IDs stable.",
            "At most two fractional digits; add an action identifier to each row.",
            "At most two fractional digits, then dispatch validation events.",
            "Maximum 2 transaction identifiers. Use the property actionIdentifier.",
            "Maximum two action identifiers per expense row.",
            "Лимит 20 рублей на транзакцию. Храни имя dispatchCount.",
            "Не более двух цифр после запятой; затем вызови обработчик события.",
        ] {
            XCTAssertNil(try AgentTaskContractResolver.resolve(explicitUserPrompt: prompt), prompt)
        }
    }

    func testActionLimitsRemainLexicalLocalAndAcceptSupportedNumberWords() throws {
        for (prompt, expected) in [
            ("At most six tool calls. Amounts have at most two fractional digits.", 6),
            ("Action limit: two. Use transactionID as an identifier.", 2),
            ("Hard dispatch limit is 12.", 12),
            ("Dispatch limit six.", 6),
            ("Максимум шесть вызовов инструментов. Не более двух дробных разрядов.", 6),
            ("Лимит действий: два.", 2),
            ("Жёсткий лимит: 6.", 6),
            ("Лимит 6 действий.", 6),
        ] {
            let contract = try XCTUnwrap(AgentTaskContractResolver.resolve(explicitUserPrompt: prompt), prompt)
            XCTAssertEqual(contract.hardLifetimeActionLimit, expected, prompt)
            XCTAssertNil(contract.exactAllowedMutationPaths, "A dispatch ceiling grants no file authority")
        }
    }

    func testMalformedGenuineLocalActionLimitsStillFailClosed() {
        for prompt in [
            "At most bananas actions.", "Maximum 1e2 dispatches.", "At most 2.5 tool calls.",
            "No more than 2,5 actions.", "Action limit: many.", "Action limit -2.",
            "Dispatch limit: many.", "Maximum two hundred actions.", "Action limit: two hundred.",
            "Лимит действий: много.", "Максимум xyz действий.",
            "Не более 2,5 вызовов инструментов.",
            "At most 3 actions; action limit: many.",
            "At most 3 actions, and action limit: many.",
            "At most 3 actions and action limit: many.",
        ] {
            XCTAssertThrowsError(try AgentTaskContractResolver.resolve(explicitUserPrompt: prompt), prompt) {
                XCTAssertEqual($0 as? AgentTaskContractError, .invalidActionLimit, prompt)
            }
        }
        XCTAssertThrowsError(try AgentTaskContractResolver.resolve(explicitUserPrompt:
            "At most 3 actions. Action limit: four.")) {
            XCTAssertEqual($0 as? AgentTaskContractError, .conflictingActionLimits)
        }
    }

    func testQuotedActionLimitExamplesAndIdentifierNamesAreNotContracts() throws {
        for prompt in [
            "Explain the phrase `At most bananas actions`.",
            "Explain \"Action limit: two\" and why fractional amounts need validation.",
            "Объясни «Максимум шесть действий».",
            "Example:\n```text\nAction limit: many.\n```\nUse at most two fractional digits.",
            "Keep `maximum_action_limit` and `transaction_dispatch_limit` as field names.",
        ] {
            XCTAssertNil(try AgentTaskContractResolver.resolve(explicitUserPrompt: prompt), prompt)
        }
    }

    func testExactNativeApplicationTaskDoesNotInventActionLimitAndRetainsAllNamedOutputs() throws {
        let prompt = """
            Create files Package.swift, Sources/PocketLedgerCore/Ledger.swift and Sources/PocketLedger/App.swift in this new project. Build and test a real native macOS SwiftUI application named PocketLedger, then launch its actual window with launch_app. Continue working until the application works; repair compile and test errors. Everything must stay inside this project. No network dependencies, no Desktop copy, no publication, no git commit or push. Do not access owner files, other projects or parent folders. Write your own implementation and tests.

            Use Swift Package products: a public PocketLedgerCore library and a PocketLedger executable, macOS 14 or newer. Implement public struct Expense: Codable, Equatable, Identifiable with public id: UUID, title: String, amountCents: Int. Implement public struct Ledger with empty public init(), public read-only expenses: [Expense], totalCents: Int, public mutating add(title: String, amount: String) throws, public mutating remove(id: UUID), public write(to: URL) throws, and public static read(from: URL) throws -> Ledger.

            Use exact integer cents. Trim title and amount. Reject empty titles and invalid amounts without changing any entries. Amounts are positive decimal strings with at most two fractional digits and no sign or exponent: 2, 2.5 and 2.50 mean 200, 250 and 250 cents. Reject zero, negative, +1, abc, 1.005, 1e2 and integer overflow. Duplicate titles need distinct stable IDs. Keep expenses and visible rows in insertion order. Removing an absent ID does nothing. JSON persistence retains insertion order, IDs, titles and cents.

            The window title is PocketLedger. Include title and amount text fields, Add, expense rows, Delete controls, row amounts and total with exactly two decimal places, and visible validation errors. Give accessibility identifiers expense-title, expense-amount, add-expense and total-amount to their corresponding controls/text. Each Delete control has label Delete <title>. Support --data-file <absolute path> and use /Users/example/Projects/PocketLedger/ledger.json for this acceptance launch. Save every successful change and reload existing data when opening the app.

            Functional example: add Coffee for 2.50 and Book for 12.30; total is 14.80. After closing and reopening, both entries and total remain. Delete Coffee; Book and total 12.30 remain. Invalid Add shows an error and changes nothing. Include real Swift tests for arithmetic, validation, deletion and persistence, run them, and make a valid PocketLedger.app bundle inside this workspace. Use launch_app with keep_running false after the final build and inspect its actual window. A program that only compiles or a model claim without files, successful tests and a window is not finished. You may be interrupted and resumed; inspect retained files and finish the remaining work without discarding progress.
            """
        XCTAssertNil(try AgentTaskContractResolver.resolve(explicitUserPrompt: prompt))
        let state = AgentRuntime.AgentState(task: prompt)
        XCTAssertEqual(state.requiredArtifactPaths, ["Package.swift", "Sources/PocketLedgerCore/Ledger.swift", "Sources/PocketLedger/App.swift", "PocketLedger.app"])
        XCTAssertEqual(state.completionRequirements, [.workspaceMutation, .test])
        XCTAssertNil(state.taskContract?.exactAllowedMutationPaths)
    }

    func testFocusedCommandRejectsPipelineAndRequiresExactCount() {
        XCTAssertThrowsError(try AgentTaskContractResolver.resolve(
            explicitUserPrompt: "Run `cd Packages/GameCore && swift test --filter applyCastling | tail -20`. Exactly 2 tests must pass."
        )) { error in
            guard case .invalidSwiftFocusedTestCommand = error as? AgentTaskContractError
            else { return XCTFail("unexpected error: \(error)") }
        }

        XCTAssertThrowsError(try AgentTaskContractResolver.resolve(
            explicitUserPrompt: "Run `cd Packages/GameCore && swift test --filter applyCastling`."
        )) { error in
            XCTAssertEqual(
                error as? AgentTaskContractError,
                .missingRequiredSwiftTestCount
            )
        }
    }

    func testInformationalFocusedTestQuestionsDoNotCreateContract() throws {
        let prompts = [
            "Why does `cd Packages/GameCore && swift test --filter applyCastling` run exactly 2 tests?",
            "Как запустить `cd Packages/GameCore && swift test --filter applyCastling`, чтобы прошло ровно 2 теста?",
        ]

        for prompt in prompts {
            XCTAssertNil(try AgentTaskContractResolver.resolve(
                explicitUserPrompt: prompt
            ))
        }
    }

    func testInformationalTestMentionDoesNotAttachToMutationContract() throws {
        let contract = try XCTUnwrap(AgentTaskContractResolver.resolve(
            explicitUserPrompt: """
                Only modify `Sources/Game/Move.swift`.
                Why does `cd Packages/GameCore && swift test --filter applyCastling` run exactly 2 tests?
                """
        ))
        XCTAssertEqual(
            contract.exactAllowedMutationPaths,
            ["Sources/Game/Move.swift"]
        )
        XCTAssertNil(contract.requiredSwiftFocusedTest)
    }

    func testStandaloneExactTestRequirementWithoutCommandFailsClosed() {
        let prompts = [
            """
            Only modify `Sources/Game/Move.swift`.
            Exactly 2 tests must pass.
            """,
            """
            Изменяй только `Sources/Game/Move.swift`.
            Должны пройти ровно 2 теста.
            """,
            """
            Изменяй только `Sources/Game/Move.swift`.
            Ровно два теста должны пройти.
            """,
            "Exactly 2 tests.",
            "Ровно два теста.",
        ]

        for prompt in prompts {
            XCTAssertThrowsError(try AgentTaskContractResolver.resolve(
                explicitUserPrompt: prompt
            )) { error in
                XCTAssertEqual(
                    error as? AgentTaskContractError,
                    .missingSwiftFocusedTestCommand
                )
            }
        }
    }

    func testMutationDirectiveDoesNotAuthorizeSameLineTestReference() throws {
        let prompts = [
            "Only modify `Sources/Game/Move.swift`; the failing test is `Tests/GameTests.swift`.",
            "Only modify `Sources/Game/Move.swift` and do not modify `Tests/GameTests.swift`.",
            "Only modify `Sources/Game/Move.swift` and inspect `Tests/GameTests.swift`.",
            "Only modify `Sources/Game/Move.swift` and use `Tests/GameTests.swift` as reference.",
            "Изменяй только `Sources/Game/Move.swift`; падающий тест — `Tests/GameTests.swift`.",
        ]

        for prompt in prompts {
            let contract = try XCTUnwrap(
                AgentTaskContractResolver.resolve(explicitUserPrompt: prompt)
            )
            XCTAssertEqual(
                contract.exactAllowedMutationPaths,
                ["Sources/Game/Move.swift"]
            )
        }
    }

    func testDisallowedStructuredMarkerCannotWidenAnotherDirective() throws {
        let contract = try XCTUnwrap(AgentTaskContractResolver.resolve(
            explicitUserPrompt: """
                Allowed mutation path: `Sources/Game/Move.swift`.
                Disallowed mutation path: `Tests/GameTests.swift`.
                """
        ))
        XCTAssertEqual(
            contract.exactAllowedMutationPaths,
            ["Sources/Game/Move.swift"]
        )
    }

    func testContractRoundTripsWithVersionAndRejectsUnknownSchema() throws {
        let focused = try AgentTaskContract.SwiftFocusedTestConstraint(
            packageManifestPath: "Packages/GameCore/Package.swift",
            filter: "applyCastling",
            requiredPassingTestCount: 2
        )
        let contract = try AgentTaskContract(
            exactAllowedMutationPaths: [
                "Sources/Game/Move.swift",
                "Sources/Game/Move.swift",
            ],
            hardLifetimeActionLimit: 6,
            requiredSwiftFocusedTest: focused
        )
        let data = try JSONEncoder().encode(contract)
        XCTAssertEqual(
            try JSONDecoder().decode(AgentTaskContract.self, from: data),
            contract
        )

        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
        object["schemaVersion"] = 2
        let unsupported = try JSONSerialization.data(withJSONObject: object)
        XCTAssertThrowsError(
            try JSONDecoder().decode(AgentTaskContract.self, from: unsupported)
        )
    }

    func testLegacyTaskContractDoesNotRestrictCurrentWorkspacePermission() async throws {
        let counter = CallCounter()
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(
                    name: "replace_file_lines",
                    description: "Edit one file",
                    arguments: ["path": .init(kind: .string, isRequired: true)],
                    permission: .workspaceMutation
                ),
            ]
        ) { _, _ in
            await counter.increment()
            return .success("executed")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let contract = try controlledContract()
        let context = AgentRuntime.ToolExecutionContext(
            taskID: UUID(),
            taskContract: contract
        )

        let result = await runtime.execute(
            .init(
                name: "replace_file_lines",
                arguments: ["path": .string("Packages/GameCore/Tests/GameTests.swift")]
            ),
            context: context
        )
        XCTAssertEqual(result.outcomeKind, .succeeded)
        var providerCalls = await counter.current()
        XCTAssertEqual(providerCalls, 1)

        let allowed = await runtime.execute(
            .init(
                name: "replace_file_lines",
                arguments: [
                    "path": .string(
                        "Packages/GameCore/Sources/GameCore/Move.swift"
                    ),
                ]
            ),
            context: context
        )
        XCTAssertTrue(allowed.succeeded)
        providerCalls = await counter.current()
        XCTAssertEqual(providerCalls, 2)
    }

    func testHardActionReservationsSurviveSnapshotBeforeResult() async throws {
        var state = AgentRuntime.AgentState(task: "Fix it", maximumSteps: 2)
        state.taskContract = try controlledContract(limit: 2)
        var loop = AgentRuntime.AgentLoop(
            toolRuntime: try AgentRuntime.ToolRuntime(providers: []),
            initialState: state
        )

        try await loop.reserveContractDispatch()
        try await loop.reserveContractDispatch()
        var optionalSnapshot = await loop.productionSnapshot()
        var snapshot = try XCTUnwrap(optionalSnapshot)
        XCTAssertEqual(snapshot.dispatchedActionCount, 2)
        XCTAssertEqual(snapshot.currentStep, 0)

        snapshot = try JSONDecoder().decode(
            AgentRuntime.AgentState.self,
            from: JSONEncoder().encode(snapshot)
        )
        loop = AgentRuntime.AgentLoop(
            toolRuntime: try AgentRuntime.ToolRuntime(providers: []),
            initialState: snapshot
        )
        do {
            try await loop.reserveContractDispatch()
            XCTFail("The third dispatch must not be granted")
        } catch {
            XCTAssertEqual(error as? ToolExecutionError, .callLimitReached(2))
        }
        optionalSnapshot = await loop.productionSnapshot()
        let exhausted = try XCTUnwrap(optionalSnapshot)
        XCTAssertEqual(exhausted.dispatchedActionCount, 2)
        XCTAssertEqual(exhausted.stopReason, .maximumSteps)
        XCTAssertFalse(AgentActionBudgetPolicy.isResumableExhaustion(exhausted))
        XCTAssertNil(AgentActionBudgetPolicy.expandedMaximumSteps(for: exhausted))
    }

    func testNetMutationAndTypedFocusedTestMustMatchContract() throws {
        let contract = try controlledContract()
        let allowedPath = "Packages/GameCore/Sources/GameCore/Move.swift"
        let testPath = "Packages/GameCore/Tests/GameTests.swift"
        let allowedNet = RunNetMutationSnapshot(receipts: [
            MutationReceipt(
                callID: UUID(),
                relativePath: allowedPath,
                previousContents: Data("bad".utf8),
                resultingContents: Data("good".utf8)
            ),
        ])
        let testOnlyNet = RunNetMutationSnapshot(receipts: [
            MutationReceipt(
                callID: UUID(),
                relativePath: testPath,
                previousContents: Data("a".utf8),
                resultingContents: Data("b".utf8)
            ),
        ])
        XCTAssertTrue(contract.netMutationIsSatisfied(by: allowedNet))
        XCTAssertFalse(contract.netMutationIsSatisfied(by: testOnlyNet))

        let valid = AgentRuntime.ProjectCommandReceipt(
            commandKind: "swift",
            action: "test",
            packageManifestPath: "Packages/GameCore/Package.swift",
            testFilter: "applyCastling",
            configuration: "debug",
            processExitStatus: 0,
            terminationSignal: nil,
            executedTests: 2,
            passedTests: 2,
            workspaceEffect: .unchanged
        )
        XCTAssertTrue(contract.focusedTestIsSatisfied(by: valid))
        let wrongCount = AgentRuntime.ProjectCommandReceipt(
            commandKind: "swift",
            action: "test",
            packageManifestPath: "Packages/GameCore/Package.swift",
            testFilter: "applyCastling",
            configuration: "debug",
            processExitStatus: 0,
            terminationSignal: nil,
            executedTests: 1,
            passedTests: 1,
            workspaceEffect: .unchanged
        )
        XCTAssertFalse(contract.focusedTestIsSatisfied(by: wrongCount))
        let escapedScope = AgentRuntime.ProjectCommandReceipt(
            commandKind: "swift",
            action: "test",
            packageManifestPath: "Packages/GameCore/Package.swift",
            testFilter: "applyCastling",
            configuration: "debug",
            processExitStatus: 0,
            terminationSignal: nil,
            executedTests: 2,
            passedTests: 2,
            workspaceEffect: .changed
        )
        XCTAssertFalse(contract.focusedTestIsSatisfied(by: escapedScope))

        var release = valid
        release.configuration = "release"
        XCTAssertFalse(contract.focusedTestIsSatisfied(by: release))

        var legacy = valid
        legacy.configuration = nil
        XCTAssertFalse(contract.focusedTestIsSatisfied(by: legacy))
    }

    func testFocusedProcessRejectsReleaseConfiguration() throws {
        let contract = try controlledContract()
        let common: [String: JSONValue] = [
            "kind": .string("swift"),
            "path": .string("Packages/GameCore/Package.swift"),
            "action": .string("test"),
            "filter": .string("applyCastling"),
        ]
        XCTAssertNoThrow(try contract.validate(
            call: .init(name: "run_project_command", arguments: common),
            permission: .processExecution
        ))

        var release = common
        release["configuration"] = .string("release")
        XCTAssertThrowsError(try contract.validate(
            call: .init(name: "run_project_command", arguments: release),
            permission: .processExecution
        )) { error in
            guard case .frozenFocusedCommandMismatch(let correction) = error as? AgentRuntime.ToolError
            else { return XCTFail("unexpected error: \(error)") }
            XCTAssertEqual(correction.issues, [.init(field: .configuration, problem: .wrongValue)])
            XCTAssertTrue(correction.correctedCallJSON?.contains("debug") == true)
        }
    }

    func testContractBoundTaskRejectsAllDelegatedInference() throws {
        let contract = try controlledContract()
        for name in [SubagentToolProvider.toolName, CouncilToolProvider.toolName] {
            XCTAssertThrowsError(try contract.validate(
                call: .init(name: name),
                permission: .readOnly
            )) { error in
                guard case .policyRejected(let message) = error as? AgentRuntime.ToolError
                else { return XCTFail("unexpected error: \(error)") }
                XCTAssertTrue(message.contains("contract-bound"))
            }
        }
    }

    func testFrozenContractMakesMutationAndFocusedTestMandatory() throws {
        var state = AgentRuntime.AgentState(task: "Summarize the result")
        XCTAssertEqual(state.completionRequirements, [])

        state.taskContract = try controlledContract()

        XCTAssertEqual(
            state.completionRequirements,
            [.workspaceMutation, .test]
        )
    }

    func testFencedExamplesDoNotCreateHeuristicCompletionRequirements() {
        let quotedExample = """
            Explain why this example is unsafe:
            ```text
            Edit only `Sources/Game/Move.swift`.
            Run tests after the edit.
            ```
            """

        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.requirements(for: quotedExample),
            []
        )
        XCTAssertEqual(
            AgentRuntime.AgentState(task: quotedExample).completionRequirements,
            []
        )
    }
}

final class GoalFileContentContractTests: XCTestCase {
    private typealias Criterion = AgentTaskContract.FileContentCriterion

    func testExpectedLiteralKeepsWhitespaceCaseUnicodeAndNewlines() throws {
        let literal = "  let title = \"Привет 👋\"\n\treturn title\n"
        let criterion = try Criterion(path: "Sources/File With Spaces.swift", expectedText: literal)
        XCTAssertEqual(criterion.path, "Sources/File With Spaces.swift")
        XCTAssertEqual(Data(criterion.expectedText.utf8), Data(literal.utf8))
        XCTAssertEqual(try Criterion(path: "README", expectedText: "new text").path, "README")
    }

    func testExpectedFilePathsRejectUnsafeAndOversizedLabels() {
        for path in [
            "", " README", "README ", "/tmp/secret", "~/secret", "C:/secret",
            ".", "..", "./README", "Sources/../README", "Sources/./README",
            "Sources//File.swift", "Sources/", "Sources\\File.swift", "Sources/*.swift",
            "Sources/?.swift", "Sources/[A].swift", "Sources/{A}.swift", "nul\0.txt",
            "line\nfile.txt", "tab\tfile.txt", String(repeating: "a", count: 256),
            Array(repeating: "a", count: 129).joined(separator: "/"),
            Array(repeating: String(repeating: "a", count: 200), count: 21).joined(separator: "/"),
        ] {
            XCTAssertThrowsError(try Criterion(path: path, expectedText: "required"), path)
        }
    }

    func testExpectedTextRejectsEmptyWhitespaceNullAndExcessUTF8Bytes() throws {
        for text in ["", " \n\t", "\u{2003}", "text\0text"] {
            XCTAssertThrowsError(try Criterion(path: "README", expectedText: text)) {
                XCTAssertEqual($0 as? AgentTaskContractError, .invalidExpectedFileText)
            }
        }
        let limit = Criterion.maximumExpectedTextBytes
        XCTAssertNoThrow(try Criterion(path: "README", expectedText: String(repeating: "a", count: limit)))
        XCTAssertNoThrow(try Criterion(path: "README", expectedText: String(repeating: "é", count: limit / 2)))
        XCTAssertThrowsError(try Criterion(path: "README", expectedText: String(repeating: "a", count: limit + 1))) {
            XCTAssertEqual($0 as? AgentTaskContractError, .expectedFileTextTooLarge)
        }
        XCTAssertThrowsError(try Criterion(path: "README", expectedText: String(repeating: "é", count: limit / 2 + 1)))
    }

    func testExpectedCriteriaAreBoundedAndOnlyExactDuplicatesCoalesce() throws {
        let a = try Criterion(path: "Sources/A.swift", expectedText: "first")
        let b = try Criterion(path: "Sources/B.swift", expectedText: "second")
        let distinctLiteral = try Criterion(path: "Sources/A.swift", expectedText: "other")
        let contract = try AgentTaskContract(requiredFileContents: [b, distinctLiteral, a, a])
        XCTAssertEqual(contract.requiredFileContents, [a, distinctLiteral, b])
        XCTAssertNil(try AgentTaskContract(requiredFileContents: []).requiredFileContents)
        XCTAssertNoThrow(try AgentTaskContract(requiredFileContents: Array(repeating: a, count: AgentTaskContract.maximumRequiredFileContents)))
        XCTAssertThrowsError(try AgentTaskContract(requiredFileContents: Array(repeating: a, count: AgentTaskContract.maximumRequiredFileContents + 1))) {
            XCTAssertEqual($0 as? AgentTaskContractError, .tooManyRequiredFileContents)
        }
        let composed = try Criterion(path: "README", expectedText: "é")
        let decomposed = try Criterion(path: "README", expectedText: "e\u{301}")
        XCTAssertNotEqual(composed, decomposed)
        XCTAssertEqual(try AgentTaskContract(requiredFileContents: [composed, decomposed]).requiredFileContents?.count, 2)
    }

    func testExpectedFileContractRoundTripsAndDoesNotGrantToolAuthority() throws {
        let criteria = [try Criterion(path: "README", expectedText: "  exact text\n")]
        let contract = try AgentTaskContract(requiredFileContents: criteria)
        XCTAssertEqual(try JSONDecoder().decode(AgentTaskContract.self, from: JSONEncoder().encode(contract)), contract)
        XCTAssertEqual(contract.schemaVersion, 1)
        XCTAssertFalse(contract.isStrictlyBounded)
        XCTAssertNil(contract.exactAllowedMutationPaths)
        XCTAssertNil(contract.requiredReadPaths)
        XCTAssertNil(contract.requiredProjectCommand)
    }

    func testLegacyContractMissingExpectedFilesStaysNilAfterResumeAndEncoding() throws {
        let legacy = try JSONDecoder().decode(AgentTaskContract.self, from: Data(
            #"{"schemaVersion":1,"requiredReadPaths":["README"]}"#.utf8
        ))
        XCTAssertNil(legacy.requiredFileContents)
        let encoded = try XCTUnwrap(try JSONSerialization.jsonObject(with: JSONEncoder().encode(legacy)) as? [String: Any])
        XCTAssertNil(encoded["requiredFileContents"])
        let resumed = try AgentTaskContractResumePolicy.resolve(
            frozenContract: legacy, originalExplicitUserPrompt: "Read README.",
            isResuming: true, currentExplicitUserPrompt: "README must contain new text."
        )
        XCTAssertEqual(resumed, legacy)
        XCTAssertNil(resumed?.requiredFileContents)
    }

    func testDecodedExpectedFilesRejectMalformedOrUnboundedCriteria() throws {
        let valid: [String: Any] = ["path": "README", "expectedText": "present"]
        let invalid: [Any] = [
            "README", [1], [["path": "../outside", "expectedText": "present"]],
            [["path": "README", "expectedText": ""]], [["path": "README", "expectedText": 1]],
            [["path": "README"]], [["expectedText": "present"]],
            [["path": "README", "expectedText": String(repeating: "a", count: Criterion.maximumExpectedTextBytes + 1)]],
            Array(repeating: valid, count: AgentTaskContract.maximumRequiredFileContents + 1),
        ]
        for raw in invalid {
            let data = try JSONSerialization.data(withJSONObject: ["schemaVersion": 1, "requiredFileContents": raw])
            XCTAssertThrowsError(try JSONDecoder().decode(AgentTaskContract.self, from: data))
        }
    }

    func testExpectedFilesRemainFrozenThroughAgentStateRoundTripAndResume() throws {
        let criterion = try Criterion(path: "Original.txt", expectedText: "original\n")
        let contract = try AgentTaskContract(requiredFileContents: [criterion])
        var state = AgentRuntime.AgentState(task: "Complete the reviewed requirements.")
        state.applyReviewedTaskContract(contract)
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
        let resumed = try AgentTaskContractResumePolicy.resolve(
            frozenContract: restored.taskContract,
            originalExplicitUserPrompt: "Original.txt must contain original.",
            isResuming: true, currentExplicitUserPrompt: "Replacement.txt must contain replacement."
        )
        XCTAssertEqual(resumed, contract)
        XCTAssertEqual(resumed?.requiredFileContents, [criterion])
    }

    func testReviewedEditsFreezeWithoutTrimmingLiteralAndCanBeReopened() throws {
        var draft = AgentTaskContractDraft(prompt: "Explain the project.")
        XCTAssertTrue(draft.isEmpty)
        draft.fileContents = [.init(path: "README", expectedText: "  reviewed literal\n")]
        XCTAssertFalse(draft.isEmpty)
        let frozen = try draft.validated()
        draft.fileContents[0].expectedText = "later edit"
        XCTAssertEqual(frozen.requiredFileContents?.first?.expectedText, "  reviewed literal\n")
        let reopened = AgentTaskContractDraft(contract: frozen)
        XCTAssertEqual(reopened.fileContents.first?.path, "README")
        XCTAssertEqual(reopened.fileContents.first?.expectedText, "  reviewed literal\n")
        XCTAssertEqual(try reopened.validated(), frozen)
    }

    func testReviewedFileRowsRejectIncompleteInvalidAndExcessEntries() throws {
        var draft = AgentTaskContractDraft(prompt: "")
        for row in [
            AgentTaskContractDraft.FileContentDraft(),
            .init(path: "README"), .init(expectedText: "required"),
            .init(path: "../outside", expectedText: "required"),
            .init(path: "README", expectedText: " \n"),
        ] {
            draft.fileContents = [row]
            XCTAssertThrowsError(try draft.validated())
        }
        draft.fileContents = Array(repeating: .init(path: "README", expectedText: "required"), count: AgentTaskContract.maximumRequiredFileContents + 1)
        XCTAssertThrowsError(try draft.validated()) {
            XCTAssertEqual($0 as? AgentTaskContractError, .tooManyRequiredFileContents)
        }
        draft.fileContents.removeAll()
        XCTAssertTrue(draft.isEmpty)
        XCTAssertNil(try draft.validated().requiredFileContents)
    }

    func testReopenedDraftPreservesAllReviewedContractFields() throws {
        let focused = try AgentTaskContract.SwiftFocusedTestConstraint(
            packageManifestPath: "Package.swift", filter: "RequiredTests", requiredPassingTestCount: 2
        )
        let contract = try AgentTaskContract(
            exactAllowedMutationPaths: ["Sources/A.swift"], hardLifetimeActionLimit: 10,
            requiredSwiftFocusedTest: focused, requiredReadPaths: ["README"],
            requiredGitDiffScopes: [.working, .staged],
            requiredFileContents: [.init(path: "Sources/A.swift", expectedText: "fixed")]
        )
        XCTAssertEqual(try AgentTaskContractDraft(contract: contract).validated(), contract)
        let command = try AgentTaskContract(requiredProjectCommand: .init(packageManifestPath: "Package.swift", action: .build))
        XCTAssertEqual(try AgentTaskContractDraft(contract: command).validated(), command)
    }

    func testPromptDoesNotInventExpectedFileCriteria() throws {
        for prompt in [
            "README must contain fixed.", "Файл README должен содержать исправление.",
            "Example: file README contains expected text.",
            "```text\nREADME must contain fixed.\n```",
        ] {
            XCTAssertNil(try AgentTaskContractResolver.resolve(explicitUserPrompt: prompt)?.requiredFileContents)
            XCTAssertTrue(AgentTaskContractDraft(prompt: prompt).fileContents.isEmpty)
        }
    }
}

final class GoalTaskContractTests: XCTestCase {
    private func fileGoal(policy: AgentGoalPolicy = .defaultPolicy) throws -> AgentTaskContract {
        try AgentTaskContract(requiredFileContents: [.init(path: "README", expectedText: "required")], goalPolicy: policy)
    }

    func testLegacyMissingOrNullGoalPolicyStaysDisabledAfterResume() throws {
        for json in [#"{"schemaVersion":1,"requiredReadPaths":["README"]}"#,
                     #"{"schemaVersion":1,"requiredReadPaths":["README"],"goalPolicy":null}"#] {
            let legacy = try JSONDecoder().decode(AgentTaskContract.self, from: Data(json.utf8))
            XCTAssertNil(legacy.goalPolicy)
            let encoded = try XCTUnwrap(try JSONSerialization.jsonObject(with: JSONEncoder().encode(legacy)) as? [String: Any])
            XCTAssertNil(encoded["goalPolicy"])
            XCTAssertFalse(AgentTaskContractDraft(contract: legacy).goalEnabled)
            let resumed = try AgentTaskContractResumePolicy.resolve(frozenContract: legacy,
                originalExplicitUserPrompt: "Read README.", isResuming: true,
                currentExplicitUserPrompt: "Continue in Goal mode until the file is fixed.")
            XCTAssertEqual(resumed, legacy)
            XCTAssertNil(resumed?.goalPolicy)
        }
    }

    func testGoalPolicyCustomLimitsRoundTripAndStayFrozenOnResume() throws {
        let policy = try AgentGoalPolicy(maximumDurationSeconds: 91.125,
            maximumSteps: 17, maximumAttempts: 9, maximumRepeatedState: 4)
        let contract = try fileGoal(policy: policy)
        XCTAssertEqual(contract.schemaVersion, 1)
        let restored = try JSONDecoder().decode(AgentTaskContract.self, from: JSONEncoder().encode(contract))
        XCTAssertEqual(restored, contract)
        XCTAssertEqual(restored.goalPolicy, policy)
        let resumed = try AgentTaskContractResumePolicy.resolve(frozenContract: restored,
            originalExplicitUserPrompt: "Complete reviewed requirements.", isResuming: true,
            currentExplicitUserPrompt: "Continue for ten hours with unlimited attempts.")
        XCTAssertEqual(resumed, contract)
    }

    func testGoalRequiresVerifiableCriteriaInsteadOfOnlyReadOrMutationLimits() throws {
        XCTAssertThrowsError(try AgentTaskContract(goalPolicy: .defaultPolicy)) {
            XCTAssertEqual($0 as? AgentTaskContractError, .goalRequiresVerifiableCriterion)
        }
        XCTAssertThrowsError(try AgentTaskContract(exactAllowedMutationPaths: ["Sources/A.swift"],
            hardLifetimeActionLimit: 12, requiredReadPaths: ["README"],
            requiredGitDiffScopes: [.working], requiredFileContents: [], goalPolicy: .defaultPolicy)) {
            XCTAssertEqual($0 as? AgentTaskContractError, .goalRequiresVerifiableCriterion)
        }
        var draft = AgentTaskContractDraft(prompt: "Explain the project.")
        draft.goalEnabled = true
        XCTAssertFalse(draft.isEmpty)
        XCTAssertThrowsError(try draft.validated()) {
            XCTAssertEqual($0 as? AgentTaskContractError, .goalRequiresVerifiableCriterion)
        }
    }

    func testEachFileFocusedTestAndProjectCommandCanDefineAGoal() throws {
        XCTAssertNotNil(try fileGoal().goalPolicy)
        XCTAssertNotNil(try AgentTaskContract(requiredSwiftFocusedTest: .init(
            packageManifestPath: "Package.swift", filter: "GoalTests", requiredPassingTestCount: 2
        ), goalPolicy: .defaultPolicy).goalPolicy)
        for action in AgentTaskContract.ProjectCommand.Action.allCases {
            let contract = try AgentTaskContract(requiredProjectCommand: .init(packageManifestPath: "Package.swift", action: action), goalPolicy: .defaultPolicy)
            XCTAssertEqual(contract.goalPolicy, .defaultPolicy)
        }
    }

    func testGoalDecodingChecksCriterionAndPolicyInsteadOfBypassingConstructor() throws {
        let validPolicy: [String: Any] = ["maximumDurationSeconds": 1_800,
            "maximumSteps": 48, "maximumAttempts": 24, "maximumRepeatedState": 3]
        let missingCriterion = try JSONSerialization.data(withJSONObject: ["schemaVersion": 1, "goalPolicy": validPolicy])
        XCTAssertThrowsError(try JSONDecoder().decode(AgentTaskContract.self, from: missingCriterion))
        let criteria = [["path": "README", "expectedText": "required"]]
        for policy in ["enabled", ["maximumDurationSeconds": 1_800],
                       validPolicy.merging(["maximumSteps": 0]) { _, new in new }] as [Any] {
            let data = try JSONSerialization.data(withJSONObject: ["schemaVersion": 1,
                "requiredFileContents": criteria, "goalPolicy": policy])
            XCTAssertThrowsError(try JSONDecoder().decode(AgentTaskContract.self, from: data))
        }
    }

    func testDraftParsesFractionalMinutesAndIndependentBoundedBudgets() throws {
        var draft = AgentTaskContractDraft(prompt: "")
        draft.fileContents = [.init(path: "README", expectedText: "required")]
        draft.goalEnabled = true
        draft.goalMinutes = "1.5"
        draft.goalSteps = "23"
        draft.goalAttempts = "11"
        draft.goalRepeatedStates = "5"
        let contract = try draft.validated()
        XCTAssertEqual(contract.goalPolicy, try AgentGoalPolicy(maximumDurationSeconds: 90,
            maximumSteps: 23, maximumAttempts: 11, maximumRepeatedState: 5))
        draft.goalMinutes = "0.5"
        draft.goalSteps = "1"; draft.goalAttempts = "1"; draft.goalRepeatedStates = "2"
        XCTAssertEqual(try draft.validated().goalPolicy?.maximumDurationSeconds, 30)
        draft.goalMinutes = "1440"
        draft.goalSteps = "256"; draft.goalAttempts = "256"; draft.goalRepeatedStates = "16"
        XCTAssertEqual(try draft.validated().goalPolicy?.maximumDurationSeconds, 86_400)
    }

    func testDraftRejectsInvalidNonfiniteOrOutOfRangeGoalLimitsWithoutClamping() throws {
        var valid = AgentTaskContractDraft(prompt: "")
        valid.fileContents = [.init(path: "README", expectedText: "required")]
        valid.goalEnabled = true
        let cases: [(WritableKeyPath<AgentTaskContractDraft, String>, [String])] = [
            (\.goalMinutes, ["", "text", "nan", "inf", "-inf", "1e1000", "-1", "0", "0.49", "1440.1"]),
            (\.goalSteps, ["", "one", "1.5", "0", "257", "999999999999999999999999"]),
            (\.goalAttempts, ["", "one", "1.5", "0", "257"]),
            (\.goalRepeatedStates, ["", "one", "2.5", "1", "17"]),
        ]
        for (key, values) in cases {
            for value in values {
                var draft = valid
                draft[keyPath: key] = value
                XCTAssertThrowsError(try draft.validated(), value) {
                    XCTAssertEqual($0 as? AgentTaskContractError, .invalidGoalLimits)
                }
            }
        }
    }

    func testReopenedGoalDraftPreservesExactFrozenDurationAndOtherReviewedFields() throws {
        let policy = try AgentGoalPolicy(maximumDurationSeconds: 33.123456789,
            maximumSteps: 23, maximumAttempts: 17, maximumRepeatedState: 4)
        let contract = try AgentTaskContract(exactAllowedMutationPaths: ["Sources/A.swift"],
            hardLifetimeActionLimit: 11, requiredReadPaths: ["README"], requiredGitDiffScopes: [.working],
            requiredFileContents: [.init(path: "README", expectedText: "required")], goalPolicy: policy)
        var draft = AgentTaskContractDraft(contract: contract)
        XCTAssertTrue(draft.goalEnabled)
        XCTAssertEqual(draft.goalSteps, "23")
        XCTAssertEqual(draft.goalAttempts, "17")
        XCTAssertEqual(draft.goalRepeatedStates, "4")
        XCTAssertEqual(try draft.validated(), contract)
        draft.goalAttempts = "19"
        XCTAssertEqual(try draft.validated().goalPolicy?.maximumDurationSeconds, policy.maximumDurationSeconds)
        XCTAssertEqual(try draft.validated().goalPolicy?.maximumAttempts, 19)
        draft.goalMinutes = "0.75"
        XCTAssertEqual(try draft.validated().goalPolicy?.maximumDurationSeconds, 45)
    }

    func testGoalIsReviewOnlyAndDisabledDraftDoesNotApplyHiddenBudgetFields() throws {
        for prompt in ["Use Goal mode until README contains required.", "Продолжай до достижения цели."] {
            let draft = AgentTaskContractDraft(prompt: prompt)
            XCTAssertFalse(draft.goalEnabled)
            XCTAssertNil(try draft.validated().goalPolicy)
            XCTAssertNil(try AgentTaskContractResolver.resolve(explicitUserPrompt: prompt)?.goalPolicy)
        }
        var draft = AgentTaskContractDraft(prompt: "")
        draft.goalMinutes = "invalid"; draft.goalSteps = "0"
        draft.goalAttempts = "0"; draft.goalRepeatedStates = "0"
        XCTAssertTrue(draft.isEmpty)
        XCTAssertNil(try draft.validated().goalPolicy)
        draft.goalEnabled = true
        XCTAssertThrowsError(try draft.validated())
        draft.goalEnabled = false
        XCTAssertNil(try draft.validated().goalPolicy)
    }

    func testFileOnlyGoalRejectsDelegationWithoutChangingOtherContractBoundaries() throws {
        let goal = try fileGoal()
        XCTAssertFalse(goal.isStrictlyBounded)
        for name in [SubagentToolProvider.toolName, CouncilToolProvider.toolName] {
            XCTAssertThrowsError(try goal.validate(call: .init(name: name, arguments: [:]), permission: .readOnly)) {
                guard case .policyRejected = $0 as? AgentRuntime.ToolError else {
                    return XCTFail("Delegated execution must be refused before child admission")
                }
            }
        }
        XCTAssertNoThrow(try goal.validate(call: .init(name: "read_file", arguments: ["path": .string("README")]), permission: .readOnly))
        XCTAssertNoThrow(try goal.validate(call: .init(name: "write_file", arguments: ["path": .string("README")]), permission: .workspaceMutation))
        XCTAssertNoThrow(try goal.validate(call: .init(name: TerminalToolbox.toolName, arguments: [:]), permission: .processExecution))
        let ordinary = try AgentTaskContract(requiredFileContents: [.init(path: "README", expectedText: "required")])
        for name in [SubagentToolProvider.toolName, CouncilToolProvider.toolName] {
            XCTAssertNoThrow(try ordinary.validate(call: .init(name: name, arguments: [:]), permission: .readOnly))
        }
    }
}

final class ReviewedTaskContractTests: XCTestCase {
    func testTenRussianDraftsExposeRecognizedAndEmptyRequirements() throws {
        let cases: [(String, String, String, String)] = [
            ("измени только Sources/App.swift", "Sources/App.swift", "", ""),
            ("исправь только Sources/A.swift и Sources/B.swift", "Sources/A.swift\nSources/B.swift", "", ""),
            ("редактируй только Sources/Main.swift", "Sources/Main.swift", "", ""),
            ("прочитай README.md и Package.swift", "", "README.md\nPackage.swift", ""),
            ("прочти Sources/Main.swift", "", "Sources/Main.swift", ""),
            ("изучи README.md", "", "README.md", ""),
            ("после правки запусти swift test", "", "", "test"),
            ("Запусти swift build", "", "", "build"),
            ("Объясни устройство проекта", "", "", ""),
            ("Если нужно, прочитай README.md?", "", "", ""),
        ]
        for (prompt, mutations, reads, command) in cases {
            let draft = AgentTaskContractDraft(prompt: prompt)
            XCTAssertEqual(draft.mutationPaths, mutations, prompt)
            XCTAssertEqual(draft.readPaths, reads, prompt)
            XCTAssertEqual(draft.command, command, prompt)
            XCTAssertEqual(draft.isEmpty, mutations.isEmpty && reads.isEmpty && command.isEmpty, prompt)
        }
    }

    func testMultilineRussianRequirementsCombineVisibleFields() throws {
        let draft = AgentTaskContractDraft(prompt: "измени только Sources/App.swift\nпрочитай README.md\nпрочитай Package.swift\nпосле правки запусти swift test")
        XCTAssertNil(draft.parsingError)
        XCTAssertEqual(draft.mutationPaths, "Sources/App.swift")
        XCTAssertEqual(draft.readPaths, "README.md\nPackage.swift")
        XCTAssertEqual(draft.command, "test")
        let contract = try draft.validated()
        XCTAssertThrowsError(try contract.validate(call: .init(name: WorkspaceCommandToolbox.toolName,
            arguments: ["kind": .string("swift"), "path": .string("Package.swift"), "action": .string("test"), "filter": .string("OnlyOneTest")]), permission: .processExecution))
    }

    func testEditedContractRestrictsCallsAndSurvivesPersistence() throws {
        var draft = AgentTaskContractDraft(prompt: "Объясни проект")
        draft.mutationPaths = "Sources/Allowed.swift"
        draft.readPaths = "README.md"
        draft.command = "test"
        let contract = try draft.validated()
        let restored = try JSONDecoder().decode(AgentTaskContract.self, from: JSONEncoder().encode(contract))
        XCTAssertEqual(restored, contract)
        XCTAssertNoThrow(try restored.validate(call: .init(name: "write_file", arguments: ["path": .string("Sources/Allowed.swift")]), permission: .workspaceMutation))
        XCTAssertThrowsError(try restored.validate(call: .init(name: "write_file", arguments: ["path": .string("Sources/Other.swift")]), permission: .workspaceMutation))
        XCTAssertThrowsError(try restored.validate(call: .init(name: "terminal", arguments: ["command": .string("swift test")]), permission: .processExecution))
        XCTAssertNoThrow(try restored.validate(call: .init(name: WorkspaceCommandToolbox.toolName, arguments: ["kind": .string("swift"), "path": .string("Package.swift"), "action": .string("test")]), permission: .processExecution))
        var state = AgentRuntime.AgentState(task: "Explain")
        state.taskContract = restored
        XCTAssertTrue(state.completionRequirements.contains(.test))
        XCTAssertTrue(state.completionRequirements.contains(.requiredFileRead))
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state).contains(.test))
    }

    func testReviewedCommandReplacesTheInferredCommandAndSurvivesResume() throws {
        var state = AgentRuntime.AgentState(task: "Run swift build.")
        XCTAssertTrue(state.completionRequirements.contains(.build))
        let edited = try AgentTaskContract(requiredProjectCommand: .init(packageManifestPath: "Package.swift", action: .test))
        state.applyReviewedTaskContract(edited)
        XCTAssertEqual(state.completionRequirements, [.test])
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
        XCTAssertEqual(restored.completionRequirements, [.test])
        state.applyReviewedTaskContract(try AgentTaskContract())
        XCTAssertTrue(state.completionRequirements.isEmpty)
    }

    func testReviewRejectsTraversalAndIncompleteFocusedTest() throws {
        var draft = AgentTaskContractDraft(prompt: "")
        draft.mutationPaths = "../outside.txt"
        XCTAssertThrowsError(try draft.validated())
        draft.mutationPaths = ""
        draft.command = "test"; draft.testFilter = "SomeTests"
        XCTAssertThrowsError(try draft.validated())
        draft.testCount = "2"
        XCTAssertEqual(try draft.validated().requiredSwiftFocusedTest?.requiredPassingTestCount, 2)
    }
}

@MainActor
final class SpeechPlaybackTests: XCTestCase {
    private final class Backend: SpeechPlaybackBackend {
        var onFinished: (() -> Void)?
        var spoken: [String] = []
        var stops = 0
        func speak(_ text: String, voiceIdentifier: String?) { spoken.append(text) }
        func stop() { stops += 1 }
    }
    func testStopChatChangeAndMessageRemovalClearPlaybackSynchronously() {
        let backend = Backend()
        let playback = SpeechPlayback(backend: backend, resolveVoice: { _, _ in "installed-fixture" })
        let id = ObjectIdentifier(backend)
        playback.speak("<think>Private reasoning</think>Final answer", messageID: id)
        XCTAssertEqual(backend.spoken, ["Final answer"])
        XCTAssertEqual(playback.messageID, id)
        playback.retainOnly(messageIDs: [])
        XCTAssertNil(playback.messageID)
        XCTAssertGreaterThan(backend.stops, 0)
        playback.speak("Second answer", messageID: id)
        playback.stop()
        XCTAssertNil(playback.messageID)
        playback.speak("Third answer", messageID: id)
        backend.onFinished?()
        XCTAssertNil(playback.messageID)
    }
    func testVoiceCatalogIsCoalescedOutsideRenderingAndSwiftTaskContext() async throws {
        let calls = Mutex<[Bool]>([])
        let playback = SpeechPlayback(backend: Backend(), resolveVoice: { _, _ in nil }, voiceCatalog: {
            let outsideTask = withUnsafeCurrentTask { $0 == nil }
            calls.withLock { $0.append(!Thread.isMainThread && outsideTask) }
            return []
        })
        XCTAssertTrue(playback.voiceChoices.isEmpty)
        XCTAssertTrue(calls.withLock { $0.isEmpty }, "Reading menu data must not enumerate system voices")
        for _ in 0..<20 { playback.loadVoiceChoices() }
        for _ in 0..<100 where calls.withLock({ $0.isEmpty }) { try await Task.sleep(for: .milliseconds(5)) }
        // Wait until the catalog's MainActor publication before requesting again.
        try await Task.sleep(for: .milliseconds(20))
        for _ in 0..<20 { playback.loadVoiceChoices() }
        XCTAssertEqual(calls.withLock { $0 }, [true])
        playback.loadVoiceChoices(refresh: true)
        for _ in 0..<100 where calls.withLock({ $0.count < 2 }) { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertEqual(calls.withLock { $0 }, [true, true])
    }

    func testVoiceChangeDuringCatalogQueryGetsOneFollowUp() async throws {
        let calls = Mutex<Int>(0), gate = DispatchSemaphore(value: 0)
        defer { gate.signal() }
        let playback = SpeechPlayback(backend: Backend(), resolveVoice: { _, _ in nil }, voiceCatalog: {
            let number = calls.withLock { $0 += 1; return $0 }
            if number == 1 { gate.wait() }
            return []
        })
        playback.loadVoiceChoices()
        for _ in 0..<100 where calls.withLock({ $0 == 0 }) { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertEqual(calls.withLock { $0 }, 1)
        for _ in 0..<20 { playback.loadVoiceChoices(refresh: true) }
        gate.signal()
        for _ in 0..<100 where calls.withLock({ $0 < 2 }) { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertEqual(calls.withLock { $0 }, 2, "A change during discovery must not leave a stale cached list")
    }

    func testUnavailableVoiceAndBlankAnswerNeverStartSpeech() {
        let backend = Backend()
        let playback = SpeechPlayback(backend: backend, resolveVoice: { _, _ in nil })
        playback.speak("Some answer", messageID: ObjectIdentifier(backend), voiceIdentifier: "missing")
        XCTAssertNotNil(playback.error)
        playback.speak(" \n ", messageID: ObjectIdentifier(backend))
        XCTAssertTrue(backend.spoken.isEmpty)
        XCTAssertNil(playback.messageID)
    }
}

@MainActor
final class VoiceShortcutTests: XCTestCase {
    func testHoldRepeatReleaseAndOwnership() throws {
        let shortcut = PushToTalkShortcut()
        var starts = 0, stops = 0
        let owner = UUID()
        shortcut.install(owner: owner, begin: { starts += 1 }, end: { stops += 1 })
        defer { shortcut.remove() }
        func event(_ type: NSEvent.EventType, _ flags: NSEvent.ModifierFlags = .option, repeat repeating: Bool = false) throws -> NSEvent {
            try XCTUnwrap(NSEvent.keyEvent(with: type, location: .zero, modifierFlags: flags,
                timestamp: 0, windowNumber: 0, context: nil, characters: " ", charactersIgnoringModifiers: " ",
                isARepeat: repeating, keyCode: 49))
        }
        XCTAssertNotNil(shortcut.handle(try event(.keyDown, [.option, .command])))
        XCTAssertNil(shortcut.handle(try event(.keyDown)))
        XCTAssertNil(shortcut.handle(try event(.keyDown, repeat: true)))
        XCTAssertEqual(starts, 1)
        XCTAssertTrue(shortcut.isOwned(by: owner))
        shortcut.remove(owner: UUID())
        XCTAssertEqual(stops, 0)
        XCTAssertNil(shortcut.handle(try event(.keyUp)))
        XCTAssertEqual(stops, 1)
        XCTAssertNil(shortcut.handle(try event(.keyDown)))
        shortcut.remove(owner: owner)
        XCTAssertEqual(stops, 2)
        XCTAssertFalse(shortcut.isOwned(by: owner))
        XCTAssertNotNil(shortcut.handle(try event(.keyDown)))
    }
}

@MainActor
final class Build218NativeReviewTests: XCTestCase {
    func testNativeContractReviewRendering() async throws {
        guard ProcessInfo.processInfo.environment["LLMINI_BUILD218_NATIVE_UI"] == "1" else {
            throw XCTSkip("Opt in to isolated native review rendering")
        }
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let output = root.appendingPathComponent(".local/verification/2026-09-20/build218/native-review")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        for (name, prompt, dark) in [
            ("requirements", "измени только Sources/App.swift\nпрочитай README.md и Package.swift\nпосле правки запусти swift test", true),
            ("empty", "Объясни устройство проекта", false)
        ] {
            let view = TaskContractReviewView(prompt: prompt) { _ in }
                .environment(\.locale, Locale(identifier: "ru"))
                .environment(\.colorScheme, dark ? .dark : .light)
            let host = NSHostingView(rootView: view)
            let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 560, height: 610),
                styleMask: [.titled], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.contentView = host
            window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
            window.orderFront(nil)
            defer { window.orderOut(nil); window.close() }
            try await Task.sleep(for: .milliseconds(300))
            host.layoutSubtreeIfNeeded()
            let rendered = host.superview ?? host
            let bitmap = try XCTUnwrap(rendered.bitmapImageRepForCachingDisplay(in: rendered.bounds))
            rendered.cacheDisplay(in: rendered.bounds, to: bitmap)
            let data = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            XCTAssertGreaterThan(data.count, 1024)
            try data.write(to: output.appendingPathComponent(name + ".png"))
        }
    }
}
