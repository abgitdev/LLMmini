import Foundation
import MLX
import MLXLMCommon
import XCTest
@testable import LLMini

private final class ManagedInputProbe: UserInputProcessor, @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    let reply: @Sendable () async throws -> LMInput
    init(reply: @escaping @Sendable () async throws -> LMInput) { self.reply = reply }
    private func record() { lock.lock(); count += 1; lock.unlock() }
    var calls: Int { lock.lock(); defer { lock.unlock() }; return count }
    func prepare(input: UserInput) async throws -> LMInput { record(); return try await reply() }
}

final class ManagedModelInputBudgetTests: XCTestCase {
    private func budget() throws -> ManagedModelInputBudget {
        try .init(maximumSequenceTokens: 4096, maximumOutputTokens: 1024)
    }
    func testZeroUnlimitedAndOversizedOutputDoNotConsumeReservedInputSpace() throws {
        let value = try budget()
        XCTAssertEqual(value.maximumPreparedTokens, 3072)
        for count in [nil, 0, -1, 1025] as [Int?] {
            XCTAssertThrowsError(try value.validateOutput(count))
        }
        XCTAssertNoThrow(try value.validateOutput(1))
        XCTAssertNoThrow(try value.validateOutput(1024))
        XCTAssertNoThrow(try value.validatePreparedTokenCount(3072))
        XCTAssertThrowsError(try value.validatePreparedTokenCount(3073))
        XCTAssertThrowsError(try value.validatePreparedTokenCount(0))
    }
    func testInvalidatedLeaseRefusesBeforeActualProcessorEntry() async throws {
        let lease = ManagedModelInputLease(budget: try budget())
        let probe = ManagedInputProbe { LMInput(tokens: MLXArray([1, 2])) }
        lease.invalidate()
        do { _ = try await ManagedModelInputProcessor(base: probe, lease: lease).prepare(input: UserInput(prompt: "x")); XCTFail() }
        catch { XCTAssertEqual(error as? ManagedModelMemoryError, .staleLease) }
        XCTAssertEqual(probe.calls, 0)
    }
    func testActualPreparedTokensArePreservedWithoutSecondTokenization() async throws {
        let lease = ManagedModelInputLease(budget: try budget())
        let tokens = [Int32(1), 400, 9]
        let probe = ManagedInputProbe { LMInput(tokens: MLXArray(tokens)) }
        let output = try await ManagedModelInputProcessor(base: probe, lease: lease).prepare(input: UserInput(prompt: "x"))
        XCTAssertEqual(output.text.tokens.asArray(Int32.self), tokens)
        XCTAssertEqual(probe.calls, 1)
    }
    func testProcessorOverflowAndFabricatedMediaRefuseAfterPreparation() async throws {
        let lease = ManagedModelInputLease(budget: try budget())
        let overflow = ManagedInputProbe { LMInput(tokens: MLXArray(Array(repeating: Int32(1), count: 3073))) }
        do { _ = try await ManagedModelInputProcessor(base: overflow, lease: lease).prepare(input: UserInput(prompt: "x")); XCTFail() }
        catch { XCTAssertEqual(error as? ManagedModelMemoryError, .sequenceTooLarge) }
        let media = ManagedInputProbe { LMInput(text: .init(tokens: MLXArray([1])), video: .init(pixels: zeros([1, 2, 3]))) }
        do { _ = try await ManagedModelInputProcessor(base: media, lease: lease).prepare(input: UserInput(prompt: "x")); XCTFail() }
        catch { XCTAssertEqual(error as? ManagedModelMemoryError, .textOnly) }
    }
    func testInvalidationAcrossActualProcessorAwaitCannotReturnPreparedInput() async throws {
        let lease = ManagedModelInputLease(budget: try budget())
        let probe = ManagedInputProbe {
            await Task.yield()
            lease.invalidate()
            return LMInput(tokens: MLXArray([1]))
        }
        do { _ = try await ManagedModelInputProcessor(base: probe, lease: lease).prepare(input: UserInput(prompt: "x")); XCTFail() }
        catch { XCTAssertEqual(error as? ManagedModelMemoryError, .staleLease) }
        XCTAssertEqual(probe.calls, 1)
    }
}

extension ManagedModelInputBudgetTests {
    func testBuild293SemanticDocumentsAllocateActualRemainingContextWithoutChangingComparison() throws {
        let shared = try ManagedModelInputBudget(maximumSequenceTokens: 4096, maximumOutputTokens: 4095, sharesSequenceBudget: true)
        XCTAssertEqual(shared.maximumPreparedTokens, 4095)
        for (requested, expected) in [(nil,1096),(0,1096),(500,500),(2000,1096),(Int.max,1096)] as [(Int?,Int)] {
            XCTAssertEqual(try shared.resolvedOutputTokens(requested: requested, promptTokens: 3000), expected)
        }
        XCTAssertEqual(try shared.resolvedOutputTokens(requested: nil, promptTokens: 4095), 1)
        for prompt in [-1,0,4096,Int.max] { XCTAssertThrowsError(try shared.resolvedOutputTokens(requested: nil, promptTokens: prompt)) }
        XCTAssertThrowsError(try shared.resolvedOutputTokens(requested: -1, promptTokens: 3000))
        let comparison = try budget()
        XCTAssertFalse(comparison.sharesSequenceBudget)
        XCTAssertEqual(comparison.maximumPreparedTokens, 3072)
        for output in [nil,0,1025] as [Int?] { XCTAssertThrowsError(try comparison.resolvedOutputTokens(requested: output, promptTokens: 3000)) }
        XCTAssertEqual(try comparison.resolvedOutputTokens(requested: 500, promptTokens: 3000), 500)
    }
    func testBuild293SemanticProcessorKeepsActualPromptAndRefusesExhaustedContext() async throws {
        let value = try ManagedModelInputBudget(maximumSequenceTokens: 4096, maximumOutputTokens: 4095, sharesSequenceBudget: true)
        for count in [4095,4096] {
            let probe = ManagedInputProbe { LMInput(tokens: MLXArray(Array(repeating: Int32(7), count: count))) }
            let processor = ManagedModelInputProcessor(base: probe, lease: ManagedModelInputLease(budget: value))
            do {
                let prepared = try await processor.prepare(input: UserInput(prompt: "fixture"))
                XCTAssertEqual(count, 4095); XCTAssertEqual(prepared.text.tokens.size, 4095)
                XCTAssertEqual(try value.resolvedOutputTokens(requested: nil, promptTokens: prepared.text.tokens.size), 1)
            } catch { XCTAssertEqual(count, 4096); XCTAssertEqual(error as? ManagedModelMemoryError, .sequenceTooLarge) }
            XCTAssertEqual(probe.calls, 1)
        }
    }
}
