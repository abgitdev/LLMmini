import XCTest
@testable import LLMini

@MainActor
final class ScheduledIdentityCompletedWorkerTests: XCTestCase {
    private enum Failure: Error { case expected }
    @MainActor private final class ActorReturnGate {
        let completed = XCTestExpectation(description: "Detached worker result acknowledged before actor validation")
        private var continuation: CheckedContinuation<Void, Never>?
        var acknowledgements = 0
        func wait() async {
            acknowledgements += 1
            await withCheckedContinuation {
                continuation = $0
                completed.fulfill()
            }
        }
        func release() { continuation?.resume(); continuation = nil }
    }

    private func completedWorkerRace(fails: Bool, file: StaticString = #filePath, line: UInt = #line) async {
        let owner = ScheduledComputerIdentityPreparation(), oldGate = ActorReturnGate(), newGate = ActorReturnGate()
        owner.completedWorkerReturnForTesting = { await oldGate.wait() }
        var oldReturned = false, newReturned = false
        let old = Task { @MainActor in
            defer { oldReturned = true }
            do {
                let value = try await owner.run { () throws -> Int in
                    if fails { throw Failure.expected }
                    return 11
                }
                return Result<Int, Error>.success(value)
            } catch { return .failure(error) }
        }
        await fulfillment(of: [oldGate.completed], timeout: 3)
        XCTAssertEqual(oldGate.acknowledgements, 1, file: file, line: line)
        XCTAssertFalse(oldReturned, "The completed Task's caller has not validated or returned", file: file, line: line)
        // This joins the ACTUALLY completed Task, while its actor-side caller
        // remains explicitly suspended. No yield/sleep is used to infer order.
        await owner.cancelAndWait()
        XCTAssertFalse(oldReturned, file: file, line: line)
        owner.completedWorkerReturnForTesting = { await newGate.wait() }
        let newer = Task { @MainActor in
            defer { newReturned = true }
            do { return Result<Int, Error>.success(try await owner.run { 22 }) }
            catch { return .failure(error) }
        }
        await fulfillment(of: [newGate.completed], timeout: 3)
        oldGate.release()
        let oldResult = await old.value
        switch oldResult {
        case .success: XCTFail("Completed stale value escaped generation validation", file: file, line: line)
        case .failure(let error):
            XCTAssertTrue(error is CancellationError, "Stale error must also be rejected, not exposed: \(error)", file: file, line: line)
        }
        XCTAssertTrue(oldReturned, file: file, line: line)
        XCTAssertFalse(newReturned, "Old cleanup must retain the replacement caller", file: file, line: line)
        newGate.release()
        switch await newer.value {
        case .success(let value): XCTAssertEqual(value, 22, file: file, line: line)
        case .failure(let error): XCTFail("New generation lost: \(error)", file: file, line: line)
        }
        XCTAssertTrue(newReturned, file: file, line: line)
        owner.completedWorkerReturnForTesting = nil
        await owner.cancelAndWait()
    }

    func testCompletedSuccessBeforeActorDrainIsRejectedAndReplacementRetained() async {
        await completedWorkerRace(fails: false)
    }
    func testCompletedErrorBeforeActorDrainIsRejectedAndReplacementRetained() async {
        await completedWorkerRace(fails: true)
    }
}
