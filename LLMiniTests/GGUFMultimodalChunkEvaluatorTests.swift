// Native chunk ordering and cooperative cancellation boundaries.
import XCTest
@testable import LLMini

final class GGUFMultimodalChunkEvaluatorTests: XCTestCase {
    func testNativePositionsChainWithoutAssumingTokenCountAndOnlyFinalChunkHasLogits() throws {
        var starts: [Int32] = []
        var initialOutputs: [Int32] = []
        var flags: [Bool] = []
        let position = try GGUFMultimodalChunkEvaluator.evaluate(
            chunkCount: 3, initialPosition: 7
        ) { index, start, logitsLast, nextPosition in
            starts.append(start)
            initialOutputs.append(nextPosition)
            flags.append(logitsLast)
            if index == 1 {
                // A native image result is an actual positional span, not its
                // embedding/token count. Trust the returned position exactly.
                nextPosition = 101
            } else {
                // Pinned mtmd text evaluation increments the output in place.
                nextPosition += index == 0 ? 3 : 2
            }
            return 0
        }
        XCTAssertEqual(starts, [7, 10, 101])
        XCTAssertEqual(initialOutputs, starts)
        XCTAssertEqual(flags, [false, false, true])
        XCTAssertEqual(position, 103)
    }

    func testDisabledLogitsAndEmptyInputPreserveNativeLoopSemantics() throws {
        var flags: [Bool] = []
        let position = try GGUFMultimodalChunkEvaluator.evaluate(
            chunkCount: 2, initialPosition: 5, logitsLast: false
        ) { _, _, logitsLast, nextPosition in
            flags.append(logitsLast)
            nextPosition += 1
            return 0
        }
        XCTAssertEqual(flags, [false, false])
        XCTAssertEqual(position, 7)

        var emptyVisits = 0
        let emptyPosition = try GGUFMultimodalChunkEvaluator.evaluate(
            chunkCount: 0, initialPosition: 19
        ) { _, _, _, _ in
            emptyVisits += 1
            return 0
        }
        XCTAssertEqual(emptyVisits, 0)
        XCTAssertEqual(emptyPosition, 19)
    }

    func testFirstNativeFailureIsForwardedExactlyAndLaterChunksNeverEnter() {
        for nativeCode in [Int32(-7), Int32(1)] {
            var visits: [Int] = []
            do {
                _ = try GGUFMultimodalChunkEvaluator.evaluate(chunkCount: 3) {
                    index, _, _, nextPosition in
                    visits.append(index)
                    nextPosition += 9
                    return index == 1 ? nativeCode : 0
                }
                XCTFail("Native failure must not produce a successful position")
            } catch GGUFRuntimeError.decodeFailed(let code) {
                XCTAssertEqual(code, nativeCode)
            } catch {
                XCTFail("Unexpected error: \(error)")
            }
            XCTAssertEqual(visits, [0, 1])
        }
    }

    func testCancellationBeforeEvaluationNeverEntersDecoderEvenForEmptyInput() async {
        for chunkCount in [0, 3] {
            let worker = Task { () -> (Int, Bool) in
                var visits = 0
                withUnsafeCurrentTask { $0?.cancel() }
                do {
                    _ = try GGUFMultimodalChunkEvaluator.evaluate(chunkCount: chunkCount) {
                        _, _, _, _ in
                        visits += 1
                        return 0
                    }
                    return (visits, false)
                } catch is CancellationError {
                    return (visits, true)
                } catch {
                    return (visits, false)
                }
            }
            let (visits, cancelled) = await worker.value
            XCTAssertTrue(cancelled)
            XCTAssertEqual(visits, 0)
        }
    }

    func testCancellationDuringSuccessfulChunkStopsNextChunkAndFinalSuccess() async {
        for chunkCount in [1, 3] {
            let worker = Task { () -> ([Int], Bool) in
                var visits: [Int] = []
                do {
                    _ = try GGUFMultimodalChunkEvaluator.evaluate(chunkCount: chunkCount) {
                        index, _, _, nextPosition in
                        visits.append(index)
                        nextPosition += 11
                        withUnsafeCurrentTask { $0?.cancel() }
                        return 0
                    }
                    return (visits, false)
                } catch is CancellationError {
                    return (visits, true)
                } catch {
                    return (visits, false)
                }
            }
            let (visits, cancelled) = await worker.value
            XCTAssertTrue(cancelled, "Cancellation after the final chunk must also refuse success")
            XCTAssertEqual(visits, [0])
        }
    }

    func testNativeFailureKeepsItsErrorCodeWhenCancellationArrivesDuringThatChunk() async {
        let worker = Task { () -> ([Int], Int32?) in
            var visits: [Int] = []
            do {
                _ = try GGUFMultimodalChunkEvaluator.evaluate(chunkCount: 3) {
                    index, _, _, _ in
                    visits.append(index)
                    withUnsafeCurrentTask { $0?.cancel() }
                    return -17
                }
                return (visits, nil)
            } catch GGUFRuntimeError.decodeFailed(let code) {
                return (visits, code)
            } catch {
                return (visits, nil)
            }
        }
        let (visits, code) = await worker.value
        XCTAssertEqual(visits, [0])
        XCTAssertEqual(code, -17)
    }
}
