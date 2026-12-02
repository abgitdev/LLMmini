"""Regression tests for parsing receipts and stratifying benchmark comparisons."""
from pathlib import Path
import tempfile
import unittest

from acceptance import stage, swift_product_directory
from report import capture, DECODE, GENERATED, read_runs, spread, summarize, trace_metrics, write


class TraceTests(unittest.TestCase):
    def test_decode_duration_does_not_match_rate(self):
        self.assertEqual(capture(DECODE, "pass: prompt 10 tok, decode 200.0 tok/s, decode 1.2s"), 1.2)
        self.assertIsNone(capture(DECODE, "pass: prompt 10 tok, decode 200.0 tok/s"))
        self.assertIsNone(capture(GENERATED, "generated tokens unavailable (pass interrupted before final metrics)"))

    def test_partial_pass_is_counted_without_fabricating_metrics(self):
        metric = trace_metrics([{"executionTraceStorage": [
            {"step": 1, "summary": "pass: prompt 100 tok, generated tokens unavailable (pass interrupted before final metrics)"},
        ]}])
        self.assertEqual(metric["passes"], 1)
        self.assertIsNone(metric["decodeSeconds"])
        self.assertIsNone(metric["generatedTokens"])
        self.assertEqual(metric["metricCoverage"]["generated"], 0)

    def test_cold_rereads_exclude_initial_load_and_deduplicate_diagnostic(self):
        result = trace_metrics([{"executionTraceStorage": [
            {"step": 0, "summary": "qwen-kv session=a, logical 50, reused 0, new 50, invalidate cold start, prefill 2.0s"},
            {"step": 2, "summary": "Cold prefill: reason=restore missing firstDifferingToken=0"},
            {"step": 2, "summary": "qwen-kv session=a, logical 100, reused 0, new 100, invalidate restore missing, prefill 4.8s"},
            {"step": 3, "summary": "qwen-kv session=a, logical 180, reused 100, new 80, prefill 2.0s"},
            {"step": 4, "summary": "Cold prefill: reason=compaction firstDifferingToken=0"},
        ]}])
        self.assertEqual(result["fullRereads"], 2)
        self.assertEqual(result["fullRereadSeconds"], 4.8)
        self.assertEqual(result["rereadReasons"], {"restore missing": 1, "compaction": 1})
        self.assertEqual(result["timedRereads"], 1)

    def test_tool_history_totals_and_whole_file_rewrites(self):
        result = trace_metrics([{
            "evaluationToolResultCountStorage": 80, "evaluationFailedToolResultCountStorage": 5,
            "contextStateStorage": {"exchanges": [{"call": {"id": "pending"}}]},
            "toolHistory": [{"callID": call, "toolName": name, "outcomeKindStorage": "succeeded"}
                            for call, name in [("a", "write_file"), ("b", "write_file"), ("c", "apply_patch"), ("d", "terminal")]],
            "mutationReceiptsStorage": [
                {"callID": "a", "resultingDigest": "A"},
                {"callID": "b", "previousDigest": "A", "resultingDigest": "B"},
                {"callID": "c", "previousDigest": "A", "resultingDigest": "B"},
            ],
        }])
        self.assertEqual(result["toolCalls"], 81)
        self.assertEqual(result["failedToolCalls"], 6)
        self.assertEqual(result["wholeFileRewrites"], 1)
        self.assertEqual(result["terminalCalls"], 1)

    def test_reasoning_loop_and_typed_memory_and_mtp(self):
        state = {"contextCompactionCountStorage": 3, "executionTraceStorage": [
            {"summary": "pass: prompt 100 tok, prefill 1.0s, generated 80 tok, decode 10.0 tok/s, decode 8.0s"},
            {"summary": "reasoning: 40 tok in 4.0s, limit 40, cut"},
            {"summary": "repetition_cut detector=token period=4 consecutiveWithoutProgress=1"},
            {"summary": "", "stopReason": "budgetExceeded"},
        ]}
        typed = {"expectedPasses": 2, "passes": [{
            "reasoningTokens": 39, "answerAndToolTokens": 40, "reasoningBudget": 40,
            "mtpStatus": {"ready": {}}, "draftedTokens": 6, "acceptedTokens": 4,
            "omittedMemoryDecisions": 2, "memoryDecisions": [{"stage": "conversion", "effectiveKVBits": 8}],
        }]}
        result = trace_metrics([state], [typed])
        expected = {"reasoningTokens": 39, "answerAndToolTokens": 40, "reasoningBudgetCuts": 1,
                    "loopDetections": 1, "budgetStops": 1, "compactions": 3, "mtpStatuses": {"ready": 1},
                    "mtpDraftedTokens": 6, "mtpAcceptedTokens": 4, "detailedPasses": 1, "expectedDetailedPasses": 2,
                    "memoryDecisionStagesInRecords": {"conversion": 1}, "effectiveKVBitsInRecords": {"8": 1},
                    "omittedMemoryDecisions": 2}
        self.assertEqual({key: result[key] for key in expected}, expected)

    def test_n31_budget_kinds_reasoning_ends_refused_writes_and_loop_notices(self):
        state = {"executionTraceStorage": [
            {"summary": "Agent reasoning: level=medium budget=4096 kind=plan"},
            {"summary": "pass: prompt 100 tok, prefill 1.0s, generated 4200 tok, decode 420.0s"},
            {"summary": "reasoning: 4096 tok in 400.0s, limit 4096, cut"},
            {"summary": "Agent reasoning: level=medium budget=1024 kind=step"},
            {"summary": "pass: prompt 4400 tok, generated 400 tok, decode 40.0s"},
            {"summary": "reasoning: 300 tok in 30.0s, limit 1024, code guard"},
            {"summary": "write refused: early=true"},
            {"summary": "write refused: early=false"},
            {"summary": "Agent reasoning: level=medium budget=1024 kind=step"},
            {"summary": "check loop notice: kind=test failures=3"},
            {"summary": "check loop notice: kind=build failures=3"},
            {"summary": "check loop notice: kind=test failures=4 in=child"},
            {"summary": "command rewrite: lines=488"},
            {"summary": "write refused: the model wrote this sentence, not the app"},
        ]}
        typed = {"expectedPasses": 3, "passes": [
            {"reasoningBudgetKind": "plan", "reasoningBudget": 4096, "reasoningTokens": 4096,
             "reasoningCutAtToken": 4096, "reasoningEnd": "limit", "answerAndToolTokens": 104},
            {"reasoningBudgetKind": "step", "reasoningBudget": 1024, "reasoningTokens": 300,
             "reasoningCutAtToken": 300, "reasoningEnd": "code_guard", "answerAndToolTokens": 100},
            {"reasoningBudgetKind": "step", "reasoningBudget": 1024, "reasoningTokens": 120,
             "reasoningEnd": "model", "answerAndToolTokens": 60},
            {"answerAndToolTokens": 10},
        ]}
        result = trace_metrics([state], [typed])
        expected = {"reasoningBudgetKinds": {"plan": 1, "step": 2}, "planReasoningTokens": 4096, "stepReasoningTokens": 420,
                    "reasoningEnds": {"limit": 1, "code_guard": 1, "model": 1}, "reasoningCodeGuardCuts": 1,
                    "reasoningBudgetCuts": 1, "refusedWrites": 2, "refusedWritesBeforeContent": 1,
                    "checkLoopNotices": 3, "checkLoopNoticeKinds": {"test": 2, "build": 1}, "commandRewrites": 1}
        self.assertEqual({key: result[key] for key in expected}, expected)
        self.assertEqual(result["reasoningPasses"], [
            {"kind": "plan", "budget": 4096, "tokens": 4096, "end": "limit", "cutAtToken": 4096},
            {"kind": "step", "budget": 1024, "tokens": 300, "end": "code_guard", "cutAtToken": 300},
            {"kind": "step", "budget": 1024, "tokens": 120, "end": "model", "cutAtToken": None},
        ])
        # A run that saved no typed passes still reports what its trace says.
        untyped = trace_metrics([state])
        self.assertEqual(untyped["reasoningBudgetKinds"], {"plan": 1, "step": 2})
        self.assertEqual(untyped["reasoningCodeGuardCuts"], 1)
        self.assertEqual(untyped["reasoningEnds"], {})
        self.assertIsNone(untyped["planReasoningTokens"])
        # A run from before these receipts reports nothing rather than zeros it did not measure.
        old = trace_metrics([{"executionTraceStorage": [{"summary": "Agent reasoning: level=medium budget=4096"}]}])
        self.assertEqual((old["reasoningBudgetKinds"], old["refusedWrites"], old["checkLoopNotices"], old["commandRewrites"]),
                         ({}, 0, 0, 0))

    def test_n33_compaction_passes_from_receipts_or_trace(self):
        state = {"executionTraceStorage": [
            {"summary": "Working context compacted to a session record: 55302 → 10438 tokens (target 13107); 52 earlier tool calls summarized, 4 recent turns kept"},
            {"summary": "Compaction pass: reason=compaction head=3072 reused=3072 read=7366"},
            {"summary": "Compaction pass: reason=compaction head=unknown reused=0 read=9100 full read: no head checkpoint: given up under memory pressure"},
        ]}
        untyped = trace_metrics([state])
        self.assertEqual(untyped["compactionPasses"], [
            {"head": 3072, "reused": 3072, "read": 7366, "fullRead": None},
            {"head": None, "reused": 0, "read": 9100, "fullRead": "no head checkpoint: given up under memory pressure"},
        ])
        typed = {"expectedPasses": 1, "passes": [{"compactionReuse": {"reason": "compaction", "headTokens": 3072,
                                                                       "reusedTokens": 3072, "readTokens": 7366}}]}
        self.assertEqual(trace_metrics([state], [typed])["compactionPasses"],
                         [{"head": 3072, "reused": 3072, "read": 7366, "fullRead": None}])
        self.assertEqual(trace_metrics([{"executionTraceStorage": []}])["compactionPasses"], [])

    def test_fixture_staging_keeps_seed_and_skill_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stage("swift-repair", root)
            self.assertTrue((root / "Package.swift").is_file())
            self.assertTrue((root / "Tests/SlugTests/SlugTests.swift").is_file())
            prompts = root / "private-prompts"
            source = prompts / "threejs-browser2026/SKILL.md"
            source.parent.mkdir(parents=True)
            source.write_text("Synthetic skill fixture")
            stage("straw-archer", root, prompts)
            self.assertEqual((root / ".agents/skills/threejs-browser2026/SKILL.md").read_text(), source.read_text())


class AcceptanceTests(unittest.TestCase):
    def test_swiftpm_product_path_resolves_only_within_workspace(self):
        with tempfile.TemporaryDirectory() as temporary:
            top = Path(temporary).resolve()
            work = top / "workspace"
            actual = work / ".build/apple/Products/Debug"
            actual.mkdir(parents=True)
            debug = work / ".build/debug"
            debug.symlink_to(actual)
            self.assertEqual(swift_product_directory(f"warning: text\n{debug}\n", work), actual)
            self.assertIsNone(swift_product_directory(f"{top}\n", work))


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.session = {"mode": "smoke", "baseCommit": "new", "runnerCommit": "runner"}

    def row(self, seconds, *, commit="new", status="passed", settings=None, repeat=1):
        return {"schema": "n18-run-1", "id": f"task-{repeat}", "baseCommit": commit, "repeat": repeat,
                "task": "a|b", "model": "Qwen", "status": status,
                "configuration": {"tier": "physical", "contextTokens": 32768, **(settings or {})},
                "host": {"agentRecords": [{"id": "r"}], "wallSeconds": seconds} if seconds else {},
                "acceptancePassed": status == "passed", "reason": "blocked" if not seconds else None,
                "metrics": {"passes": 2, "reasoningTokens": 0}}

    def test_spread_and_regression_match_only_requested_baseline_settings(self):
        runs = [self.row(60), self.row(120, status="failed", repeat=2), self.row(200, status="timeout", repeat=3)]
        prior = [self.row(75, commit="old"), self.row(10, commit="old", settings={"mtp": True}),
                 self.row(100, commit="different")]
        rendered = summarize(runs, self.session, prior, "old")
        self.assertIn(r"| a\|b | Qwen | physical | 3/3 | 1/3 | 1.50 [1.00–2.00] | 66.67 | 20.00 |", rendered)
        self.assertEqual(spread([100]), {"median": 100, "min": 100, "max": 100, "spreadPercent": 0})

    def test_n31_columns_follow_the_existing_ones(self):
        row = self.row(60)
        row["metrics"].update(planReasoningTokens=4096, stepReasoningTokens=420, reasoningCodeGuardCuts=1,
                              refusedWrites=2, checkLoopNotices=1)
        rendered = summarize([row, self.row(60, repeat=2)], self.session)
        self.assertIn("| Plan / step reasoning tokens | Code-guard cuts | Refused writes | Loop notices |", rendered)
        self.assertIn("| 4096.00 / 420.00 | 1.00 | 2.00 | 1.00 |", rendered)
        # Runs measured before these receipts leave the cells empty, not zero.
        self.assertIn("| — / — | — | — | — |", summarize([self.row(60)], self.session))

    def test_blocked_run_keeps_acceptance_unknown(self):
        rendered = summarize([self.row(None, status="not-run")], self.session)
        self.assertIn("| 0/1 | 0/0 | — |", rendered)
        self.assertIn("**not-run** · blocked", rendered)

    def test_json_reader_ignores_session_and_roundtrips_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write(root / "session.json", self.session)
            row = self.row(60)
            write(root / "01-task.json", row)
            self.assertEqual(read_runs(root), [row])


if __name__ == "__main__":
    unittest.main()
