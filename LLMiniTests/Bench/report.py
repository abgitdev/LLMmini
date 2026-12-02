"""Read durable AgentRunRecord evidence and report comparable benchmark runs."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import median
import sys

NUMBER = r"[0-9]+(?:\.[0-9]+)?"
PROMPT = re.compile(r"^pass: prompt (\d+) tok")
PREFILL = re.compile(rf"(?:^|, )prefill ({NUMBER})s(?=,|$)")
DECODE = re.compile(rf"(?:^|, )decode ({NUMBER})s(?=,|$)")
GENERATED = re.compile(r"(?:^|, )generated (\d+) tok(?=,|$)")
REASONING = re.compile(r"^reasoning: (\d+) tok")
COLD_QWEN = re.compile(r"^qwen-kv .*?, logical \d+, reused 0, new ([1-9]\d*)")
LOOP = re.compile(r"repetition_cut\b|consecutiveWithoutProgress=|(?:loop|repetition) (?:detected|guard triggered)", re.I)
# Which reasoning limit a pass ran with, a write_file the app refused, a failing-check loop notice.
PASS_KIND = re.compile(r"^Agent reasoning: .* kind=(plan|step)$")
REFUSED_WRITE = re.compile(r"^write refused: early=(true|false)$")
CHECK_LOOP = re.compile(r"^check loop notice: kind=(\w+) failures=\d+(?: in=child)?$")
# A long file a terminal command (heredoc, cp) replaced whole.
COMMAND_REWRITE = re.compile(r"^command rewrite: lines=(\d+)$")
# What the first pass after a compaction read again, and why it read everything when it did.
COMPACTION_PASS = re.compile(r"^Compaction pass: reason=compaction head=(\S+) reused=(\d+) read=(\d+)(?: full read: (.*))?$")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    staging = path.with_suffix(path.suffix + ".tmp")
    staging.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    staging.replace(path)


def capture(pattern, text, convert=float):
    match = pattern.search(text)
    return convert(match[1]) if match else None


def aggregate(samples):
    known = [value for value in samples if value is not None]
    return sum(known) if known else None


def trace_metrics(states, pass_documents=()):
    passes, cold, cuts = [], [], []
    names, failures, calls, rewrites, compactions = Counter(), 0, 0, 0, 0
    loops, budget_stops, retained_tools, trace_events = 0, 0, 0, 0
    trace_kinds, refused_writes, loop_notices, trace_guard_cuts = Counter(), Counter(), Counter(), 0
    command_rewrites = 0
    trace_compaction_passes = []
    for state in states:
        history = state.get("toolHistory") or []
        trace = state.get("executionTraceStorage") or []
        trace_events += len(trace)
        retained_tools += len(history)
        exchanges = (state.get("contextStateStorage") or {}).get("exchanges") or []
        pending = sum(row.get("result") is None for row in exchanges)
        calls += state.get("evaluationToolResultCountStorage", len(history)) + pending
        failures += state.get("evaluationFailedToolResultCountStorage",
                              sum(row.get("outcomeKindStorage", "failed" if row.get("error") else "succeeded") != "succeeded" for row in history)) + pending
        names.update(row.get("toolName") for row in history)
        writes = {row.get("callID") for row in history if row.get("toolName") == "write_file"}
        rewrites += sum(row.get("callID") in writes and row.get("previousDigest") is not None
                        and row["previousDigest"] != row.get("resultingDigest")
                        for row in state.get("mutationReceiptsStorage") or [])
        compactions += state.get("contextCompactionCountStorage") or 0
        active = None
        detected_loops, repetition_stops = 0, 0
        qwen_by_step, generic_cold = set(), {}
        for event in trace:
            text = event.get("summary", "")
            step = event.get("step")
            reason = event.get("stopReason")
            if (prompt := capture(PROMPT, text, int)) is not None:
                active = dict(promptTokens=prompt, generated=capture(GENERATED, text, int),
                              reasoning=None, prefill=capture(PREFILL, text), decode=capture(DECODE, text))
                passes.append(active)
            elif (tokens := capture(REASONING, text, int)) is not None:
                if active is not None:
                    active["reasoning"] = tokens
                if text.endswith(", cut"):
                    cuts.append(capture(re.compile(r", limit (\d+)"), text, int))
                trace_guard_cuts += text.endswith(", code guard")
            elif (kind := capture(PASS_KIND, text, str)) is not None:
                trace_kinds[kind] += 1
            elif (early := capture(REFUSED_WRITE, text, str)) is not None:
                refused_writes[early] += 1
            elif (kind := capture(CHECK_LOOP, text, str)) is not None:
                loop_notices[kind] += 1
            elif capture(COMMAND_REWRITE, text, int) is not None:
                command_rewrites += 1
            elif match := COMPACTION_PASS.match(text):
                trace_compaction_passes.append(dict(head=None if match[1] == "unknown" else int(match[1]),
                                                    reused=int(match[2]), read=int(match[3]), fullRead=match[4]))
            elif text.startswith("qwen-kv "):
                qwen_by_step.add(step)
                if COLD_QWEN.search(text):
                    why = re.search(r", invalidate (.*?)(?=, prefill |, decode |, generated |$)", text)
                    why = why[1] if why else "unreported"
                    if why.casefold() != "cold start":
                        cold.append(dict(reason=why, seconds=capture(PREFILL, text)))
            elif text.startswith("Cold prefill") and step is not None:
                why = re.search(r"reason=(.*?) firstDifferingToken=", text)
                generic_cold[step] = why[1] if why else text.removeprefix("Cold prefill: ")
            detected_loops += bool(LOOP.search(text))
            repetition_stops += reason == "repetitiveGeneration"
            budget_stops += reason == "budgetExceeded"
        loops += detected_loops or repetition_stops
        for step, why in generic_cold.items():
            if step > 1 and step not in qwen_by_step and why.casefold() != "cold start":
                cold.append(dict(reason=why, seconds=None))
    documents = list(pass_documents)
    typed = [row for doc in documents for row in doc["passes"]]
    memory_receipts = [decision for row in typed for decision in row.get("memoryDecisions", [])]
    reasons = Counter(item["reason"] for item in cold)
    # The typed pass receipts are complete; the trace is the fallback when a run saved none.
    typed_kinds = Counter(row["reasoningBudgetKind"] for row in typed if row.get("reasoningBudgetKind"))
    typed_ends = Counter(row["reasoningEnd"] for row in typed if row.get("reasoningEnd"))

    def reasoned(kind):
        return aggregate([row.get("reasoningTokens") for row in typed if row.get("reasoningBudgetKind") == kind])
    typed_reasoning = [row["reasoningTokens"] for row in typed if "reasoningTokens" in row]
    typed_answers = [row["answerAndToolTokens"] for row in typed if "answerAndToolTokens" in row]
    # This is the producer's non-reasoning count, including tool argument tokens.
    answer = aggregate(typed_answers) if typed_answers else aggregate(
        [max(0, row["generated"] - row["reasoning"]) for row in passes
         if row["generated"] is not None and row["reasoning"] is not None])
    return {
        "traceEvents": trace_events, "passes": len(passes),
        "prefillSeconds": aggregate([p["prefill"] for p in passes]),
        "decodeSeconds": aggregate([p["decode"] for p in passes]),
        "generatedTokens": aggregate([p["generated"] for p in passes]),
        "reasoningTokens": aggregate(typed_reasoning or [p["reasoning"] for p in passes]),
        "answerAndToolTokens": answer, "maxPromptTokens": max((p["promptTokens"] for p in passes), default=None),
        "fullRereads": len(cold), "fullRereadSeconds": aggregate([row["seconds"] for row in cold]),
        "timedRereads": sum(row["seconds"] is not None for row in cold), "rereadReasons": dict(reasons),
        "compactions": compactions, "toolCalls": calls, "failedToolCalls": failures,
        "retainedToolCalls": retained_tools, "terminalCalls": names["terminal"], "wholeFileRewrites": rewrites,
        "subagentCalls": names["delegate_task"], "launchCalls": names["launch_app"],
        "reasoningBudgetCuts": len(cuts), "budgetStops": budget_stops, "loopDetections": loops,
        "reasoningBudgetKinds": dict(typed_kinds or trace_kinds),
        "planReasoningTokens": reasoned("plan"), "stepReasoningTokens": reasoned("step"),
        "reasoningEnds": dict(typed_ends),
        "reasoningCodeGuardCuts": typed_ends["code_guard"] if typed_ends else trace_guard_cuts,
        "reasoningPasses": [{"kind": row.get("reasoningBudgetKind"), "budget": row.get("reasoningBudget"),
                             "tokens": row.get("reasoningTokens"), "end": row.get("reasoningEnd"),
                             "cutAtToken": row.get("reasoningCutAtToken")}
                            for row in typed if row.get("reasoningBudgetKind") or row.get("reasoningBudget")],
        "refusedWrites": sum(refused_writes.values()), "refusedWritesBeforeContent": refused_writes["true"],
        "checkLoopNotices": sum(loop_notices.values()), "checkLoopNoticeKinds": dict(loop_notices),
        "commandRewrites": command_rewrites,
        "compactionPasses": [dict(head=row["compactionReuse"].get("headTokens"), reused=row["compactionReuse"].get("reusedTokens"),
                                  read=row["compactionReuse"].get("readTokens"), fullRead=row["compactionReuse"].get("fullRead"))
                             for row in typed if row.get("compactionReuse")] or trace_compaction_passes,
        "effectiveReasoningBudgets": sorted({row["reasoningBudget"] for row in typed if "reasoningBudget" in row}
                                           | {value for value in cuts if value is not None}),
        "mtpStatuses": dict(Counter(key for row in typed for key in row.get("mtpStatus", {}))),
        "mtpDraftedTokens": aggregate([row.get("draftedTokens") for row in typed]),
        "mtpAcceptedTokens": aggregate([row.get("acceptedTokens") for row in typed]),
        "detailedPasses": len(typed),
        "expectedDetailedPasses": sum(doc["expectedPasses"] for doc in documents) if documents else None,
        "memoryDecisionStagesInRecords": dict(Counter(row["stage"] for row in memory_receipts)),
        "omittedMemoryDecisions": sum(row.get("omittedMemoryDecisions") or 0 for row in typed),
        "effectiveKVBitsInRecords": dict(Counter(str(row.get("effectiveKVBits") or "off") for row in memory_receipts)),
        "metricCoverage": {key: sum(p[key] is not None for p in passes)
                           for key in ("prefill", "decode", "generated", "reasoning")},
    }


def spread(values):
    if not values:
        return None
    center = median(values)
    return dict(median=center, min=min(values), max=max(values),
                spreadPercent=(max(values) - min(values)) / center * 100 if center else None)


def comparison_key(run):
    config = run["configuration"]
    keys = ("fixtureSHA256", "contextTokens", "reasoning", "reasoningBudget", "kvMode", "mtp", "seed", "tier", "metalPercent")
    return run["task"], run["model"], tuple(config.get(key) for key in keys)


def fmt(value, scale=1.0):
    return "—" if value is None else f"{value / scale:.2f}"


def normalized_label(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def summarize(runs, session, baseline=(), baseline_commit=None):
    grouped = defaultdict(list)
    prior = defaultdict(list)
    for run in runs:
        grouped[comparison_key(run)].append(run)
    for run in baseline:
        if baseline_commit is None or run["baseCommit"] == baseline_commit:
            prior[comparison_key(run)].append(run)
    lines = [
        "# Production Agent benchmark",
        "",
        f"Mode **{session['mode']}**. Base **{session['baseCommit']}**. Runner **{session['runnerCommit']}**.",
        f"Compared with **{baseline_commit}**." if baseline_commit else "Baseline comparison unavailable.",
        "",
        "| Task | Model | Tier | Real runs / planned | Acceptance | Wall median [min–max] min | Spread % | Δ median % | Passes | Prefill / decode min | Reasoning / answer+tool tokens | Re-reads / min | Compactions | Tools / failures | Plan / step reasoning tokens | Code-guard cuts | Refused writes | Loop notices |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, rows in grouped.items():
        head = rows[0]
        completed = [r for r in rows if r.get("host", {}).get("agentRecords")]
        passed = sum(row.get("acceptancePassed") is True for row in completed)
        timed = [r for r in completed if r.get("status") in ("passed", "failed")]
        timings = spread([r["host"]["wallSeconds"] for r in timed if r["host"].get("wallSeconds") is not None])
        current = timings["median"] if timings else None
        def effective(run):
            host = run.get("host", {})
            return host.get("modelFingerprint"), host.get("effectiveContextTokens")
        cohort = {effective(r) for r in timed}
        comparable = [r["host"]["wallSeconds"] for r in prior[key]
                      if r.get("status") in ("passed", "failed") and r.get("host", {}).get("wallSeconds") is not None
                      and effective(r) in cohort]
        previous = spread(comparable)
        delta = (current / previous["median"] - 1) * 100 if current is not None and previous and previous["median"] else None
        wall = "—" if timings is None else f"{fmt(current, 60)} [{fmt(timings['min'], 60)}–{fmt(timings['max'], 60)}]"
        def mid(metric):
            values = [r["metrics"][metric] for r in completed if r["metrics"].get(metric) is not None]
            return median(values) if values else None
        lines.append("| " + " | ".join(map(normalized_label, (
            head["task"], head["model"], head["configuration"]["tier"], f"{len(completed)}/{len(rows)}",
            f"{passed}/{len(completed)}", wall, fmt(timings["spreadPercent"] if timings else None), fmt(delta),
            fmt(mid("passes")), f"{fmt(mid('prefillSeconds'), 60)} / {fmt(mid('decodeSeconds'), 60)}",
            f"{fmt(mid('reasoningTokens'))} / {fmt(mid('answerAndToolTokens'))}",
            f"{fmt(mid('fullRereads'))} / {fmt(mid('fullRereadSeconds'), 60)}", fmt(mid("compactions")),
            f"{fmt(mid('toolCalls'))} / {fmt(mid('failedToolCalls'))}",
            f"{fmt(mid('planReasoningTokens'))} / {fmt(mid('stepReasoningTokens'))}",
            fmt(mid("reasoningCodeGuardCuts")), fmt(mid("refusedWrites")), fmt(mid("checkLoopNotices"))
        ))) + " |")
    lines += [
        "", "Wall time covers the Agent turn. Timeout and interrupted runs are excluded from wall regressions.",
        "Spread is (max − min) / median. Per-run JSON includes coverage, launch receipts, memory and configuration.",
        "Answer tokens include tool arguments. Missing timings are shown as —.",
        "Plan / step reasoning is the thought of passes marked as planning and as acting; each pass's limit is in the run's JSON.",
        "A code-guard cut closed an acting pass's thought at a code draft; a refused write is a write_file to an existing long file.",
        "", "## Run outcomes", "",
    ]
    for run in runs:
        reason = f" · {normalized_label(run['reason'])}" if run.get("reason") else ""
        name = f"{run['task']} · {run['model']} · repeat {run['repeat']}"
        lines.append(f"- {name} · **{run['status']}**{reason} · [JSON]({run['id']}.json)")
    return "\n".join(lines) + "\n"


def read_runs(directory):
    return [data for path in sorted(Path(directory).glob("*.json"))
            if (data := load(path)).get("schema") == "n18-run-1"]


if __name__ == "__main__":
    if len(sys.argv) not in (2, 4):
        raise SystemExit("usage: report.py SESSION [BASELINE_SESSION BASELINE_COMMIT]")
    session_dir = Path(sys.argv[1])
    baseline_dir, commit = sys.argv[2:] if len(sys.argv) == 4 else (None, None)
    print(summarize(read_runs(session_dir), load(session_dir / "session.json"),
                    read_runs(baseline_dir) if baseline_dir else (), commit), end="")
