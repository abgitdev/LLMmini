import Foundation

/// Tracks explicit reasoning channels for token measurements and interrupted-pass
/// recovery. Closing a channel or starting a tool payload ends the segment.
/// A bounded suffix recognizes delimiters split across token boundaries.
struct ReasoningSegmentTracker: Sendable {
    private(set) var isReasoning = false
    private(set) var isToolArguments = false
    private var finished = false
    private var suffix = ""

    static let openings = ["<think>", "<analysis>", "<reasoning>", "[THINK]",
        "<ifm|think>", "<ifm|think_fast>", "<ifm|think_faster>",
        "<|channel>thought", "<|channel>analysis", "<|channel|>analysis", "<|meta_sep|>analysis<|im_sep|>",
        "<|meta_sep|>analysis<|message|>"]
    static let closings = ["</think>", "</analysis>", "</reasoning>", "[/THINK]",
        "</ifm|think>", "</ifm|think_fast>", "</ifm|think_faster>",
        "<channel|>", "<|channel>final", "<|channel|>final", "<|channel|>commentary", "<|return|>", "<|meta_sep|>final", "<|im_end|>", "<|end|>"]
    static let tools = ["<tool_call>", "<|tool_call>", "<|tool_call|>", "<function=",
        "<|tool_calls_section_begin|>", "<|action_start|>", "<|call|>", "<ifm|tool_call>",
        "<ifm|tool_calls>", "<|python_tag|>", "[TOOL_CALLS]", "<start_function_call>",
        "<longcat_tool_call>", "<minimax:tool_call>", "<|tool_call_start|>",
        "<llmmini_tool_calls>", "<|tool_call_begin|>"]

    init(renderedSuffix: String) {
        // Inspect only the assistant's generation prefix, not quoted history.
        let tail = renderedSuffix.trimmingCharacters(in: .whitespacesAndNewlines)
        isReasoning = Self.openings.contains { tail.hasSuffix($0) }
    }

    mutating func consume(_ decodedToken: String) {
        guard !finished else { return }
        // Scan in character order so a token containing both close/open tags
        // cannot reopen a completed reasoning segment.
        for character in decodedToken {
            suffix.append(character)
            if suffix.count > 96 { suffix = String(suffix.suffix(96)) }
            if Self.tools.contains(where: { suffix.hasSuffix($0) }) {
                isToolArguments = true
                isReasoning = false
                finished = true
                return
            }
            if Self.closings.contains(where: { suffix.hasSuffix($0) }) {
                isReasoning = false
                finished = true
                return
            }
            if Self.openings.contains(where: { suffix.hasSuffix($0) }) {
                isReasoning = true
            }
        }
    }
}
