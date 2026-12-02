// Copyright © 2025 Apple Inc.

import Foundation

/// Parser for JSON format: <tag>{"name": "...", "arguments": {...}}</tag>
/// Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tool_parsers/default.py
public struct JSONToolCallParser: ToolCallParser, Sendable {
    public let startTag: String?
    public let endTag: String?

    public init(startTag: String, endTag: String) {
        self.startTag = startTag
        self.endTag = endTag
    }

    public func parse(content: String, tools: [[String: any Sendable]]?) -> ToolCall? {
        guard let start = startTag, let end = endTag else { return nil }

        var text = content.trimmingCharacters(in: .whitespacesAndNewlines)
        // Protocol markers inside bare JSON strings remain argument data.
        if !text.hasPrefix("{"), let startRange = text.range(of: start) {
            text = String(text[startRange.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if text.hasSuffix(end) { text.removeLast(end.count) }

        let jsonStr = text.trimmingCharacters(in: .whitespacesAndNewlines)

        guard
            let data = jsonStr.data(using: .utf8),
            let toolCall = parseToolCall(from: data)
        else { return nil }

        // If tool schemas are provided, only accept calls to declared tools.
        if let tools, !tools.isEmpty {
            var isDeclaredTool = false
            for tool in tools {
                let functionSpec = tool["function"] as? [String: any Sendable]
                if functionSpec?["name"] as? String == toolCall.function.name {
                    isDeclaredTool = true
                    break
                }
            }

            guard isDeclaredTool else {
                return nil
            }
        }

        return toolCall
    }

    private func parseToolCall(from data: Data) -> ToolCall? {
        guard var jsonObject = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            return nil
        }

        var id = jsonObject["id"] as? String
        if let functionObject = jsonObject["function"] as? [String: Any] {
            id = id ?? functionObject["id"] as? String
            jsonObject = functionObject
        }

        if let stringifiedArguments = jsonObject["arguments"] as? String {
            guard
                let argumentsData = stringifiedArguments.data(using: .utf8),
                let argumentsObject = try? JSONSerialization.jsonObject(with: argumentsData)
                    as? [String: Any]
            else { return nil }
            jsonObject["arguments"] = argumentsObject
        }

        guard
            let normalizedData = try? JSONSerialization.data(withJSONObject: jsonObject),
            let function = try? JSONDecoder().decode(ToolCall.Function.self, from: normalizedData)
        else { return nil }

        return ToolCall(function: function, id: id)
    }
}
