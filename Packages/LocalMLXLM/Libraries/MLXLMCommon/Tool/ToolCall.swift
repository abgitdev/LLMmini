// Copyright © 2025 Apple Inc.

import Foundation

public struct ToolCall: Hashable, Codable, Sendable {
    /// Represents the function details for a tool call
    public struct Function: Hashable, Codable, Sendable {
        /// The name of the function
        public let name: String

        /// The arguments passed to the function
        public let arguments: [String: JSONValue]

        /// Argument names in the order the model wrote them. Nil when that
        /// order is unknown (hand-built calls, runs stored before it was
        /// recorded): such a call keeps the renderer's alphabetical order.
        public let argumentOrder: [String]?

        /// The key that carries `argumentOrder` in a raw template message.
        public static let argumentOrderKey = CodingKeys.argumentOrder.stringValue

        enum CodingKeys: String, CodingKey { case name, arguments, argumentOrder }

        public init(name: String, arguments: [String: JSONValue], argumentOrder: [String]? = nil) {
            self.name = name
            self.arguments = arguments
            self.argumentOrder = argumentOrder
        }

        public init(name: String, arguments: [String: any Sendable], argumentOrder: [String]? = nil) {
            self.name = name
            self.arguments = arguments.mapValues { JSONValue.from($0) }
            self.argumentOrder = argumentOrder
        }

        /// The same call with other argument values; the names that remain
        /// keep the position the model gave them.
        public func replacingArguments(_ arguments: [String: JSONValue]) -> Function {
            Function(name: name, arguments: arguments, argumentOrder: argumentOrder)
        }

        /// The same call for a consumer that must keep alphabetical order.
        public var withoutArgumentOrder: Function {
            Function(name: name, arguments: arguments)
        }

        /// Two calls are the same call whatever order their arguments were
        /// written in; the order only decides how history is rendered.
        public static func == (lhs: Function, rhs: Function) -> Bool {
            lhs.name == rhs.name && lhs.arguments == rhs.arguments
        }

        public func hash(into hasher: inout Hasher) {
            hasher.combine(name)
            hasher.combine(arguments)
        }

        var argumentsObject: [String: any Sendable] {
            arguments.mapValues { $0.templateValue }
        }
    }

    /// The function to be called
    public let function: Function

    /// Optional id used to correlate a tool call with its tool result.
    public let id: String?

    public init(function: Function, id: String? = nil) {
        self.function = function
        self.id = id
    }
}

extension ToolCall {
    public func execute<Input, Output>(with tool: Tool<Input, Output>) async throws -> Output {
        // Check that the tool name matches the function name
        guard tool.name == function.name else {
            throw ToolError.nameMismatch(toolName: tool.name, functionName: function.name)
        }

        // Convert the JSONValue arguments dictionary to a JSON-encoded Data object
        let jsonObject = function.arguments.mapValues { $0.anyValue }
        let jsonData = try JSONSerialization.data(withJSONObject: jsonObject)

        // Decode the Input type from the JSON data
        let input = try JSONDecoder().decode(Input.self, from: jsonData)

        // Execute the tool's handler with the decoded input
        return try await tool.handler(input)
    }
}

// Define Tool-related errors
public enum ToolError: Error, LocalizedError {
    case nameMismatch(toolName: String, functionName: String)

    public var errorDescription: String? {
        switch self {
        case .nameMismatch(let toolName, let functionName):
            return "Tool name mismatch: expected '\(toolName)' but got '\(functionName)'"
        }
    }
}
