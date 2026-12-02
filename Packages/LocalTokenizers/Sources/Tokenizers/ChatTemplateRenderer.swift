import Foundation
import CoreFoundation
import Jinja

/// Renders a model's own chat template from its source text, with the same
/// Jinja engine and options as `applyChatTemplate`. GGUF packages carry their
/// template inside the weights file; rendering it here gives them the model's
/// native tool format, preserving the model's published protocol.
public enum ChatTemplateRenderer {
    /// Foundation JSON uses NSNull; Swift callers can also supply boxed
    /// optionals. Convert recursively before Jinja's generic initializer,
    /// retaining actual nulls for `is none`, defaults, unions and `tojson`.
    public static func value(any value: Any?) throws -> Jinja.Value {
        guard let value else { return .null }
        if value is NSNull { return .null }
        if let optional = value as? any OptionalTemplateValue {
            return try self.value(any: optional.templateValue)
        }
        if let array = value as? [Any?] {
            return .array(try array.map { try self.value(any: $0) })
        }
        if let dictionary = value as? [String: Any?] {
            var fields = OrderedDictionary<String, Jinja.Value>()
            for key in dictionary.keys.sorted() {
                fields[key] = try self.value(any: dictionary[key]!)
            }
            return .object(fields)
        }
        // NSNumber's boolean also casts to Int, which Jinja checks first.
        if let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() {
            return .boolean(number.boolValue)
        }
        if let number = value as? NSNumber, !number.doubleValue.isFinite {
            throw JinjaError.runtime("Non-finite number cannot be represented in template JSON")
        }
        return try Value(any: value)
    }

    /// The key under which a tool call's `function` lists its argument names
    /// in the order the model wrote them.
    public static let argumentOrderKey = "argumentOrder"

    /// A chat message. Exactly like `value(any:)`, except that the arguments
    /// of a tool call whose `function` carries `argumentOrderKey` keep that
    /// order; the key itself never reaches the template. A call without it,
    /// and every other object, keeps alphabetical keys.
    public static func message(any message: Any?) throws -> Jinja.Value {
        guard let message = message as? [String: Any?],
              let calls = (message["tool_calls"] ?? nil) as? [Any?]
        else { return try value(any: message) }
        var fields = OrderedDictionary<String, Jinja.Value>()
        for key in message.keys.sorted() {
            fields[key] = key == "tool_calls"
                ? .array(try calls.map(toolCall)) : try value(any: message[key]!)
        }
        return .object(fields)
    }

    private static func toolCall(_ call: Any?) throws -> Jinja.Value {
        guard let call = call as? [String: Any?],
              let function = (call["function"] ?? nil) as? [String: Any?],
              function[argumentOrderKey] != nil
        else { return try value(any: call) }
        var functionFields = OrderedDictionary<String, Jinja.Value>()
        for key in function.keys.sorted() where key != argumentOrderKey {
            if key == "arguments", let arguments = function[key]! as? [String: Any?] {
                let order = (function[argumentOrderKey] ?? nil) as? [String] ?? []
                var ordered = OrderedDictionary<String, Jinja.Value>()
                for name in order where ordered[name] == nil {
                    if let argument = arguments[name] { ordered[name] = try value(any: argument) }
                }
                // A name the list does not mention keeps its alphabetical place after it.
                for name in arguments.keys.sorted() where ordered[name] == nil {
                    ordered[name] = try value(any: arguments[name]!)
                }
                functionFields[key] = .object(ordered)
            } else {
                functionFields[key] = try value(any: function[key]!)
            }
        }
        var fields = OrderedDictionary<String, Jinja.Value>()
        for key in call.keys.sorted() {
            fields[key] = key == "function" ? .object(functionFields) : try value(any: call[key]!)
        }
        return .object(fields)
    }

    public static func render(template: String, context: [String: Any]) throws -> String {
        let compiled = try Template(template, with: .init(lstripBlocks: true, trimBlocks: true))
        var values: [String: Jinja.Value] = [:]
        for (key, value) in context {
            if key == "messages", let messages = value as? [Any?] {
                values[key] = .array(try messages.map { try message(any: $0) })
            } else {
                values[key] = try self.value(any: value)
            }
        }
        ToolSchemaRendering.install(in: &values)
        return try compiled.render(values)
    }
}

private protocol OptionalTemplateValue {
    var templateValue: Any? { get }
}

extension Optional: OptionalTemplateValue {
    fileprivate var templateValue: Any? { map { $0 as Any } }
}
