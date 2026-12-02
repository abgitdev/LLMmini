// Every Agent run sees all of its tools at once. Legacy tool-group records
// remain decodable for compatibility with saved conversations.
import Foundation

enum AgentToolExposureError: Error, Equatable, Sendable {
    /// A run frozen with tool groups cannot resume: those tools no longer exist.
    case legacyToolGroups
}

extension AgentToolExposureError: LocalizedError {
    var errorDescription: String? {
        String(localized: "This task was started by an older LLMmini that offered tools in groups, so it cannot continue. Start it again; its files and earlier results are kept.")
    }
}

/// Tool names older runs recorded. A result under them only changed which
/// tools a pass showed; it never counts as work.
enum AgentToolExposurePolicy {
    static let loaderName = "load_tools"
    static let directoryName = "list_tool_groups"
}
