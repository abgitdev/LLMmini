import Foundation

public func makeSlug(_ input: String) -> String {
    input.lowercased().replacingOccurrences(of: " ", with: "-")
}
