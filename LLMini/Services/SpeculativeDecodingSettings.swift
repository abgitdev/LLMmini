import Foundation
import SwiftUI

/// Optional acceleration; disabled by default.
enum AppSettings {
    static let speculativeDecodingKey = "speculativeDecoding"

    /// Load the recognized native head format independently of generation's
    /// opt-in setting; admission already accounts for these package weights.
    static func loadsNativeMTPHead(architecture: String?) -> Bool {
        ["qwen3_5", "qwen3_5_text", "qwen3_5_moe"].contains(architecture ?? "")
    }
    static var speculativeDecoding: Bool {
        UserDefaults.standard.object(forKey: speculativeDecodingKey) as? Bool ?? false
    }
}

struct SpeculativeDecodingSettingsSection: View {
    @AppStorage(AppSettings.speculativeDecodingKey) private var enabled = false

    var body: some View {
        LLMiniSheetSection(title: String(localized: "Generation")) {
            Toggle("Speculative decoding", isOn: $enabled)
                .toggleStyle(LLMiniToggleStyle())
                .accessibilityIdentifier("settings.speculativeDecoding")
            Text("Speeds up supported models using trained MTP heads or matching text. Text may differ slightly from normal decoding because numbers are rounded. Works with native MLX, and with GGUF models that include a trained MTP head (loaded with this setting on).")
                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}
