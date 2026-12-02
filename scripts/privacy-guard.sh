#!/bin/zsh
set -euo pipefail

if ! command -v rg >/dev/null 2>&1; then
  print -u2 "Privacy guard: ripgrep (rg) is required"
  exit 1
fi

# Exit 1 means no matches. Every other failure means the scan was incomplete,
# even if a later positive marker check could otherwise pass.
checked_rg() {
  local scan_exit
  if rg "$@"; then
    return 0
  else
    scan_exit=$?
  fi
  if (( scan_exit == 1 )); then return 1; fi
  print -u2 "Privacy guard: ripgrep scan failed (exit $scan_exit)"
  exit "$scan_exit"
}

repo_root="${SRCROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
if [[ "${1:-}" == "--publication" ]]; then
  exec python3 "$repo_root/scripts/publication-inventory.py" --check-public
fi
app_sources=(
  "$repo_root/LLMini"
  "$repo_root/LLMiniGitSandboxHelper"
  "$repo_root/LLMiniUpdateHelper"
  "$repo_root/Packages/LocalTokenizers/Sources"
)

forbidden_api_pattern='\b(URLSession|URLRequest|NSURLSession|NWConnection|NWBrowser|WKWebView|WebSocket|SFSafariViewController)\b|import[[:space:]]+(Network|CloudKit)'
if matches=$(checked_rg -n --glob '*.swift' "$forbidden_api_pattern" "${app_sources[@]}"); then
  :
else
  scan_exit=$?
  if (( scan_exit != 1 )); then exit "$scan_exit"; fi
fi
filtered_matches=""
for match in "${(@f)matches}"; do
  if [[ -n "$match" && "$match" != "$repo_root/LLMini/Services/AppUpdateNetwork.swift:"* ]]; then
    filtered_matches+="$match"$'\n'
  fi
done
matches="$filtered_matches"
if [[ -n "$matches" ]]; then
  print -u2 "Privacy guard: network-capable application API found:"
  print -u2 "$matches"
  exit 1
fi

# Only this exact small release client may use the two Foundation HTTP APIs.
if checked_rg -q '\b(NSURLSession|NWConnection|NWBrowser|WKWebView|WebSocket|SFSafariViewController)\b|import[[:space:]]+(Network|CloudKit)' "$repo_root/LLMini/Services/AppUpdateNetwork.swift"; then
  print -u2 "Privacy guard: unexpected updater networking API"
  exit 1
fi
for entitlements in \
  "$repo_root/LLMini/LLMini.entitlements" \
  "$repo_root/LLMini/LLMini-AdHoc.entitlements" \
  "$repo_root/LLMiniGitSandboxHelper/LLMiniGitSandboxHelper.entitlements" \
  "$repo_root/LLMiniUpdateHelper/LLMiniUpdateHelper.entitlements"
do
  if checked_rg -q 'com\.apple\.security\.network\.(client|server)' "$entitlements"; then
    print -u2 "Privacy guard: network entitlement found in $entitlements"
    exit 1
  fi
  # The App Sandbox is deliberately off: `xcrun` refuses to run inside one and
  # children inherit it, so a sandboxed build could never build the project or
  # run its tests. The guard now asserts the opposite — that nothing quietly
  # re-enables it and breaks the agent's own toolchain again.
  if ! entitlement_values=$(plutil -p "$entitlements"); then
    print -u2 "Privacy guard: cannot parse $entitlements"
    exit 1
  fi
  if checked_rg -q '"com\.apple\.security\.app-sandbox" => true' <<< "$entitlement_values"; then
    print -u2 "Privacy guard: App Sandbox is enabled in $entitlements; xcrun cannot run inside it"
    exit 1
  fi
done

if ! checked_rg -q 'isStoredInMemoryOnly:[[:space:]]*true' "$repo_root/LLMini/Models/Store.swift"; then
  print -u2 "Privacy guard: temporary chat store is not explicitly memory-only"
  exit 1
fi

if ! checked_rg -q '"LocalChats"' "$repo_root/LLMini/Models/Store.swift"; then
  print -u2 "Privacy guard: explicit local-only chat store is missing"
  exit 1
fi

if ! checked_rg -q 'cloudKitDatabase:[[:space:]]*\.none' "$repo_root/LLMini/Models/Store.swift"; then
  print -u2 "Privacy guard: SwiftData CloudKit integration is not explicitly disabled"
  exit 1
fi

if checked_rg -q 'swift-transformers|swift-huggingface|productName = (Hub|HuggingFace|MLXHuggingFace);' \
  "$repo_root/LLMini.xcodeproj/project.pbxproj" \
  "$repo_root/project.yml" \
  "$repo_root/LLMini.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved"
then
  print -u2 "Privacy guard: network-capable Hugging Face package integration is linked"
  exit 1
fi
