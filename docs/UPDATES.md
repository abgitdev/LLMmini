# Updates

**Settings → General → Updates → Check for updates automatically** is on by
default: once a day LLMmini asks GitHub whether a newer release exists, and it
sends no chats or personal data. **Check now** checks at once. When a newer
build exists, a banner says **Build N is available**, with **What’s new** and
**Update**. If tasks are running, LLMmini asks **Pause running tasks and
update?**; they pause safely and can be resumed after the update.

**What’s new** uses the first 8,000 characters of the GitHub release
description. In LLMmini 1.1.0 the selectable text preserves paragraphs and
list items. Links appear as text. The separate `update.json` record identifies
the build, ZIP file and expected ZIP size.

The check is the app's only network request of its own. It asks GitHub for the
latest release of `abgitdev/LLMmini`, with `LLMmini/<build number>` as its user
agent, and keeps no cookies, credentials or cache; update files are downloaded
only from this repository's Releases. Every build of LLMmini runs a privacy
check (`scripts/privacy-guard.sh`) that fails the build if networking APIs
appear anywhere else in the app's own sources.

Before it replaces the app, LLMmini checks the download's Ed25519 signature
against the key built into the app, the same bundle identifier, a higher build
without a version downgrade, the same helper set and strictly valid code
signatures. Then it restarts; if the new version does not start, the previous one
is put back. The previous version stays beside the app as a hidden
`.LLMmini-update-…` folder until the next update; uninstalling removes it too.
Because LLMmini is ad-hoc signed, macOS can ask again for permissions such as
Accessibility or Screen & System Audio Recording after an update.
