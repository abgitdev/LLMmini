#!/usr/bin/env python3
"""Every storage location in the sources must be known to the uninstaller.

Looks at each use of a storage API (Application Support, Caches, Library,
the temporary folder, the Keychain, a defaults suite) and at the string
literals right after it. A literal that names a file or folder must appear in
`LLMini/Services/AppUninstall.swift` (the uninstaller's one table), or be listed
below as not a storage name. A new feature cannot add a folder the uninstaller
forgets.
"""
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "LLMini" / "Services" / "AppUninstall.swift"
SOURCES = ["LLMini", "LLMiniGitSandboxHelper", "LLMiniUpdateHelper"]
SKIP = {"AppUninstall.swift", "UninstallRemover.swift", "UninstallNotice.swift"}
API = re.compile(r"applicationSupportDirectory|cachesDirectory|libraryDirectory|temporaryDirectory|NSTemporaryDirectory"
                 r"|SecItemAdd|UserDefaults\(suiteName|DARWIN_USER_(?:TEMP|CACHE)_DIR")
LITERAL = re.compile(r'"((?:[^"\\]|\\.)*)"')
WINDOW = 8

# Literals near a storage API that do not name a stored file or folder.
NOT_STORAGE = {
    # Environment variable names and values passed to child processes.
    "PATH", "TMPDIR", "HOME", "LANG", "LC_ALL", "C", "/usr/bin:/bin", "/tmp",
    # Keychain attribute values and errors, not locations.
    "io.github.abgitdev.llmmini.mcp.environment",
    # Rooted at a folder the user chose, or stays by design (project memory).
    "LLMmini-exam-",
    # Lease or file names inside a folder the table names as a whole.
    "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
    "chat_template.jinja", "chat_template.json", "preprocessor_config.json", "processor_config.json",
    "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt", "tokenizer.model",
    "log", "en_US.UTF-8",
    # A placeholder URL for an in-memory store: nothing is written there.
    "llmini-unavailable-",
}
ENVIRONMENT_NAME = re.compile(r"^[A-Z_][A-Z0-9_]*$")
NAME = re.compile(r"^[A-Za-z0-9._-]{3,}$")


def names(literal):
    for part in literal.split("/"):
        part = part.split("\\(")[0]
        if NAME.match(part) and re.search(r"[A-Za-z]", part):
            yield part


def unknown(sources, table_text):
    found = []
    for path in sources:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for index, line in enumerate(lines):
            if not API.search(line) or line.lstrip().startswith("//"):
                continue
            # Names after a known one in the same chain are inside that known folder.
            inside_known = False
            for near in lines[index:index + WINDOW]:
                if near.lstrip().startswith("//"):
                    continue
                for literal in LITERAL.findall(near):
                    if literal in NOT_STORAGE or literal.startswith("/") or ENVIRONMENT_NAME.match(literal):
                        continue
                    for name in names(literal):
                        if name in NOT_STORAGE or name in table_text:
                            inside_known = inside_known or name in table_text
                            continue
                        if not inside_known:
                            found.append(f"{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path.name}:{index + 1}: {name}")
    return found


def source_files(root):
    for folder in SOURCES:
        for path in sorted((root / folder).rglob("*.swift")):
            if path.name not in SKIP:
                yield path


def self_test():
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "New.swift"
        source.write_text('let url = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]\n'
                          '    .appendingPathComponent("BrandNewFolder")\n', encoding="utf-8")
        assert unknown([source], 'static let support = ["Chats.store"]'), "a new folder must fail the check"
        assert not unknown([source], 'static let support = ["BrandNewFolder"]'), "a known folder must pass"


def main():
    self_test()
    problems = unknown(source_files(ROOT), TABLE.read_text(encoding="utf-8"))
    for problem in problems:
        print("not in the uninstaller's table:", problem)
    if problems:
        sys.exit(1)
    print("uninstall inventory: every storage location is known")


if __name__ == "__main__":
    main()
