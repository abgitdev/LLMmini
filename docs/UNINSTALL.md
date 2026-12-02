# Uninstall LLMmini

Open **Settings → Privacy** and click **Uninstall LLMmini…**. The sheet lists what will be removed, with sizes: chats, memory and personas; skills; settings; MCP servers and their secrets; the Python engine; diagnostics and caches; the app itself, including the previous version kept after an update. **Other LLMmini builds** (developer and test builds on this Mac) is a checkbox, shown when such a build left data and ticked by default; a build that is open stays, with its settings, and so do the MCP servers and secrets every build shares while another build keeps its data. Two more items are off by default: **Models** (each model folder LLMmini lists in the folders you added goes to the Trash whole, with everything in it; models on an external disk go to that disk's Trash) and **Build files in your projects** (`.llmini-build`, `.llmini-command-logs`, leftover `.llmini-write-…` and `.llmini-rejected-…` temporary files and LLMmini's lines in `.git/info/exclude`). If another copy of the same LLMmini is open, the sheet asks you to quit it first.

Click **Uninstall**. LLMmini stops running work and quits; if it cannot quit, nothing is removed. A small helper inside the app then moves the data and `LLMmini.app` to the Trash, deletes caches, the prompt cache, diagnostics logs, temporary files, the settings and the Keychain secrets (these cannot be restored from the Trash), and unregisters the app from Launch Services. Empty the Trash to free the space. If an item cannot be moved — a disk that is not connected or has no Trash, a file in use, a folder that needs an administrator — it stays where it is.

The helper has no Dock icon. Its final notice stays above other windows, on every Space, until you click **Done**: **LLMmini is removed**, with the size to free by emptying the Trash and **Open Privacy & Security**, or **LLMmini is removed, except N items**, naming each item that stayed and why, with **Show in Finder**. If nothing could be removed, it says **LLMmini was not removed** and why. Closing the notice also removes the helper's own caches and settings.

**What stays:** your project folders and the files models made in them, including `.llmini/local/progress.md`, `.llmini/instructions.md` and `.llmini/mcp.json`; a skills folder you chose in Settings (only LLMmini's own staging folders in it are removed); files you saved or exported; shared tool caches (uv, npm, SwiftPM, Xcode); macOS's unified log; a Dock item you pinned; and privacy permissions. Remove the permissions in **System Settings → Privacy & Security**: **Accessibility**, **Screen & System Audio Recording**, **Microphone**, **Speech Recognition**, **Files & Folders**, **Full Disk Access** and **Automation**.

## Removing LLMmini by hand

If LLMmini cannot open, quit it and remove the locations in the table below by hand: drag `LLMmini.app` and the folder `~/Library/Application Support/io.github.abgitdev.llmmini` to the Trash, then remove the settings with the command below. `defaults delete` alone is not enough: for a settings domain with a very long key name, such as the window positions SwiftUI saves, it reports success and changes nothing, so the command also removes the settings files themselves. It needs Python 3, touches only regular files you own, and never follows a symbolic link.

```sh
python3 - <<'PY'
import os
import re
import stat
import subprocess

domain = "io.github.abgitdev.llmmini"
# Clears the copy macOS keeps in memory when it can; the files go below.
subprocess.run(["/usr/bin/defaults", "delete", domain], check=False,
               stderr=subprocess.DEVNULL)
preferences = os.path.expanduser("~/Library/Preferences")
host = r"([0-9A-Fa-f]{8}(-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}|[0-9A-Fa-f]{12})"
files = [domain + ".plist"]
try:
    files += ["ByHost/" + name for name in os.listdir(preferences + "/ByHost")
              if re.fullmatch(re.escape(domain) + r"\." + host + r"\.plist", name)]
except OSError:
    pass
for relative in files:
    fd = os.open(preferences, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        parts = relative.split("/")
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                            dir_fd=fd)
            os.close(fd)
            fd = child
        info = os.stat(parts[-1], dir_fd=fd, follow_symlinks=False)
        if stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid():
            os.unlink(parts[-1], dir_fd=fd)
            print("Removed", relative)
    except OSError:
        pass  # Absent files or symlinked folders are left alone.
    finally:
        os.close(fd)
PY
```

The command targets the release identifier only. A development build keeps its settings under `io.github.abgitdev.llmmini.dev`; put that value in `domain` to remove them.

When no other LLMmini build is on this Mac, also move `~/Library/Application Support/LLMmini` (the MCP server list) to the Trash and delete the MCP secrets in Keychain Access: the entries of the service `io.github.abgitdev.llmmini.mcp.environment`.

Its two helpers live inside `Contents/MacOS`; no helper is installed in `/Library/PrivilegedHelperTools`. There are no app-installed LaunchAgents, LaunchDaemons, login items or app-group containers. Scheduled tasks run while LLMmini is open.

## Where LLMmini keeps data

This inventory comes from the source, not a scan of a user's Mac. `~` means your home folder, `B` means `io.github.abgitdev.llmmini` (`io.github.abgitdev.llmmini.dev` for Debug and optimized test hosts), `S` means `~/Library/Application Support/B`, `T` means macOS's per-user temporary directory (`getconf DARWIN_USER_TEMP_DIR`), and `C` means its per-user cache directory (`getconf DARWIN_USER_CACHE_DIR`), both usually beneath `/var/folders`. Atomic writes can leave temporary siblings after a crash.

| Path pattern | Contents and creation time | Can contain user content? |
| --- | --- | --- |
| `S/Chats.store`, `-wal`, `-shm`, possible SQLite `-journal`, SwiftData support files such as `.Chats.store_SUPPORT/` | Created when local storage opens. Chats, messages, attachment references, project bookmarks, run state, queued turns, schedules and file checkpoint bytes. `Chats.store.erase-pending` is an empty marker written before erasure until cleanup succeeds. | Yes, including previous project file contents; the erasure marker holds no content. |
| `~/Library/Preferences/B.plist` (CFPreferences domain `B`) | Settings/first-run state, model-folder paths and security-scoped bookmarks, per-model choices, workspace consent and update state, written as settings change. macOS may also keep per-host preference files. | Yes: paths, bookmarks and user settings. |
| `S/Knowledge/Knowledge.sqlite`, `-wal`, `-shm` | Created for knowledge indexing; extracted chunks, search index and embeddings from selected sources. | Yes. |
| `S/PromptCache/CHAT-UUID/cache.safetensors`, `.pending-UUID.safetensors` | Native MLX Agent prefix snapshots when captured, including transcript and identity metadata; bounded retention/eviction. Development bundles use their own namespace. | Yes; treat prompt/KV caches as private chat data. |
| `S/ChatImages/CHAT-UUID/SHA256/NAME` | An image attached to a sent or queued message, copied when the message is accepted. It stays until its chat is deleted, a temporary chat is discarded or all chats are erased. | Yes. |
| `S/Attachments/UUID/` | Dropped or pasted images of a draft and private copies of a task's attached media; removed after seven idle days, and for a task when it ends or is superseded. | Yes. |
| `S/Personas/personas-v1.json`, `.personas-UUID.tmp` | Custom persona instructions saved by the persona editor; root may be created when the library opens. | Yes. |
| `S/Skills/`, including skill folders, resources, `state.json`, `.install-UUID/` | Installed/created skills and library state. The library can be moved to a user-selected location. | Yes. |
| `S/SkillLibraryLocation/{selection,move,preserved}.json` | Skill-folder selection/bookmarks and move/recovery receipts when relocating a library. Move staging `.library-move-UUID/` and retained `.moved-UUID-INODE` copies can also exist at the selected library/source locations. | Yes: paths, bookmarks, copied skill resources. |
| `S/engines/{mlx,mlx-versions/,mlx-selection.json,adapters/}` | Optional consented Python runtime installation, version receipts, adapter `versions/`, `active.json` and `environment/`. Installation markers `.llmmini-installation.json` support recovery. | Paths/configuration and executable packages; third-party tools may create their own data. |
| `~/Library/Application Support/LLMmini/MCP/servers.json`, `servers.json.lock` | App-level MCP server configuration, shared by every LLMmini build. | Server commands, launch paths, arguments, environment variable names and permissions. |
| Keychain service `io.github.abgitdev.llmmini.mcp.environment` | App-level MCP environment values. Remove server entries in Settings or delete the service's entries in Keychain Access. | Yes, potentially secrets. |
| `S/terminal-processes.json` | Crash-recovery journal while owned commands/children are active; removed when empty. | Chat/run identifiers and process identities, not transcripts. |
| `S/Diagnostics/Generation/RUN-UUID.json` | Generation timing/token/cache metrics written at run completion. | Identifiers/metrics; no prompt or response text in this format. |
| `S/Diagnostics/Passes/CHAT-UUID/RUN-UUID.jsonl` | Per-pass agent log, on by default; the newest 200 runs are kept. | Digests and identifiers, not full transcripts. |
| `S/Diagnostics/ContextEvidence/` | Context evidence archive per run. | Possibly excerpts of the context; treat as private. |
| `S/LifecycleJournal/events.jsonl` | Only when local lifecycle logging is enabled; bounded event history. Disabling erases the file. | Event times and erasure status; no chat text. |
| `~/Library/Caches/B/`, `~/Library/HTTPStorages/B/`, `~/Library/WebKit/B/`, `~/Library/Cookies/B.binarycookies`, `~/Library/Saved Application State/B.savedState/` | Possible system/framework or older-build caches, network state and window restoration. The app attempts narrow cleanup at launch and shutdown. | Potentially, especially old caches/restoration data. |
| `C/B/com.apple.metal`, `C/B/com.apple.metalfe`, `C/B/com.apple.gpuarchiver` | Shader cache the Metal framework writes for the MLX and llama.cpp kernels; often more than 100 MB. | No. |
| `~/Library/Logs/DiagnosticReports/LLMmini*`, helper-named reports, also in `Retired/`; macOS unified log (view in Console) | macOS may create crash/resource reports and retain `Logger` events during use. The uninstaller moves the reports to the Trash; the unified log is system-managed and stays. | Diagnostics can contain paths and process details. |
| `T/LLMmini-shell/snapshot-PID-UUID.sh` | Environment/functions captured for shell commands; cleaned on shutdown and stale-snapshot sweep. | Yes, shell environment may include secrets. |
| `T/LLMmini-scratch/scratch-PID-RUN-UUID/` | Temporary files of commands that run without asking in "Work freely in the project folder" mode: one owner-only folder per run, removed when the run ends and, for a process that is gone, at the next launch. Beside it, `profile-PID-UUID` holds one digit (which confinement such a command ran under) while the command runs. | Yes: whatever such a command wrote there. |
| `T/LLMmini-command-logs/UUID.log`, `T/llmmini-launch-UUID.log`, `T/llmmini-verify-UUID.log` | Bounded terminal output, launched-program output, or the output of an app LLMmini starts to check that it opens, when those tools run. | Yes. |
| `T/LLMini-MCP-working/CHAT-UUID/` | Working folder of MCP servers in chats without a project. Only the uninstaller removes it, to the Trash; servers may write their own files there. | Possibly: whatever a server wrote. |
| `T/LLMini-MCP-test/UUID/` | Working folder of a server during **Test connection**; removed when the test ends. | Possibly: whatever a server wrote. |
| `T/LLMini-MCP-executable-UUID/`, `T/LLMini-runtime-model-UUID/` | Temporary pinned project MCP executable or adapted model metadata/links during use; normally removed with their lease. `T/llmini-unavailable-UUID.store` is only a failed-store placeholder URL, not an intentional disk store. | Executable/metadata paths; linked weights remain in the model folder. |
| `T/LLMmini-uninstall-UUID/plan.json`; the update helper's own `B.update-helper` caches, saved state and preferences | The uninstall plan, removed when the helper has read and carried it out, and what macOS keeps for the helper while its notice is open; closing the notice removes them. | Paths of the items to remove. |
| Beside the installed app: `.LLMmini-update-UUID/` | After every successful update the previous version stays here as a hidden copy, `LLMmini.app` inside it (a full app); older copies are removed at the next update. Also the update archive, `.llmmini-installation.json`, `transaction.json`, `ready.json`, `ack.json` and atomic record siblings during a signed update/recovery. | Installation paths/process identities; no chat database copied here. |
| Selected workspace: `.llmini/local/progress.md`, `.llmini/mcp.json`, `.llmini-build/`, `.llmini-command-logs/UUID.log`, a `.gitignore` inside `.llmini/local/`, `.llmini-build/` and `.llmini-command-logs/`, added lines in `.git/info/exclude`, `.llmini-write-UUID.tmp`, `.llmini-rejected-UUID.tmp` | Opted-in Progress/Notes, explicit MCP configuration creation, build/test results, command feedback and transient atomic writes. Git ignores the three app folders and the temporary files (not `.llmini/mcp.json` or `.llmini/instructions.md`); the project's own `.gitignore` and `AGENTS.md` are not written (a Progress block an older build left in `AGENTS.md` is still read). Checkpoints themselves are in `Chats.store`. | Yes: project source, progress, tool output and build products. |
| User-selected export/save/exam locations, including `LLMmini-exam-UUID/` | Saved code and exam workspaces/results (`states.json`, `messages.json`, evaluation/receipt files, skill snapshots). Approved commands, MCP servers and launched programs can write additional files as your user. | Yes. |

Model folders are chosen by you; the uninstaller moves the models LLMmini lists in them to the Trash only when **Models** is ticked. LLMmini does not install model weights into a default model cache; the optional `uv`/Python tooling can maintain shared download/interpreter caches outside `S` according to its own configuration. Leave those shared caches and tools in place. `S/ModelProfiles/` is an optional **read-only override lookup** in this source, not an app-created profile cache. Session memory is otherwise held in RAM; project Progress/Notes in `.llmini/local/progress.md` persist.
