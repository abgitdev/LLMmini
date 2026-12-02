# Skills

A skill is a `SKILL.md` document of reusable instructions for Agent and Computer
tasks. Skills provide instructions, not extra tools or permissions.

LLMmini ships six built-in language guides, enabled by default: **Modern Swift &
SwiftUI**, **Python**, **TypeScript / JavaScript**, **Go**, **Rust** and
**C++**. Agent tasks list the guides for the languages found in the project
first. Turn a guide off with its switch in **Settings → Skills**, or delete it
with its trash button; a deleted guide is not installed again, also not by an
update. No other skill ships with the app.

Add your own skills in **Settings → Skills** with **Add skill** (**Install
SKILL.md…**, **Install Folder…** or **Create with LLMmini…**) or by dropping a
`SKILL.md` or skill folder there, then name the skill in an Agent or Computer
task. **Change…** moves the skills folder to a place you choose. A project can
also bring its own skills in `.agents/skills` or `skills`.

New tasks send the model a short name-and-description index of the enabled
skills, limited to 512 tokens of the loaded model's tokenizer (less with a small
context). An enabled skill left out of the index can still be requested by its
exact name. `read_skill` loads a skill's instructions on demand, at most 1,024
tokens per result: long documents come in pages, and a model should read every
page before following a procedure. A relative `path` reads a file inside the
skill folder. Reading or importing a script does not run it or grant command
permission. A skill document in a project may be up to 4 KiB, one installed in
the app up to 64 KiB.
