<p align="center">
  <img src="docs/images/llmmini-hero.png" width="100%" alt="LLMmini: local, private, agent harness">
</p>

<p align="center">
  <a href="https://github.com/abgitdev/LLMmini/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/abgitdev/LLMmini?label=release&labelColor=1b1b1f&color=3d7eff"></a>
  <a href="https://github.com/abgitdev/LLMmini/releases"><img alt="Downloads" src="https://img.shields.io/github/downloads/abgitdev/LLMmini/total?label=downloads&labelColor=1b1b1f&color=3d7eff"></a>
  <a href="https://github.com/abgitdev/LLMmini/actions/workflows/build.yml"><img alt="Build status" src="https://img.shields.io/github/actions/workflow/status/abgitdev/LLMmini/build.yml?branch=main&label=build&labelColor=1b1b1f"></a>
  <a href="https://github.com/abgitdev/LLMmini/actions/workflows/macos-tests.yml"><img alt="CI status" src="https://img.shields.io/github/actions/workflow/status/abgitdev/LLMmini/macos-tests.yml?branch=main&label=CI&labelColor=1b1b1f"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2ea44f?labelColor=1b1b1f"></a>
  <img alt="Free, no subscriptions" src="https://img.shields.io/badge/price-free%2C%20no%20subscriptions-2ea44f?labelColor=1b1b1f">
  <img alt="Runs locally, no cloud" src="https://img.shields.io/badge/privacy-runs%20locally%20%C2%B7%20no%20cloud-2ea44f?labelColor=1b1b1f">
</p>
<p align="center">
  <img alt="macOS 15 or newer" src="https://img.shields.io/badge/macOS-15%2B-d1d1d6?labelColor=1b1b1f">
  <img alt="Apple Silicon" src="https://img.shields.io/badge/Apple%20Silicon-arm64-d1d1d6?labelColor=1b1b1f">
  <img alt="Tested on a Mac mini M4 with 32 GB" src="https://img.shields.io/badge/tested-Mac%20mini%20M4%20%C2%B7%2032%20GB-6e7681?labelColor=1b1b1f">
  <img alt="19 interface languages" src="https://img.shields.io/badge/languages-19-8957e5?labelColor=1b1b1f">
  <img alt="5 themes" src="https://img.shields.io/badge/themes-5-8957e5?labelColor=1b1b1f">
</p>
<p align="center">
  <a href="#tested-models"><img alt="41 tested model packages" src="https://img.shields.io/badge/tested%20models-41-3d7eff?labelColor=1b1b1f"></a>
  <a href="#agent-ready"><img alt="32 packages pass the Agent task" src="https://img.shields.io/badge/Agent--ready-32-3d7eff?labelColor=1b1b1f"></a>
  <img alt="6 modes" src="https://img.shields.io/badge/modes-6-6e7681?labelColor=1b1b1f">
  <img alt="Engines: MLX and llama.cpp" src="https://img.shields.io/badge/engines-MLX%20%7C%20llama.cpp-6e7681?labelColor=1b1b1f">
  <img alt="Qwen4: MLX and GGUF" src="https://img.shields.io/badge/Qwen4-MLX%20%7C%20GGUF-3d7eff?labelColor=1b1b1f">
  <img alt="MCP over stdio" src="https://img.shields.io/badge/MCP-stdio-6e7681?labelColor=1b1b1f">
  <img alt="6 built-in skills" src="https://img.shields.io/badge/skills-6%20built--in-6e7681?labelColor=1b1b1f">
  <a href="https://www.virustotal.com/gui/file/fd05a31b26b91015ff3bada2c895688f1569cb304ccd898fe89fe8b46b37f8f9"><img alt="VirusTotal: no security vendor flagged the 1.1.0 DMG" src="https://img.shields.io/badge/VirusTotal-clean-2ea44f?labelColor=1b1b1f"></a>
</p>

<h3 align="center">Local language models on your Mac: chat, agent and computer use, in one native app.</h3>

<p align="center">
  <a href="https://github.com/abgitdev/LLMmini/releases/latest"><b>Download the DMG</b></a> · <a href="#install">Install</a> · <a href="#what-you-can-do">What you can do</a> · <a href="#tested-models">Tested models</a> · <a href="docs/BUILDING.md">Build from source</a>
</p>

<p align="center">
  <img src="docs/images/tour.gif" width="100%" alt="A short tour of LLMmini: choosing a mode, a project folder and the access level, the plan the Agent writes, and code written while you watch">
</p>

## A private app for local models

LLMmini is a Mac app for running large language models on your own computer. It
is built around one promise: **what you write, the files you open and what the
model answers stay on your Mac.**

- **The models run inside the app.** MLX models run on Apple's MLX and GGUF
  models on llama.cpp, both built into LLMmini and running in its own process.
  There is no local server to start, no other app to install and no model
  service in the cloud.
- **Nothing about you leaves the Mac.** There is no account, no sign-in and no
  analytics. The app's only network request of its own is the update check: once
  a day (you can turn it off) it asks GitHub whether a newer version exists,
  sending no chats, no model information and no personal data. Like any website
  visit, this request shows GitHub your Mac's IP address; to stop it, turn off
  **Check for updates automatically** in **Settings → General**. Every build
  runs a privacy check,
  [`scripts/privacy-guard.sh`](scripts/privacy-guard.sh), that fails if
  networking code appears anywhere else in the app's own sources or if chat
  storage could sync to iCloud. LLMmini is not sandboxed: the check covers the
  app's own code, not the programs it starts.
- **Your data lives in your Library.** Chats, memory, document indexes and
  settings are stored on this Mac. Temporary chats live only in memory and are
  gone when you quit. **Uninstall LLMmini…** removes the app and its data in one
  step.
- **Written from scratch for the Mac.** LLMmini is a native Swift and SwiftUI
  app, not a web page in a window and not a front end for another program. Its
  agent harness is its own code: planning, tool calls, approvals, file
  checkpoints, loop and no-progress checks, memory, scheduling, pausing and
  resuming.
- **Many model families, one app.** Qwen, Gemma, gpt-oss, LFM, Granite,
  Nemotron, GLM, Inkling and more: LLMmini reads the tool-call format of each of
  these families, so a model calls tools the way it was trained to. 41 model
  packages were tested; the [table](#tested-models) shows every one.
- **You decide what reaches further.** Only what you add yourself goes beyond
  the app: MCP servers you connect, the optional Python engine you install, and
  the app you allow Computer Use to control. Commands the Agent runs with
  **Full access** and the MCP servers you connect run as your user and can reach
  the network.

## Install

1. Download `LLMmini-1.0.0.dmg` from the
   [Releases page](https://github.com/abgitdev/LLMmini/releases/latest).
2. Open the downloaded file. A window shows **LLMmini** and an **Applications**
   folder: drag LLMmini onto Applications.
3. Eject the LLMmini disk image and open LLMmini from your Applications folder,
   not from the disk image, so that it can update itself later.

To check the download, run this in Terminal:

```sh
shasum -a 256 ~/Downloads/LLMmini-1.0.0.dmg
```

It should print
`d076dd42fe4348fd31524faca01f099d6e48caaf1da603051df6b619a6b7eca7`, the SHA-256
also given in the release notes.

### First launch

LLMmini is ad-hoc signed and not notarized by Apple, so macOS stops the first
launch of a downloaded copy. You do this once:

1. Open LLMmini. macOS shows **“LLMmini” Not Opened**: Apple could not verify
   that it is free of malware. Click **Done**, not **Move to Trash**.
2. Open **System Settings → Privacy & Security** and scroll down to
   **Security**. It says that LLMmini was blocked to protect your Mac. Click
   **Open Anyway**; the button stays there for about an hour after the blocked
   launch.
3. macOS asks **Open “LLMmini”?** once more: click **Open Anyway** again, then
   confirm with Touch ID or your login password.

LLMmini then opens normally. See
[Apple's instructions](https://support.apple.com/en-us/102445). A managed Mac
may not allow this exception.

LLMmini does not download models. Put MLX model folders or GGUF files on your
Mac, then add their folder with **Add folder…** in **Settings → Models**.
Microphone, speech recognition, screen recording, Accessibility and
protected-folder permissions are separate macOS permissions, requested by the
features that use them.

**Updates.** Once a day LLMmini checks for a newer version; **Settings → General
→ Updates** turns this off or checks at once. An update is verified against the
signing key built into the app before it replaces anything, and the previous
version comes back if the new one does not start. Because each build is ad-hoc
signed, macOS can ask again for **Accessibility** and **Screen & System Audio
Recording** after an update; LLMmini then shows a notice that names them, with
**Check permissions…**. Details: [Updates](docs/UPDATES.md).

### Your first model

Two packages from the [tested models](#tested-models) that pass both the Agent
and the Chat task:

- **16 GB Mac:** `gemma-4-12B-it-QAT-GGUF`, a 12B GGUF model; with 65K tokens
  of context it took about 9 GB of memory on the 32 GB test Mac.
- **32 GB Mac or more:** `Qwen3.6-35B-A3B-4bit`, a 35B mixture-of-experts MLX
  model at 4-bit that finished the Agent task in 4.2 minutes on the 32 GB test
  Mac.

Download the package yourself, for example from Hugging Face, and keep MLX
folders and GGUF files together in one folder. In **Settings → Models → Model
source folders**, click **Add folder…** and choose that folder; the models
appear in the model list.

## What you can do

Choose a model on the right of the window and a mode at the bottom left of the
composer. Six modes cover different kinds of work:

| Mode | What it is for |
|---|---|
| **Chat** | Answers questions, with documents, photos and videos attached. |
| **Agent** | Works in a project folder: reads, writes, runs commands and checks its work. |
| **Computer** | Reads and controls one app you allow. |
| **Council** | Develops an answer in three stages: Expert, Critic, Chair. |
| **Compare** | Sends one question to two models and shows the answers side by side. |
| **Documents** | Answers from the files in folders you choose and cites them. |

<p align="center">
  <img src="docs/images/mode-menu.png" width="100%" alt="The LLMmini main window with the mode menu open: Chat, Agent, Computer, Council, Compare and Documents">
</p>

### Chat

Ask anything and get the answer from a model on your Mac. Attach PDFs, Word
documents and text files; a model with vision also reads photos and videos. For
a model that thinks before it answers, choose how much it may think, from a
quick reply to long reasoning. Dictate with the microphone button or by holding
Option-Space, with speech recognised on the Mac, and have an answer read aloud
with the voices of macOS. A temporary chat is removed when LLMmini quits.

### Agent

Choose a project folder and describe a task. The agent makes a plan, reads and
edits files, runs commands in the terminal, builds and tests, and reports what
it did. You choose how much it may do:

- **Ask**: reads project files and asks before every edit and command.
- **Work freely in the project folder**: project files and confined commands run
  freely; other commands ask.
- **Full access**: no prompts for file changes or commands; commands can change
  files anywhere on this Mac.

In every mode, file tools still ask before they change Git data, hook scripts or
the instruction and skill files LLMmini loads. While the agent works:

- **The run line** above the composer shows what is happening, and **the plan**
  shows done, current and next steps.
- **The terminal panel** shows the agent's commands and gives you your own shell
  in the project.
- **Pause** keeps the task for **Resume**, also after a restart; **Stop** ends
  it. You can queue your next message while it works.
- **Restore file checkpoint…** puts a file back as it was before the run, and
  never overwrites your own later edits.
- **Hand off to another model** continues a paused task with a different model.
- **Goal mode** keeps the agent working until the expected file text or a
  reviewed build or test is verified, within the time, step and attempt limits
  you set.
- When a model repeats itself or makes no progress, LLMmini stops the run and
  keeps its progress.

<p align="center">
  <img src="docs/images/agent-run.png" width="100%" alt="An Agent run with Qwen4 in GGUF: the plan and its steps, the files the agent created and edited, and the run line above the composer. The memory panel over the window is from Activity Monitor in macOS, not from LLMmini.">
</p>

### Computer Use

Choose the app the model may control and send the task. LLMmini reads the app's
text and controls through Accessibility; with a model that also sees images, it
can add screenshots of that app. You review actions when asked and can take over
with **Pause** or **Stop**. Access to project files never grants access to an
app, and app access ends with the task. It uses the macOS permissions
**Accessibility** and **Screen & System Audio Recording**, and needs a model
with tool support.

<p align="center">
  <img src="docs/images/computer-use.png" width="100%" alt="Computer Use: the model multiplies 128 by 46 in Calculator, the one app it was allowed to control, and reports 5,888">
</p>

### Council

Three roles work on one question in turn: the **Expert** drafts an answer, the
**Critic** reviews it, and the **Chair** combines the result. Open the stages to
read each contribution. You assign each role a persona: saved instructions you
manage in **Settings → Personas**. Council only reads: a project folder can give
it context, but it never edits files.

<p align="center">
  <img src="docs/images/council.png" width="100%" alt="Council: the Expert, Critic and Chair stages completed, with the Chair's answer below">
</p>

### Compare

Choose models A and B above the conversation and send one question to both. The
answers appear side by side; the models answer one after another, and each keeps
its own answer settings. A simple way to choose the right model for your work.

<p align="center">
  <img src="docs/images/compare.png" width="100%" alt="Compare: one question answered by two local models side by side">
</p>

### Documents

Choose a folder and ask about its files: plain text, PDFs and Word documents.
LLMmini indexes them on this Mac, answers from the passages it finds and cites
its sources, so you can open them and check. It never edits the files. Search
works without anything extra; an optional E5 encoder that is already on your Mac
adds search by meaning.

### Scheduled tasks

Run a task later or again and again: once, every hour, every day, every weekday
or every week. Open **Schedule…** from the composer's **+** menu, choose the
time, the mode and the chat, in this chat or a new chat each time, and whether a
missed run is skipped or runs when LLMmini next opens. In a project chat you can
also ask the agent, for example “At 17:00 write a code report to
reports/today.md”; scheduling always asks for your approval. Tasks run while
LLMmini is open.

### MCP servers

Give models more tools through MCP servers that run on your Mac. Add your own
in **Settings → MCP**, or pick one under **Ready to connect**: **Blender**,
**DaVinci Resolve Studio**, **Files** and **Memory** appear when the program
they need is on the Mac. Turn a server on per chat. A server asks before it
starts and before its tools run, unless you choose **Allow in this chat** or
**Always allow**; its secrets are kept in the Keychain. Details, with the
Blender and DaVinci Resolve set-up: [MCP servers](docs/MCP.md).

### Skills

A skill is a `SKILL.md` document of reusable instructions for Agent and Computer
tasks. Six language guides come built in, **Modern Swift & SwiftUI**,
**Python**, **TypeScript / JavaScript**, **Go**, **Rust** and **C++**; Agent
tasks list the guides for the languages in your project first. Add your own in
**Settings → Skills**, or let the loaded model draft one with **Create with
LLMmini…**. Details: [Skills](docs/SKILLS.md).

### Memory and personas

- **Session memory** holds instructions and personal notes for this app session
  and forgets them when LLMmini quits.
- **Memory facts** are things the agent asks to remember: kept for the session,
  or stored on this Mac until you delete them.
- **Project progress**: an Agent run can save its progress in the project, where
  it survives new chats and restarts.
- **Review memory after answers** (off by default) adds a memory pass after
  Agent answers; it may take minutes.
- **Personas** are reusable roles, such as the Council's Expert, Critic and
  Chair; duplicate a built-in one or write your own.

### Models, runtime details and context

- **Model list.** LLMmini lists the models in the folders you add, with their
  format and size, and marks a model whose weights alone do not fit this Mac's
  memory. Weights unload after 2 minutes of inactivity, and 15 minutes after an
  Agent answer, to give the memory back.
- **Runtime details** in the toolbar shows how much context is used, the Mac's
  memory use and the measured speed; **Context** breaks down what the model sees
  for the next answer.
- **Settings → Setup** checks what the Mac has: Apple silicon, a models folder,
  Xcode or the Command Line Tools for the agent's builds, and the optional
  Python engine.
- **Model evaluations** runs a personal exam of nine tasks with the loaded model
  and sums up the results per model and task.
- **Settings → Models → Speculative decoding** can speed up packages that carry
  a trained MTP head, Qwen4 in GGUF among them. It is off by default.

<p align="center">
  <img src="docs/images/speculative-decoding.png" width="560" alt="Settings, Models: the Speculative decoding switch, turned on">
</p>

[Model engines and speed options](docs/ENGINES.md) explains the engines,
speculative decoding and the optional Python MLX engine.

### Your chats

The archive keeps chats until you erase them; **Erase All Chats…** in
**Settings → Privacy** removes every chat. **Uninstall LLMmini…** in the same
place removes the app and its data and lists everything first, with sizes:
[Uninstall](docs/UNINSTALL.md).

## 19 languages, five themes and a built-in introduction

LLMmini speaks your language. Its interface and its introduction are translated
into 19 languages:

> English · Русский · Deutsch · Español · Français · Italiano ·
> Português (Brasil) · Nederlands · Polski · Українська · Türkçe · 简体中文 ·
> 繁體中文 · 日本語 · 한국어 · हिन्दी · Bahasa Indonesia · Tiếng Việt · ไทย

It follows the language of macOS, or the one you choose in **Settings → General
→ Language**.

**Settings → General → App theme** offers five themes: **System appearance**,
**Light appearance**, **Dark appearance**, and two dark themes with a picture of
soft light waves behind the workspace, **Glow on the right** and **Glow on the
left**, whose strength **Wallpaper visibility** sets. Next to it, **Eye
animation** chooses how the eye that shows what a run is doing moves:
**Lively**, **Calm** (colour and an occasional blink) or **Off** (a still mark);
Reduce Motion in macOS keeps it calm.

<p align="center">
  <img src="docs/images/theme-dark.png" width="49%" alt="Dark appearance">
  <img src="docs/images/theme-light.png" width="49%" alt="Light appearance">
</p>
<p align="center">
  <img src="docs/images/theme-glow-right.png" width="49%" alt="Glow on the right">
  <img src="docs/images/theme-glow-left.png" width="49%" alt="Glow on the left">
</p>

On a new installation, an introduction opens by itself and walks you through the
app in eleven short pages: choosing a mode, following an Agent run, Computer Use,
skills and MCP, Council, Compare, Documents, scheduled tasks, this Mac's memory,
runtime details and context, and where your chats stay. **Settings → General →
Show introduction again** opens it later.

<p align="center">
  <img src="docs/images/introduction.png" width="100%" alt="The built-in introduction, first page: Choose a mode">
</p>

## Tested models

LLMmini was tested with 41 model packages of many families, in two tasks, on a
**Mac mini with Apple M4, 32 GB of unified memory and macOS 27**, with
pre-release builds of the same code line as 1.0.0, one package at a time.

- **Agent task.** In an empty folder, the model creates a small Python module
  that parses and formats durations, writes the five given unit tests into a
  file and commits all three files to Git, in Agent mode with Full access and
  thinking Low. It passes when the five tests pass and the three files are
  committed, within 20 minutes including loading.
- **Chat task.** A two-turn conversation in ordinary Chat: a night-train trip
  (journey time, discounted price, a four-line poem), then a 95-minute delay (new
  arrival time, total minutes, the poem in Russian). It passes when all four
  values are right and both answers arrive complete, without leaked control
  text, within 10 minutes for the whole conversation.

| Task | Works | Does not work |
|---|---|---|
| **Agent** | 32 packages | 9: seven ran out of time, two are refused by the app |
| **Chat** | 31 packages | 10: three ran over the time cap, five gave one wrong value, two are refused by the app |

<a id="agent-ready"></a>

### Works in Agent mode: 32 packages

| Model package | Format | Agent, min | Tokens/s | Chat |
|---|---|--:|--:|---|
| Agent.Xortron-i1-Q5_K_M-GGUF | GGUF Q5_K_M | 11.0 | 5.0 → 4.7 | Wrong arrival time |
| Agents-A1-4B | MLX | 12.4 | 10.5 → 10.4 | Over time cap |
| Agents-A1-4bit | MLX 4‑bit | 2.7 | 17.0 → 17.1 | Pass |
| gemma-4-12B-it-QAT-GGUF | GGUF QAT | 4.7 | 12.7 → 10.7 | Pass |
| gpt-oss-20b-GGUF | GGUF | 3.8 | 25.6 → 12.1 | Pass |
| gpt-oss-20b-MXFP4-Q8 | MLX MXFP4 / Q8 | 6.8 | 25.1 → 24.6 | Pass |
| granite-4.2-30b-MLX-4bit¹ | MLX 4‑bit | 18.4 | 5.2 → 4.8 | Pass |
| granite-4.2-8b-MLX-4bit | MLX 4‑bit | 7.6 | 15.9 → 13.7 | Over time cap |
| lmstudio-community/Inkling-2-Mini-GGUF | GGUF | 6.6 | 9.8 → 6.2 | Pass |
| Inkling-2-Mini-Uncensored-GGUF | GGUF | 5.8 | 9.5 → 6.5 | Pass |
| LFM2.5-24B-A2B-MLX-4bit | MLX 4‑bit | 6.8 | 40.2 → 38.5 | Pass |
| LFM2.5-24B-A2B-MLX-5bit | MLX 5‑bit | 2.7 | 35.4 → 36.9 | Pass |
| LFM2.5-24B-A2B-MLX-6bit | MLX 6‑bit | 3.2 | 35.3 → 33.7 | Pass |
| MiMo-V2.6-Distill-Qwen-9B-Abliterated-Q8_0-GGUF¹² | GGUF Q8_0 | 19.7 | 11.5 → 9.1 | Pass |
| Muse-Glimmer-30B-GGUF | GGUF | 7.8 | 5.4 → 2.5 | Pass |
| Nex-N2.5-mini-MLX-4bit | MLX 4‑bit | 3.5 | 21.0 → 21.1 | Pass |
| NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit¹ | MLX 4‑bit | 13.8 | 10.3 → 10.0 | Pass |
| Ornith-1.5-35B-A3B-MLX-4bit | MLX 4‑bit | 4.4 | 16.7 → 22.6 | Pass |
| Ornith-1.5-9B-uncensored-MLX-4bit | MLX 4‑bit | 11.0 | 19.2 → 17.2 | Pass |
| Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF | GGUF | 6.7 | 10.4 → 9.3 | Wrong total minutes |
| Qwen3.6-35B-A3B-4bit | MLX 4‑bit | 4.2 | 15.7 → 15.8 | Pass |
| Qwen3.6-35B-A3B-4bit-DWQ | MLX 4‑bit DWQ | 3.5 | 21.3 → 21.1 | Pass |
| Qwen3.6-35B-A3B-oQ4e-mtp | MLX oQ4e | 3.2 | 15.6 → 16.3 | Pass |
| Qwen3.6-35B-A3B-Uncensored-Heretic-MLX-4bit | MLX 4‑bit | 3.2 | 16.7 → 14.7 | Pass |
| Qwen3.8-27B-4bit | MLX 4‑bit | 8.5 | 5.8 → 5.9 | Pass |
| Qwen3.8-27B-Coder390-4.50bpw-fp16¹ | MLX 4.5 bpw | 7.4 | 5.9 → 6.0 | Pass |
| Qwen3.8-27B-MLX-5bit | MLX 5‑bit | 9.1 | 5.0 → 5.0 | Pass |
| Qwen3.8-27B-MLX-6bit | MLX 6‑bit | 11.3 | 4.0 → 3.9 | Pass |
| Qwen3.8-27B-MLX-AD-4.50bpw-DWQ-16.0GB-fp16 | MLX 4.5 bpw DWQ | 7.6 | 4.9 → 6.0 | Pass |
| Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NM-DAU-mlx-oQ4e-1M | MLX oQ4e | 7.1 | 5.6 → 5.2 | Pass |
| Qwen3.8-27B-Uncensored-MLX-4bit | MLX 4‑bit | 6.2 | 5.7 → 5.6 | Pass |
| Ternary-Bonsai-2-27B-mlx-2bit | MLX 2‑bit | 15.4 | 6.1 → 5.5 | Pass |

*Agent, min* is the Agent turn without loading. *Tokens/s* is the generation
speed on the first and the last step of the run. *Chat* is the result of the
same package in the Chat task.

¹ Passed, but changed the given test file, which the task asked to keep
unchanged: 4 of the 32 packages.<br>
² Committed the work with all tests passing, then reached the 20-minute limit
before its final answer.

### Does not work in Agent mode: 9 packages

| Model package | Format | Why it does not work in Agent mode | Chat |
|---|---|---|---|
| gemma-4-12B-agentic-fable5-composer2.5-v2-3.5x-tau2-GGUF | GGUF | Out of time with one test failing; changed the given test file | Wrong arrival time |
| gemma-4-12B-it-MLX-4bit | MLX 4‑bit | Out of time before writing `duration.py` | Pass |
| gemma-4-31b-it-UD-MLX-4bit | MLX 4‑bit | Out of time before writing `duration.py` | Pass |
| gemma-4-E4B-Agentic-Opus-Reasoning-GeminiCLI-mlx-4bit | MLX 4‑bit | Out of time before writing `duration.py` | Pass |
| GLM-4.7-Flash-4bit | MLX 4‑bit | Out of time with one test failing, no commit; with top-p 0.95, stopped by the no-progress check at 17 min | Over time cap |
| mlx-community/Inkling-2-Mini-4bit | MLX 4‑bit | Refused: the MLX package type `inkling2_loop` is not supported (the Inkling 2 GGUF packages work) | Refused |
| K2-Horizon-MoVA-36B-A4B-MLX-4bit | MLX 4‑bit | Refused: the package runs only through its own Python code file | Refused |
| Qwen3-Coder-30B-A3B-Instruct-4bit | MLX 4‑bit | Out of time with two tests failing, no commit | Wrong total minutes |
| Qwen3.8-4B-Distill-MLX-4bit | MLX 4‑bit | Out of time with two tests failing, no commit | Wrong total minutes |

Computer Use, Council, Compare and Documents were not measured per model: they
were checked live with Qwen3.8-27B-4bit, Qwen3.6-35B-A3B-4bit, Inkling-2-Mini
GGUF and Agents-A1-4B. The full method and both prompts are in
[Model tests](docs/MODEL-TESTS.md).

## Requirements

- **A Mac with Apple silicon** (M1 or later) and **macOS 15** or later. It
  was tested on macOS 27.
- **Tested on a Mac mini M4 with 32 GB of unified memory.** On that Mac every
  package in the table that LLMmini loads ran, up to 35B parameters at 4-bit and
  27B at 6-bit. The four Qwen3.6-35B-A3B packages, mixture-of-experts models,
  finished the Agent task in 3.2–4.2 minutes; the seven dense Qwen3.8-27B
  packages, at about 4–6 tokens per second, took 6.2–11.3 minutes.
- **Memory decides the model size.** 16 GB runs small models (4–12B at 4-bit);
  models of 27–35B at 4-bit need 32 GB or more. A model whose weights alone do
  not fit is marked in the model list; loading it anyway is slow. A GGUF model
  whose weights exceed the Mac's GPU memory limit is marked too and cannot be
  loaded. No Mac with 8 or 16 GB was tested: these sizes follow from the memory
  the models used on the 32 GB Mac.
- **Disk space** for the models you choose: LLMmini brings none of its own.

## Known limits

- **Speed is set by the model and the Mac.** A dense 27B model on 32 GB is slow
  and slows down as the conversation grows; a mixture-of-experts model of the
  same size class is several times faster.
- **Agent mode needs a model that calls tools reliably.** Nine of the tested
  packages did not finish the Agent task; Chat has no such requirement.
- **GGUF models reserve their whole context when they load.** If the chosen
  context does not fit, LLMmini loads the largest that fits, shows it and
  says why.
- **Documents' built-in search matches words** and passes at most six passages to
  the model; the optional encoder adds search by meaning.
- **Full access lets the model run any command as your user.** Use a scratch
  folder, or the **Ask** mode, for a model you do not trust.
- **A model's chat template runs as it comes.** Load models from sources you
  trust.
- **The app is ad-hoc signed and not notarized**; see
  [First launch](#first-launch).

All limits, with the details: [Known limits](docs/LIMITS.md).

## Documentation

- [Updates](docs/UPDATES.md): how updates are checked, verified and rolled back.
- [Known limits](docs/LIMITS.md): memory, speed, GGUF context, Documents search
  and safety.
- [Model tests](docs/MODEL-TESTS.md): how the table above was measured.
- [MCP servers](docs/MCP.md): adding servers, permissions, Blender and DaVinci
  Resolve.
- [Skills](docs/SKILLS.md): built-in guides, your own skills and their limits.
- [Model engines and speed options](docs/ENGINES.md): MLX, llama.cpp,
  speculative decoding and the optional Python engine.
- [Uninstall](docs/UNINSTALL.md): what is removed, what stays, removing by hand
  and every place LLMmini keeps data.
- [Building from source](docs/BUILDING.md) and
  [Release verification](docs/RELEASE.md).
- [Security](SECURITY.md): supported version and how to report a
  vulnerability privately.
- [Third-party notices](THIRD_PARTY_NOTICES.md): the open-source components and
  their licenses.

## Changelog

### 1.1.0 (build 2)

- Added Qwen4 MoE support in MLX and GGUF, including image input with compatible
  packages. Supported Qwen4 GGUF packages can use speculative decoding.
- Kept Qwen4 on its faster attention path in long MLX Agent conversations by
  leaving its cache uncompressed.
- Added longer selectable context windows for Qwen4 where memory allows.
- Added loading of Qwen3.5-family MLX packages that declare the
  `Qwen3_5Tokenizer` class.
- Clarified what happens when a GGUF model or context window exceeds the Mac's
  GPU memory limit.
- Improved the layout of Chat tables and the formatting of update notes.
- Made the context count and reasoning timer consistent in Chat and added
  protection against repeating thoughts.
- Improved one-page scrolling and argument feedback in Computer mode.
- Added Cmd shortcut hints for the model when a Ctrl-letter shortcut has no
  visible effect in Computer mode.

## License

LLMmini is released under the [MIT License](LICENSE). Copyright © 2026 abgitdev.

<p align="center">
  <a href="https://ko-fi.com/abgitdev"><img alt="Ko-fi" src="https://img.shields.io/badge/Ko--fi-abgitdev-ff5e5b?logo=ko-fi&logoColor=white&labelColor=1b1b1f"></a>
</p>
