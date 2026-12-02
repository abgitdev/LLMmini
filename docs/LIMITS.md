# Known limits

LLMmini runs models on this Mac only. How well it works depends on the model
and on the Mac's memory; read this before choosing a model.

- **Mac.** Apple silicon, macOS 15 or later. 16 GB runs small models (4–12B at
  4-bit). Models of 27–35B at 4-bit need 32 GB or more. A model whose weights
  alone do not fit is marked in the model list; loading it anyway is slow.
- **Speed is set by the model and the Mac, not by the app.** Measured on a Mac
  mini M4 with 32 GB on one Agent task (build a SwiftUI calculator with tests
  from an empty folder) with a pre-release build of LLMmini:

  | Model | Tokens per second | Result |
  |---|---|---|
  | Qwen3.6-35B-A3B 4-bit (MLX) | 26–37 | finished in 32 min |
  | Qwen3.8-27B-Coder 4.5 bpw (MLX, speculative decoding) | 4.5–7.7 | finished in 65 min |
  | Inkling-2-Mini Q4_K (GGUF, 32K context) | 6–14 | finished in 70 min |
  | Qwen3.8-27B 4-bit (MLX) | 3–6.5 | not finished in 2 h 20 min |

  A dense 27B model on 32 GB is slow and gets slower as the conversation grows:
  expect hours for an Agent task. A mixture-of-experts model of the same size
  class is several times faster.
- **Agent mode needs a model that calls tools reliably.** In the same test these
  did not complete the task: Muse-Glimmer-30B GGUF (answers in words and calls
  no tool), gemma-4-12B 4-bit MLX (stopped by the no-progress check), a 2-bit
  27B model and GLM-4.7-Flash 4-bit (loops on its own errors). Chat mode has no
  such requirement. The smaller task behind the
  [model table](../README.md#tested-models) separates models differently:
  Muse-Glimmer-30B GGUF passed it.
- **GGUF models allocate their whole context when they load.** If the chosen
  context does not fit the GPU memory, LLMmini loads the largest context that
  fits and shows that number. Gemma 4 keeps reduced sliding-window caches, as
  llama-server does: gemma-4-12B QAT takes about 9 GB with 65K tokens of
  context. Inkling 2 is loaded with full-size caches for every layer, because
  with reduced caches its answer depends on how the prompt was split into
  batches; it therefore needs more memory per token than in other llama.cpp
  applications: on 32 GB, Inkling-2-Mini Q4_K_M loads with about 29K tokens.
  GGUF runs also re-read the prompt more often than MLX runs, which makes long
  Agent tasks slower.
- **Documents' built-in search matches words, line by line.** It ranks single
  lines of a text file (a page of a PDF, a paragraph of a Word document; long
  ones in pieces of up to 4 KB) by the words of the question and passes at most
  six of them to the model, so a fact on a seventh matching line, or one written
  in other words, can be missed. An optional encoder adds semantic search: in
  **Ask about documents**, open **Optional semantic search** and choose an MLX E5
  encoder package with 384 dimensions that is already on this Mac.
- **A hot Mac defers only the Documents encoder.** When macOS reports a serious
  or critical thermal state, LLMmini shows “Waiting for this Mac to cool down…”.
  Chat and Agent work go on; only the optional Documents encoder waits, and a
  question that needs it asks you to try again after cooling. If the message
  stays while the Mac is cool, for example after sleep, macOS is still reporting
  the old thermal state: restarting the Mac clears it.
- **A model's chat template runs as it comes.** The chat template in a model
  package is a small program that LLMmini runs when the model loads and before
  each reply. It only produces text: it cannot run other programs, read or write
  files, or reach the network. A hostile template can still make loading hang or
  use a great deal of memory. Load models from sources you trust; if loading a
  model stalls, force-quit LLMmini and remove that model's folder.
- **Full access lets the model run any shell command as your user.** A weak
  model can delete or move files, also outside the project. Use a scratch
  folder, or the **Ask** access mode, for a model you do not trust.
- **Distribution.** The app is ad-hoc signed and not notarized; see
  [First launch](../README.md#first-launch).
