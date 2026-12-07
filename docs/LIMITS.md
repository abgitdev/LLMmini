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

  The Mac's GPU memory limit must accommodate resident weights, compute buffers
  and a usable window. When the estimate rules out even the smallest window,
  the model row and picker show **Too big for this Mac's GPU**. The load
  confirmation explains the limit, and loading fails with a GPU memory error
  if no window fits. When the GPU limit allows a smaller window, the
  confirmation can show about how many tokens will load. The loaded context
  shows **Reduced from …** when the GPU limit forced a reduction.
- **Qwen4 input and decoding.** Qwen4 on MLX supports still images with a
  compatible vision package. Video input is unavailable. MLX packages with
  model type `qwen4_moe` use ordinary decoding. Qwen4 trained-head speculation
  requires GGUF. Qwen4 on MLX ignores KV cache compression, including automatic
  compression during Agent memory recovery and compression saved in a run.
- **Qwen4 output.** Very low-bit packages can repeat themselves or give
  incorrect answers. Qwen4 can mix words from other languages into a
  non-English reply.
- **Qwen4 in Agent on MLX.** On the calculator task above, a plain 4-bit MLX
  package of Qwen4 finished in 2 h 40 min (221 steps at about 33 tokens per
  second) on the 32 GB Mac. The same model as a Q4_K_M GGUF finished in 18 to
  40 min in three runs (33 to 45 steps). The MLX package needed many more
  steps and much longer reasoning; its decoding speed was not the cause. Use
  GGUF for Agent work with Qwen4.
- **Qwen4 in GGUF reads a long conversation again.** A pass whose prompt is
  not an exact continuation of the previous one reads the whole conversation
  from the start. At about 45K tokens that took about three minutes on the
  32 GB Mac, and a long Agent run can do it several times.
- **Long Qwen4 windows.** Compatible packages can offer windows up to
  1,048,576 tokens when the model and memory allow it. The memory estimates
  put the 512K and 1M windows out of reach on a 32 GB Mac.
  Coverage for those sizes comes from memory estimates and unit tests.
- **Automatic context compaction.** With compaction on, eligible conversations
  reach the compaction threshold at about 64K tokens or earlier. Smaller
  windows, the configured trigger and the output reserve can lower the
  threshold. Agent can prepare space earlier for tool results.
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
