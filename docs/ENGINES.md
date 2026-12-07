# Model engines and speed options

LLMmini runs models inside its own process. MLX model folders run on Apple's
MLX through the Swift packages in `Packages/`; GGUF files run on llama.cpp,
built into the app as `Vendor/llama.framework` (official release `b13024`, with
Metal; see [Vendor/README](../Vendor/README.md)). There is no local server
between the app and the model. LLMmini does not run Python code shipped inside
model folders: a package that needs its own code is refused with that reason.

The vendored MLX runtime includes Qwen4 MoE text and vision support ported
from [upstream pull request #870](https://github.com/ml-explore/mlx-swift-lm/pull/870).
Compatible vision packages accept still images. When the checkpoint layout
supports it, Qwen4 reads n-gram tables from its package files during generation.
[Third-party notices](../THIRD_PARTY_NOTICES.md) records the source revision.

Weights unload after 2 minutes of inactivity to give the memory back. After an
Agent answer they stay for 15 minutes, so a follow-up does not re-read the whole
conversation; scheduled tasks and memory pressure use the 2 minutes.

**Settings → Models → Speculative decoding** is off by default. On supported Qwen hybrid packages with trained MTP heads, it can speed up generation; the gain varies with the model and workload. On MLX it also supports matching-text speculation and requires native MLX with an unquantized cache. GGUF Qwen4 models use their trained head, appended to the model file or in a separate head file beside it, when the model is loaded with the setting on; image turns run without speculation. Rounding can make generated text differ slightly from normal decoding. **Runtime details** shows **Drafted / accepted** counts and acceptance when available.

Qwen4 MoE MLX packages with model type `qwen4_moe` use ordinary decoding.
Qwen4 on MLX keeps its key-value (KV) cache unquantized so that compatible
packages can use sparse attention as the context grows. The KV cache
compression setting, Agent memory recovery and saved run adaptations leave
that cache uncompressed.

The **External MLX engine** is a separately installed Python runtime running in its own process. **Install engine…** is offered for eligible models the built-in engine cannot run. Installation requires an existing `uv`; it uses `uv` to obtain Python 3.12 as needed and install `mlx` and `mlx-lm`, downloading a few hundred megabytes. The runtime lives under `~/Library/Application Support/io.github.abgitdev.llmmini/engines/`; quit the app and remove that directory to remove its installed engines and adapters. Shared `uv` and Python caches may remain outside it.
