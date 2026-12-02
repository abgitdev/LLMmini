# Embedded llama.cpp runtime

`llama.framework` is the in-process GGUF runtime used by LLMmini. It is built
from the official `ggml-org/llama.cpp` repository at release `b12855` (30 November 2026), commit
`9a278b02b83d476d7c9758c8c91e32392f896e66` with Metal and the embedded Metal
library enabled. No model weights are stored here.

The checked-in framework keeps a clean clone buildable. To reproduce or update
it, run `scripts/bootstrap-llama-framework.sh`; the script pins and verifies both
the source commit and its CMake bootstrap archive before replacing the artifact.

Expected arm64 framework binary SHA-256 after the current build:

`4ec180c4c88ad41eca79036a448b4050ba3cf1db66da0acdeb32fad5f0de5499`

Official source archive SHA-256:

`abf7fa4da053f125bde84c664eb4d5ba3e72a33b6cb0ef2a8750a76f186ee903`

Built arm64 for macOS 15 with Xcode, embedded Metal, Accelerate and mtmd,
including the mtmd vendor hash library. Source paths in native assertions and
the embedded Metal library are remapped to relative paths by the bootstrap
script. The pinned CMake 3.31.8 bootstrap is scratch-only; no system installation
is required.
