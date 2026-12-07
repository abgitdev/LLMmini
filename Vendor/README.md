# Embedded llama.cpp runtime

`llama.framework` is the in-process GGUF runtime used by LLMmini. It is built
from the official `ggml-org/llama.cpp` repository at release `b13024` (6 December 2026), commit
`2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737` with Metal and the embedded Metal
library enabled. No model weights are stored here.

The checked-in framework keeps a clean clone buildable. To reproduce or update
it, run `scripts/bootstrap-llama-framework.sh`; the script pins and verifies both
the source commit and its CMake bootstrap archive before replacing the artifact.

Expected arm64 framework binary SHA-256 after the current build:

`88b7cb32717e8b5c30d3ed09a48c2b7f80e8446e191de35c687e6c4b71c80647`

Official source archive SHA-256:

`7cf467cf5a62e9b272e9f0c2573c5d814e4814b97fcfe9ce7d540687f7342246`

Built arm64 for macOS 15 with Xcode, embedded Metal, Accelerate and mtmd,
including the mtmd vendor hash library. Source paths in native assertions and
the embedded Metal library are remapped to relative paths by the bootstrap
script. The pinned CMake 3.31.8 bootstrap is scratch-only; no system installation
is required.
