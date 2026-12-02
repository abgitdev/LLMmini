# Production Agent benchmark

Run from a standalone internal-disk clone inside the directory passed as `--work-root` or `LLMINI_BENCH_WORK_ROOT`. Use an absolute path. Without it, the launcher reports a skip before building or staging anything. The work root holds the shared `.heavy-lock` and the temporary model staging directory. The opt-in XCTest drives the production controller, model routing, SwiftData store and bundled terminal in a fresh job directory per task. Window checks use text-only AppKit observation. Agent completion status is retained independently of acceptance.

The smoke suite runs Swift CLI, SwiftPM repair, Python/pytest and SwiftUI window tasks against one MoE and one dense package. The full suite uses six supplied prompts against MoE, dense and small models with three repeats. Put the full-suite prompts under the clone’s ignored `.local/verification/n18/prompts/` directory, with the Three.js prompt and skill in the `threejs-browser2026/` subdirectory. The launcher copies each package to the internal disk, makes the copy read-only, and removes it after the batch. It holds the shared lock during all Xcode invocations and physical work, checks the installed LLMmini before tasks and while a task runs, and preserves 15 GiB for the host.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s LLMiniTests/Bench
export LLMINI_BENCH_WORK_ROOT="$(cd .. && pwd -P)"
PYTHONDONTWRITEBYTECODE=1 python3 LLMiniTests/Bench/run.py focused --output "$PWD/.local/n18-focused"
PYTHONDONTWRITEBYTECODE=1 python3 LLMiniTests/Bench/run.py smoke
PYTHONDONTWRITEBYTECODE=1 python3 LLMiniTests/Bench/run.py full
PYTHONDONTWRITEBYTECODE=1 python3 LLMiniTests/Bench/run.py tier16 --metal-percent 78
```

Provide an interpreter with pytest through `--pytest-python`. The default is `.local/n18-tools/pytest/bin/python`. Full mode uses `~/.local/bin/python3.11` for the Tk demo, local HTTP probes and unittest. Override that path with `--python`. Model-package names can be passed with repeated `--model` arguments. Use `--base-commit` to identify the tested main ancestor and `--task` for a subset and `--repeat` for repeated measurements. Settings include `--context`, `--reasoning`, `--reasoning-budget`, `--kv-mode`, `--mtp`, and `--seed`. The 16 GiB mode requires real wired ballast and fails at preflight if macOS refuses the lock. Use `--metal-percent 67` for the second Metal working-set assumption.

Run records contain the tested branch commit, baseline source, package and settings, host memory samples, and acceptance results. Their metrics also say how each pass reasoned: `reasoningBudgetKinds` counts the passes marked as planning (`plan`) and as acting (`step`), which both reason with the chosen limit (before N37 an acting pass got a quarter of it), `planReasoningTokens` and `stepReasoningTokens` total their thought, `reasoningEnds` says why reasoning ended (`model`, `limit`, `code_guard`), and `reasoningPasses` lists kind, limit, tokens and end for every pass. `refusedWrites` counts `write_file` calls the app refused for an existing long file (`refusedWritesBeforeContent` those stopped before their content was generated) and `checkLoopNotices` the failing-check loop notices, by kind in `checkLoopNoticeKinds`. Raw state and numeric pass receipts are saved beside the record. Wall time covers the Agent turn and excludes loading and independent acceptance. Memory admission receipts preserve the number of omitted items; prefill histograms count admitted pieces by effective KV precision and token count. The optional baseline comparison matches the task fixture, model, and requested settings.

```sh
python3 LLMiniTests/Bench/report.py SESSION_DIRECTORY BASELINE_DIRECTORY BASELINE_COMMIT
```

A default session writes under the main checkout's `.local/verification/bench/<date>/<time>/`. Use `--output` for an explicit session directory. Checks run local products under a disposable filesystem and preferences profile. SwiftPM calls use the outer benchmark sandbox and skip SwiftPM’s nested sandbox, which macOS rejects in this host. The Three.js acceptance verifies JSC tests, syntax and a loopback HTTP page. It records no browser rendering observation. Delete the clone's DerivedData after the last session.
