---
name: modern-python-2026
description: Python reference for virtual environments, typing, asynchronous code, packaging and terminal verification.
---
# Python

- Check python3 --version and pyproject.toml's requires-python before using new syntax. Python has no language edition named 2026. Use the project's interpreter and dependency declarations.
- Isolate packages: python3 -m venv .venv; .venv/bin/python -m pip install -r requirements.txt, or -m pip install -e . for an installable project. Activation is optional when using that full interpreter path. Externally managed system environments should not be modified with sudo pip. A venv does not necessarily contain setuptools.
- Type annotations are not runtime validation. Prefer list[T], dict[K, V], T | None on supported versions; validate untrusted values explicitly. Avoid a mutable list/dict as a default argument: use None and allocate inside the function.
- Use pathlib.Path for paths and with blocks for files. Specify encoding="utf-8" for text intended to be UTF-8. Package imports depend on sys.path; run .venv/bin/python -m package.module from the project root when using package-relative imports. Avoid files named like standard modules (typing.py, json.py).
- Calling async def returns a coroutine; await it or schedule it. asyncio.run(main()) is a synchronous entry point and cannot run inside an already running event loop. TaskGroup joins tasks and propagates failures; do not swallow CancelledError. Blocking operations in async code still block the event-loop thread; asyncio.to_thread is available for blocking I/O.
- subprocess.run([program, arg], check=True) passes arguments without shell parsing. shell=True interprets shell syntax; it is not required to run a program.
- Run: .venv/bin/python main.py or -m package.module. Compile bytecode: .venv/bin/python -m compileall -q src (does not execute imports or establish runtime correctness). When authorized, standard tests: .venv/bin/python -m unittest discover -s tests -v. Use a project's chosen third-party runner only if installed; unittest is in the standard library.
- 3.14+ evaluates annotations lazily (no quoted forward refs). 3.15 adds lazy import, frozendict, UTF-8 default; use only if requires-python allows.

Sources (checked 2026-11-30): https://docs.python.org/3/library/venv.html ; https://docs.python.org/3/library/typing.html ; https://docs.python.org/3/library/asyncio-task.html ; https://docs.python.org/3/library/unittest.html ; https://peps.python.org/pep-0668/
