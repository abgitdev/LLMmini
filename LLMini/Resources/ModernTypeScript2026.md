---
name: modern-typescript-2026
description: TypeScript and JavaScript reference for Node.js modules, type checking, runtime boundaries and terminal builds.
---
# TypeScript / JavaScript

- Check node --version, the installed TypeScript version, package.json and tsconfig.json. Respect the project's package manager, lockfile and scripts. TypeScript types disappear at runtime; an assertion (as T) does not validate JSON or change a value.
- Keep strict on (default since TS 6.0). Narrow unknown input using checks/type guards before accessing fields. Handle null/undefined explicitly; a non-null assertion (!) suppresses checking without preventing a runtime failure. DOM declarations in lib do not provide browser objects inside Node.js.
- For compiled Node ESM, match module and moduleResolution (NodeNext), package.json "type": "module", target and the installed runtime. Relative ESM imports need explicit file extensions; compiled TS commonly imports './module.js'. Use import type for type-only imports. CommonJS uses require/module.exports; do not mix incompatible module conventions.
- Node's built-in TypeScript stripping (default from Node 22.18/23.6) runs only erasable syntax. It does not type-check or read tsconfig.json; .tsx, enums, parameter properties and runtime namespaces need a compiler/other runner. Direct .ts execution requires explicit .ts import extensions. Node does not turn tsconfig paths aliases into runtime paths.
- Await promises or deliberately handle their rejection. async functions always return promises; Array.forEach does not await an async callback. Use for...of with await for sequential work, or Promise.all over mapped promises for concurrent work. Type annotations do not make asynchronous I/O synchronous.
- Build with the project's script, or installed ./node_modules/.bin/tsc -p tsconfig.json; use --noEmit for checking only. tsc with file names errors if tsconfig.json exists (TS 6.0+). Run emitted code with node dist/main.js (match outDir/entry). Plain JS runs with node main.js. When authorized, Node's standard runner is node --test; use node:assert/strict for assertions. No DOM or TypeScript framework is automatically installed.
- TS 6+: types defaults to []; add "types": ["node"] and @types/node for Node globals. TS 7 removes baseUrl, node10 resolution and es5.

Sources (checked 2026-11-30): https://www.typescriptlang.org/tsconfig/ ; https://www.typescriptlang.org/docs/handbook/2/narrowing.html ; https://nodejs.org/api/typescript.html ; https://nodejs.org/api/test.html
