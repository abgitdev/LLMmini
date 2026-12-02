---
name: modern-cpp-2026
description: C++ reference for compiler support, resource lifetimes, standard library pitfalls and terminal builds.
---
# C++

- Check c++ --version and the project's standard. C++20/C++23 support varies by compiler AND library; C++26 is not universally available. Set -std=c++20 or the supported project standard. Check feature-test macros in <version>/relevant headers before using std::format/std::expected.
- Include each symbol's header; avoid transitive includes/nonstandard bits/stdc++.h. Compile/link every required .cpp file. A header declaration supplies no linker definition; templates generally need visible definitions at instantiation.
- Use RAII for resource lifetime: automatic objects, std::vector/std::string and std::unique_ptr for exclusive ownership; shared_ptr only for shared ownership. A raw pointer does not express ownership. std::move is a cast enabling move overloads, not an operation that itself transfers or clears resources. Moved-from standard-library objects are generally valid but may have unspecified state.
- string_view/span and references borrow storage; do not return views into a temporary/local string or destroyed object. vector growth may invalidate pointers, references and iterators. operator[] is unchecked; at() performs bounds checking. Signed integer overflow, out-of-bounds access and dereferencing a dangling pointer are undefined behavior, not guaranteed exceptions.
- Initialize members; const does not provide thread synchronization. Unsynchronized concurrent conflicting access is a data race/undefined behavior. Prefer containers to new/delete; a base used for polymorphic deletion needs a virtual destructor.
- Build a small program: c++ -std=c++20 -Wall -Wextra -Wpedantic src/main.cpp -o app; run ./app. Add other required .cpp files to the command. For CMakeLists.txt projects follow their documented build configuration. When authorized, build/run the project's test executable. ISO C++ has no unit-test runner; assert from <cassert> can be disabled by NDEBUG. Compilation does not prove runtime lifetimes.
- GCC 16 defaults to gnu++20. C++26 is final but not yet ISO-published; reflection/contracts need -std=c++26 and compiler support.

Sources (checked 2026-11-30): https://en.cppreference.com/w/cpp/compiler_support.html ; https://en.cppreference.com/w/cpp/feature_test.html ; https://en.cppreference.com/w/cpp/memory/unique_ptr.html ; https://en.cppreference.com/w/cpp/string/basic_string_view.html ; https://en.cppreference.com/w/cpp/language/ub.html
