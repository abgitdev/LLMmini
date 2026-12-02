---
name: modern-rust-2026
description: Rust reference for Cargo, ownership, fallible APIs, editions and standard terminal verification.
---
# Rust

- Check rustc --version, cargo --version and Cargo.toml's edition/rust-version. Rust 2024 is an edition, not a minimum compiler named 2024; it requires Rust 1.85+. Existing 2021 projects need not be migrated to compile. Start a binary crate with cargo new <name> --bin; library: --lib. Source entry points are src/main.rs and src/lib.rs.
- Each value has an owner; a move can make the original binding unusable. At a time, use either one mutable reference or multiple shared references; references must not outlive their referent. Do not return a reference to a local allocation. Use owned String/Vec when the data must survive; &str borrows text. Cloning is an explicit copy, not a general borrow-checker fix.
- Result<T, E> represents recoverable failure; Option<T> represents an optional value. The ? operator propagates a compatible error/None from a function with the appropriate return type; it does not make every main() signature valid. unwrap/expect panic on Err/None. Match or propagate errors when failure is normal. A fallible main can return Result<(), Box<dyn std::error::Error>>.
- Items and fields are private by default; expose the intended API with pub, including constructors. A lifetime annotation describes relationships; it does not extend data lifetime. async/await is language syntax, but the standard library supplies no general executor: use an existing project's runtime dependency rather than inventing std::asyncio or a standard #[tokio::main].
- Dependencies: Cargo.toml; resolutions: Cargo.lock. Build: cargo build (or --release); checking: cargo check; run: cargo run -- <args>. cargo fmt needs rustfmt; cargo clippy needs Clippy. Read diagnostics before bypassing checks with unsafe.
- When authorized: cargo test runs unit, integration and documentation tests. Unit tests commonly use #[cfg(test)] modules, #[test], assert! and assert_eq!; integration tests live in tests/. A successful cargo check does not prove linking or behavior.
- Edition 2024 allows let chains: if let Some(x) = a && x > 0. 1.100: ! is a nameable type; Cargo warns on unused dependencies.

Sources (checked 2026-11-30): https://doc.rust-lang.org/book/ch01-03-hello-cargo.html ; https://doc.rust-lang.org/book/ch04-02-references-and-borrowing.html ; https://doc.rust-lang.org/book/ch09-02-recoverable-errors-with-result.html ; https://doc.rust-lang.org/edition-guide/rust-2024/index.html
