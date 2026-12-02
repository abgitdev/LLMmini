---
name: modern-go-2026
description: Go reference for modules, errors, ownership of concurrent work and standard terminal tools.
---
# Go

- Check go version and go.mod's go/toolchain directives before using new APIs. Module paths and package names are different concepts. Start a module with go mod init <module-path>; keep go.mod/go.sum. Add a dependency with go get <module>@<version>, then go mod tidy after imports change. go install <command>@<version> installs a command; it does not add a project library dependency.
- A runnable command uses package main and func main(). Exported identifiers start with an uppercase letter. Files in one directory share a package (external tests can use package_name_test). Unused imports/locals are compiler errors. Put an opening brace on the same line as if/for/function declarations because semicolons are inserted automatically.
- Handle returned errors; do not discard err to make code compile. Wrap with fmt.Errorf("context: %w", err) when callers must inspect the cause. errors.Is/errors.As traverse wrapping; comparing messages loses error identity.
- make allocates initialized slices, maps and channels. A nil map can be read but cannot be assigned into. append may allocate a new backing array: retain its returned slice. Shared mutable maps need synchronization; goroutines do not make map writes safe.
- Give concurrent work an explicit lifetime: pass context.Context for cancellation/deadlines, defer resource cleanup, and join goroutines with appropriate synchronization. Only the sending owner should close a channel; sends to a closed channel panic. Receive from a closed channel returns buffered values, then the zero value with ok=false.
- Format: go fmt ./... (gofmt supplies standard formatting). Build all packages: go build ./...; build an executable from its main package: go build -o app ./cmd/app; run: go run ./cmd/app or ./app. When authorized, go test ./... discovers *_test.go functions TestName(t *testing.T); go test -race ./... checks exercised races on supported systems. go vet ./... reports suspicious constructs, not proof of correctness.
- Go 1.27: encoding/json is v2-backed (rejects invalid UTF-8, duplicate keys); methods may have type parameters. 1.26: new(expr), errors.AsType. 1.22+: for i := range n.

Sources (checked 2026-11-30): https://go.dev/doc/modules/managing-dependencies ; https://go.dev/doc/effective_go ; https://go.dev/doc/tutorial/add-a-test ; https://go.dev/doc/articles/race_detector ; https://go.dev/blog/go1.13-errors
