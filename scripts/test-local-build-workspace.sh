#!/usr/bin/env bash
set -euo pipefail

# Filesystem-only regression checks; run explicitly with bash. No compiler,
# model, network, process-control or user-data operations. Every fake repository,
# symlink target and replacement lives inside ONE owned outer scratch directory
# under the canonical repository .local/builds. The outer cleanup retains the
# entire fixture if its own directory/ancestor identity changes.
test_repo_root=$(cd "$(dirname "$0")/.." && pwd -P)
test_helper="$test_repo_root/scripts/local-build-workspace.sh"
source "$test_helper"
trap 'llmini_cleanup_build_workspace' EXIT
llmini_create_build_workspace "$test_repo_root" llmini-build-workspace-tests
test_outer_scratch="$llmini_build_scratch"

fail() {
    echo "FAIL: $*" >&2
    exit 1
}

expect_create_rejected() {
    if llmini_create_build_workspace "$1" "$2"; then
        fail "unexpectedly admitted repository=$1 label=$2"
    fi
    [[ -z "$llmini_build_scratch" ]] || fail "rejection acquired a workspace"
}

test_create_and_cleanup() {
    local repository="$test_outer_scratch/positive repo" owned
    /bin/mkdir -m 700 "$repository"
    llmini_create_build_workspace "$repository" positive-case
    owned="$llmini_build_scratch"
    [[ "$owned" == "$repository/.local/builds/positive-case."* \
        && -d "$owned" && ! -L "$owned" \
        && -n "$llmini_build_scratch_identity" ]] || fail "unexpected workspace location/binding"
    /usr/bin/touch "$owned/owned-marker"
    if llmini_create_build_workspace "$repository" second-case; then
        fail "second workspace admitted while the first is owned"
    fi
    [[ "$llmini_build_scratch" == "$owned" && -f "$owned/owned-marker" ]] \
        || fail "duplicate admission altered ownership"
    llmini_cleanup_build_workspace
    [[ ! -e "$owned" && ! -L "$owned" && -z "$llmini_build_scratch" ]] \
        || fail "owned child was not removed"
    [[ -d "$repository/.local/builds" ]] || fail "cleanup removed a parent"
    llmini_cleanup_build_workspace
}

test_local_symlink() {
    local repository="$test_outer_scratch/local-link-repo"
    local target="$test_outer_scratch/local-link-target"
    /bin/mkdir -m 700 "$repository" "$target"
    /usr/bin/touch "$target/keep"
    /bin/ln -s "$target" "$repository/.local"
    expect_create_rejected "$repository" local-link
    [[ -L "$repository/.local" && -f "$target/keep" && ! -e "$target/builds" ]] \
        || fail "local symlink rejection modified its target"
}

test_builds_symlink() {
    local repository="$test_outer_scratch/builds-link-repo"
    local target="$test_outer_scratch/builds-link-target"
    /bin/mkdir -m 700 "$repository" "$target"
    /bin/mkdir -m 700 "$repository/.local"
    /usr/bin/touch "$target/keep"
    /bin/ln -s "$target" "$repository/.local/builds"
    expect_create_rejected "$repository" builds-link
    [[ -L "$repository/.local/builds" && -f "$target/keep" ]] \
        || fail "builds symlink rejection modified its target"
    [[ "$(/bin/ls -A "$target")" == keep ]] || fail "created files through builds symlink"
}

test_dangling_symlinks() {
    local repository="$test_outer_scratch/dangling-local-repo"
    local missing="$test_outer_scratch/missing-local-target"
    /bin/mkdir -m 700 "$repository"
    /bin/ln -s "$missing" "$repository/.local"
    expect_create_rejected "$repository" dangling-local
    [[ -L "$repository/.local" && ! -e "$missing" ]] || fail "dangling local target was created"

    repository="$test_outer_scratch/dangling-builds-repo"
    missing="$test_outer_scratch/missing-builds-target"
    /bin/mkdir -m 700 "$repository"
    /bin/mkdir -m 700 "$repository/.local"
    /bin/ln -s "$missing" "$repository/.local/builds"
    expect_create_rejected "$repository" dangling-builds
    [[ -L "$repository/.local/builds" && ! -e "$missing" ]] || fail "dangling builds target was created"
}

test_non_directory_locations() {
    local repository="$test_outer_scratch/local-file-repo"
    /bin/mkdir -m 700 "$repository"
    /usr/bin/touch "$repository/.local"
    expect_create_rejected "$repository" local-file
    [[ -f "$repository/.local" ]] || fail "local file was replaced"

    repository="$test_outer_scratch/builds-file-repo"
    /bin/mkdir -m 700 "$repository"
    /bin/mkdir -m 700 "$repository/.local"
    /usr/bin/touch "$repository/.local/builds"
    expect_create_rejected "$repository" builds-file
    [[ -f "$repository/.local/builds" ]] || fail "builds file was replaced"
}

test_invalid_labels() {
    local repository="$test_outer_scratch/invalid-label-repo" label
    /bin/mkdir -m 700 "$repository"
    for label in "" "UPPER" "has space" "../escape" "nested/child" "." "a_b"; do
        expect_create_rejected "$repository" "$label"
        [[ ! -e "$repository/.local" && ! -L "$repository/.local" ]] \
            || fail "invalid label created a local directory"
    done
}

test_replaced_child_directory() {
    local repository="$test_outer_scratch/replaced-child-repo" owned
    local original="$test_outer_scratch/retained-original-child"
    /bin/mkdir -m 700 "$repository"
    llmini_create_build_workspace "$repository" replaced-child
    owned="$llmini_build_scratch"
    /usr/bin/touch "$owned/original-marker"
    /bin/mv "$owned" "$original"
    /bin/mkdir -m 700 "$owned"
    /usr/bin/touch "$owned/replacement-marker"
    if llmini_cleanup_build_workspace; then fail "cleanup admitted replaced child identity"; fi
    [[ "$llmini_build_scratch" == "$owned" \
        && -f "$owned/replacement-marker" && -f "$original/original-marker" ]] \
        || fail "cleanup removed an original or replacement child"
}

test_replaced_child_symlink() {
    local repository="$test_outer_scratch/replaced-link-repo" owned
    local original="$test_outer_scratch/retained-original-link-child"
    local target="$test_outer_scratch/replacement-link-target"
    /bin/mkdir -m 700 "$repository" "$target"
    /usr/bin/touch "$target/keep"
    llmini_create_build_workspace "$repository" replaced-link
    owned="$llmini_build_scratch"
    /bin/mv "$owned" "$original"
    /bin/ln -s "$target" "$owned"
    if llmini_cleanup_build_workspace; then fail "cleanup admitted a replacement symlink"; fi
    [[ -L "$owned" && -d "$original" && -f "$target/keep" ]] \
        || fail "cleanup removed a replacement link or target"
}

run_case() {
    local name="$1"
    # Child ownership globals cannot overwrite the parent's outer-scratch
    # binding. Failed cleanup fixtures are deliberately retained for the outer
    # identity-checked cleanup, which owns every fake target above.
    (
        trap - EXIT
        source "$test_helper"
        "$name"
    )
    printf 'PASS: %s\n' "$name"
}

run_case test_create_and_cleanup
run_case test_local_symlink
run_case test_builds_symlink
run_case test_dangling_symlinks
run_case test_non_directory_locations
run_case test_invalid_labels
run_case test_replaced_child_directory
run_case test_replaced_child_symlink
llmini_cleanup_build_workspace
printf 'PASS: all build-workspace filesystem checks; outer scratch removed\n'
