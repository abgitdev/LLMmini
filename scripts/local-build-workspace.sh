#!/usr/bin/env bash
# Shared by the macOS build/smoke scripts. Source this file; do not execute it.

llmini_build_scratch=""
llmini_build_parent=""
llmini_build_local=""
llmini_build_prefix=""
llmini_build_scratch_identity=""
llmini_build_parent_identity=""
llmini_build_local_identity=""

llmini_build_directory_identity() {
    [[ -d "$1" && ! -L "$1" ]] || return 1
    /usr/bin/stat -f '%d:%i:%B' "$1"
}

llmini_create_build_workspace() {
    local repository="$1" purpose="$2" local_root builds_root token
    [[ -z "$llmini_build_scratch" ]] || {
        echo "A build workspace is already owned by this script." >&2
        return 1
    }
    [[ "$repository" == /* && "$repository" != / && -d "$repository" && ! -L "$repository" \
        && "$purpose" =~ ^[a-z0-9-]+$ ]] || {
        echo "Invalid canonical repository or build-workspace label." >&2
        return 1
    }
    [[ "$(cd -P "$repository" && pwd -P)" == "$repository" ]] || return 1
    local_root="$repository/.local"
    builds_root="$local_root/builds"

    # Inspect BOTH existing components before creating anything. Reject all
    # symlinks (including dangling links), not just known outside destinations.
    for token in "$local_root" "$builds_root"; do
        if [[ -L "$token" || ( -e "$token" && ! -d "$token" ) ]]; then
            echo "Refusing non-directory/symlink build location: $token" >&2
            return 1
        fi
    done
    if [[ ! -d "$local_root" ]]; then /bin/mkdir -m 700 "$local_root"; fi
    [[ ! -L "$local_root" && "$(cd -P "$local_root" && pwd -P)" == "$local_root" ]] || return 1
    llmini_build_local="$local_root"
    llmini_build_local_identity=$(llmini_build_directory_identity "$local_root") || return 1
    if [[ ! -d "$builds_root" ]]; then /bin/mkdir -m 700 "$builds_root"; fi
    [[ ! -L "$builds_root" && "$(cd -P "$builds_root" && pwd -P)" == "$builds_root" \
        && "$(llmini_build_directory_identity "$local_root")" == "$llmini_build_local_identity" ]] || return 1
    llmini_build_parent="$builds_root"
    llmini_build_parent_identity=$(llmini_build_directory_identity "$builds_root") || return 1

    token=$(/usr/bin/uuidgen) || return 1
    [[ "$token" =~ ^[A-Fa-f0-9-]+$ ]] || return 1
    llmini_build_prefix="$purpose.$token."
    llmini_build_scratch=$(/usr/bin/mktemp -d "$builds_root/${llmini_build_prefix}XXXXXX") || return 1
    llmini_build_scratch_identity=$(llmini_build_directory_identity "$llmini_build_scratch") || {
        echo "Cannot bind owned build workspace; retained: $llmini_build_scratch" >&2
        return 1
    }
}

llmini_cleanup_build_workspace() {
    [[ -n "$llmini_build_scratch" ]] || return 0
    local child="${llmini_build_scratch#"$llmini_build_parent/"}"
    # Only the exact unique child may be removed, never either parent. Recheck
    # device/inode/birth identity after all foreground build/model work exits.
    if [[ -z "$llmini_build_scratch_identity" \
        || "$llmini_build_scratch" != "$llmini_build_parent/$llmini_build_prefix"* \
        || "$child" == */* || -L "$llmini_build_local" || -L "$llmini_build_parent" \
        || -L "$llmini_build_scratch" \
        || "$(llmini_build_directory_identity "$llmini_build_local")" != "$llmini_build_local_identity" \
        || "$(llmini_build_directory_identity "$llmini_build_parent")" != "$llmini_build_parent_identity" \
        || "$(llmini_build_directory_identity "$llmini_build_scratch")" != "$llmini_build_scratch_identity" ]]; then
        echo "Build workspace ownership changed or is unknown; retained: $llmini_build_scratch" >&2
        return 1
    fi
    /bin/rm -rf -- "$llmini_build_scratch"
    llmini_build_scratch=""
}
