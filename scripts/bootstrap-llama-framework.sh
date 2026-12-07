#!/usr/bin/env bash
set -euo pipefail

llama_tag=b13024
llama_commit=2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737
llama_archive_sha256=7cf467cf5a62e9b272e9f0c2573c5d814e4814b97fcfe9ce7d540687f7342246
cmake_version=3.31.8
cmake_sha256=d1449f969c54d5c00886d5b643340d493dfb3c81cb39ee29b35453395c11ebf7
repo_root=$(cd "$(dirname "$0")/.." && pwd -P)
source "$repo_root/scripts/local-build-workspace.sh"
llmini_bootstrap_published=0
llmini_cleanup_bootstrap() {
    # A failed/interrupted publication must not let the scratch cleanup erase
    # the previous framework if it has not been restored to Vendor yet.
    if [[ -n "${backup:-}" && ( -e "$backup" || -L "$backup" ) \
        && "$llmini_bootstrap_published" != 1 ]]; then
        echo "Framework publication incomplete; previous framework retained: $backup" >&2
        return 1
    fi
    llmini_cleanup_build_workspace
}
trap 'llmini_cleanup_bootstrap' EXIT
llmini_create_build_workspace "$repo_root" llmini-llama-bootstrap
scratch="$llmini_build_scratch"

cmake_bin=${LLMINI_CMAKE:-$(command -v cmake || true)}
if [[ -z "$cmake_bin" ]]; then
    archive="$scratch/cmake.tar.gz"
    curl -fL --retry 3 \
        "https://github.com/Kitware/CMake/releases/download/v${cmake_version}/cmake-${cmake_version}-macos-universal.tar.gz" \
        -o "$archive"
    actual=$(shasum -a 256 "$archive" | awk '{print $1}')
    if [[ "$actual" != "$cmake_sha256" ]]; then
        echo "CMake archive checksum mismatch" >&2
        exit 65
    fi
    tar -xzf "$archive" -C "$scratch"
    cmake_bin="$scratch/cmake-${cmake_version}-macos-universal/CMake.app/Contents/bin/cmake"
fi

archive="$scratch/llama.tar.gz"
curl -fL --retry 3 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/$llama_tag" -o "$archive"
actual=$(shasum -a 256 "$archive" | awk '{print $1}')
if [[ "$actual" != "$llama_archive_sha256" ]]; then
    echo "llama.cpp archive checksum mismatch" >&2
    exit 65
fi
# Stable tags are annotated; nightly release tags can be lightweight. Prefer
# the peeled commit when present, otherwise verify the direct tag commit.
tag_refs=$(git ls-remote --tags https://github.com/ggml-org/llama.cpp.git \
    "refs/tags/$llama_tag" "refs/tags/$llama_tag^{}")
actual_commit=$(printf '%s\n' "$tag_refs" | awk -v tag="refs/tags/$llama_tag" '
    $2 == tag { direct = $1 }
    $2 == tag "^{}" { peeled = $1 }
    END { print (peeled != "" ? peeled : direct) }
')
if [[ "$actual_commit" != "$llama_commit" ]]; then
    echo "llama.cpp tag commit verification failed" >&2
    exit 65
fi
tar -xzf "$archive" -C "$scratch"
source_root="$scratch/llama.cpp-${llama_tag#v}"

build_root="$source_root/build-llmini"
# CMake parses these strings again as compiler arguments: keep the mapping
# quoted because the owned workspace may contain spaces. Map the entire scratch
# tree, including generated sources, rather than just the upstream source tree.
path_flags="-ffile-prefix-map=\"$scratch=llama.cpp\" -fmacro-prefix-map=\"$scratch=llama.cpp\" -fdebug-prefix-map=\"$scratch=llama.cpp\""
# With GGML_METAL_EMBED_LIBRARY, upstream concatenates path-free Metal source
# into assembly and compiles shaders from that text at runtime. There is no
# offline metal invocation; cover its Objective-C hosts and generated ASM too.
"$cmake_bin" -S "$source_root" -B "$build_root" -G Xcode \
    -DCMAKE_C_FLAGS="$path_flags" \
    -DCMAKE_CXX_FLAGS="$path_flags" \
    -DCMAKE_OBJC_FLAGS="$path_flags" \
    -DCMAKE_OBJCXX_FLAGS="$path_flags" \
    -DCMAKE_ASM_FLAGS="$path_flags" \
    -DCMAKE_XCODE_ATTRIBUTE_MTL_COMPILER_FLAGS="$path_flags" \
    -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
    -DCMAKE_XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED=NO \
    -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_BUILD_IS_DEV=OFF \
    -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_COMMON=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_MTMD=ON \
    -DGGML_METAL=ON \
    -DGGML_METAL_EMBED_LIBRARY=ON \
    -DGGML_BLAS_DEFAULT=ON \
    -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF
"$cmake_bin" --build "$build_root" --config Release -j "$(sysctl -n hw.logicalcpu)" -- -quiet

framework="$scratch/llama.framework"
mkdir -p \
    "$framework/Versions/A/Headers" \
    "$framework/Versions/A/Modules" \
    "$framework/Versions/A/Resources" \
    "$build_root/llmini-combine"
ln -s A "$framework/Versions/Current"
ln -s Versions/Current/Headers "$framework/Headers"
ln -s Versions/Current/Modules "$framework/Modules"
ln -s Versions/Current/Resources "$framework/Resources"
ln -s Versions/Current/llama "$framework/llama"

cp "$source_root/include/llama.h" "$framework/Versions/A/Headers/"
cp "$source_root"/ggml/include/{ggml.h,ggml-opt.h,ggml-alloc.h,ggml-backend.h,ggml-metal.h,ggml-cpu.h,ggml-blas.h,gguf.h} \
    "$framework/Versions/A/Headers/"
cp "$source_root"/tools/mtmd/{mtmd.h,mtmd-helper.h} "$framework/Versions/A/Headers/"

xcrun libtool -static -o "$build_root/llmini-combine/combined.a" \
    "$build_root/src/Release/libllama.a" \
    "$build_root/ggml/src/Release/libggml.a" \
    "$build_root/ggml/src/Release/libggml-base.a" \
    "$build_root/ggml/src/Release/libggml-cpu.a" \
    "$build_root/ggml/src/ggml-metal/Release/libggml-metal.a" \
    "$build_root/ggml/src/ggml-blas/Release/libggml-blas.a" \
    "$build_root/tools/mtmd/Release/libmtmd.a" \
    "$build_root/vendor/hash/Release/libvendor-hash.a"

xcrun clang++ -dynamiclib -arch arm64 -mmacosx-version-min=15.0 \
    -install_name @rpath/llama.framework/Versions/Current/llama \
    -framework Accelerate -framework Metal -framework Foundation \
    -Wl,-all_load "$build_root/llmini-combine/combined.a" \
    -o "$framework/Versions/A/llama"

printf '%s\n' \
    'framework module llama {' \
    '    umbrella "Headers"' \
    '    link "c++"' \
    '    link framework "Accelerate"' \
    '    link framework "Metal"' \
    '    link framework "Foundation"' \
    '    export *' \
    '}' > "$framework/Versions/A/Modules/module.modulemap"

printf '%s\n' \
    '<?xml version="1.0" encoding="UTF-8"?>' \
    '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">' \
    '<plist version="1.0"><dict>' \
    '<key>CFBundleExecutable</key><string>llama</string>' \
    '<key>CFBundleIdentifier</key><string>org.ggml.llama</string>' \
    '<key>CFBundleInfoDictionaryVersion</key><string>6.0</string>' \
    '<key>CFBundleName</key><string>llama</string>' \
    '<key>CFBundlePackageType</key><string>FMWK</string>' \
    '<key>CFBundleShortVersionString</key><string>1.0</string>' \
    '<key>CFBundleVersion</key><string>1</string>' \
    '<key>MinimumOSVersion</key><string>15.0</string>' \
    '<key>CFBundleSupportedPlatforms</key><array><string>MacOSX</string></array>' \
    '</dict></plist>' > "$framework/Versions/A/Resources/Info.plist"

# Fail before publication if upstream introduces another source of host paths,
# including paths in the embedded Metal text. Preserve the previous framework.
if LC_ALL=C grep -aERl '/Users/|/Volumes/' "$framework/Versions/A"; then
    echo "Host path found in rebuilt llama.framework; refusing publication" >&2
    exit 65
fi
codesign --force --sign - "$framework"
codesign --verify --deep --strict "$framework"
destination="$repo_root/Vendor/llama.framework"
backup="$scratch/previous-llama.framework"
if [[ -e "$destination" ]]; then mv "$destination" "$backup"; fi
if ! mv "$framework" "$destination"; then
    if [[ -e "$backup" ]]; then mv "$backup" "$destination"; fi
    exit 1
fi
llmini_bootstrap_published=1

echo "Built llama.cpp $llama_tag ($llama_commit), archive SHA256 $llama_archive_sha256"
shasum -a 256 "$destination/Versions/A/llama"
