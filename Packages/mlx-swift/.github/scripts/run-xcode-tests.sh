#!/bin/sh
set -eu

exec xcodebuild test-without-building -configuration Debug -scheme MLX \
    -destination 'platform=macOS' -parallel-testing-enabled NO \
    -only-testing:MLXTests "$@"
