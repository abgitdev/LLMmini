#!/bin/sh
# ResolveMCP's App Store sandbox identity requires its installed bundle path.
# LLMmini runs this launcher from the app bundle.
if [ "$#" -ne 1 ]; then
    printf '%s\n' 'Expected the installed ResolveMCP executable path.' >&2
    exit 64
fi
exec "$1"
