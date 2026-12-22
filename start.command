#!/bin/sh
cd "$(dirname "$0")" || exit 1
for interpreter in python3.11 python3.12 python3.10 python3; do
    if command -v "$interpreter" >/dev/null 2>&1; then
        "$interpreter" -B -u start.py "$@"
        result=$?
        if [ "$result" -ne 0 ] && [ -t 0 ]; then
            printf '\nPress Return to close. '
            read -r answer
        fi
        exit "$result"
    fi
done
echo 'Please install 64-bit Python 3.11.'
exit 1
