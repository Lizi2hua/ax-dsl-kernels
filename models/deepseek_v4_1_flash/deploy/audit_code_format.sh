#!/bin/sh
# POSIX code organization, formatting, and sanitization audit gate (code_format.md §9.2).
#
# Usage:
#   sh audit_code_format.sh --mode source  --dir <target_dir> [--readonly-repo <path>]
#   sh audit_code_format.sh --mode release --dir <release_dir>

set -eu

MODE="source"
TARGET_DIR=""
READONLY_REPO=""

usage() {
    echo "Usage: sh $0 --mode <source|release> --dir <path> [--readonly-repo <path>]" >&2
}

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --mode)
            [ $# -ge 2 ] || { usage; exit 2; }
            MODE="$2"
            shift 2
            ;;
        --dir)
            [ $# -ge 2 ] || { usage; exit 2; }
            TARGET_DIR="$2"
            shift 2
            ;;
        --readonly-repo)
            [ $# -ge 2 ] || { usage; exit 2; }
            READONLY_REPO="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage
            exit 2
            ;;
    esac
done

case "$MODE" in
    source|release) ;;
    *)
        echo "Invalid --mode: $MODE (expected source or release)" >&2
        exit 2
        ;;
esac

if [ -z "$TARGET_DIR" ]; then
    SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
    TARGET_DIR="$SCRIPT_DIR"
fi

if [ ! -d "$TARGET_DIR" ]; then
    echo "FAIL: target directory does not exist: $TARGET_DIR" >&2
    exit 1
fi

cd "$TARGET_DIR"
FAIL=0

echo "=== [1/6] Checking forbidden junk and backup files ==="
JUNK=$(find . -maxdepth 4 \
    \( -name ".DS_Store" -o -name "Thumbs.db" -o -name "*.swp" -o -name "*.swo" \
       -o -name "*.bak" -o -name "*.v1_bak" -o -name "*_bak" -o -name "*.log" \) \
    -not -path "./.git/*" -not -path "./__pycache__/*")
if [ -n "$JUNK" ]; then
    echo "FAIL: junk or backup files found:" >&2
    printf '%s\n' "$JUNK" >&2
    FAIL=1
else
    echo "OK: ZERO_JUNK_FILES"
fi

echo "=== [2/6] Checking shell script POSIX/bash syntax ==="
SH_FILES=$(find . -maxdepth 3 -name "*.sh" -not -path "./.git/*")
if [ -n "$SH_FILES" ]; then
    for f in $SH_FILES; do
        if head -n 1 "$f" | grep -q "bash"; then
            bash -n "$f" || { echo "FAIL: bash syntax error in $f" >&2; FAIL=1; }
        else
            sh -n "$f" || { echo "FAIL: sh syntax error in $f" >&2; FAIL=1; }
        fi
    done
fi
echo "OK: SHELL_SYNTAX_CHECKED"

echo "=== [3/6] Checking sensitive info (IPs / host paths / personal usernames / secrets) ==="
# Bracketed slashes avoid literal self-matching while staying 100% POSIX ERE portable.
PATTERNS='((^|[^0-9.])10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}([^0-9.]|$)|(^|[^0-9.])192\.168\.[0-9]{1,3}\.[0-9]{1,3}([^0-9.]|$)|(^|[^0-9.])172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3}([^0-9.]|$)|[/]data[/]|[/]data2[/]|[/]mnt[/]ssd|[/]Users[/][A-Za-z0-9._-]+|[/]home[/][A-Za-z0-9._-]+|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})'
if grep -rnE --exclude-dir=.git --exclude-dir=__pycache__ --exclude-dir=build --exclude-dir=output --exclude-dir=results \
    --include="*.md" --include="*.sh" --include="*.py" --include="*.h" --include="*.hpp" \
    --include="*.c" --include="*.cpp" --include="*.json" --include="*.txt" --include="*.html" \
    --include="CMakeLists.txt" \
    "$PATTERNS" . ; then
    echo "FAIL: potential sensitive info or hardcoded host path found!" >&2
    FAIL=1
else
    echo "OK: SANITIZATION_CLEAN"
fi

echo "=== [4/6] Checking UTF-8/LF, trailing whitespace, and tabs in source files ==="
TEXT_FILES=$(find . -maxdepth 4 \
    \( -name "*.py" -o -name "*.sh" -o -name "*.md" -o -name "*.html" \) \
    -not -path "./.git/*" -not -path "./__pycache__/*")
if [ -n "$TEXT_FILES" ]; then
    for f in $TEXT_FILES; do
        if grep -q "$(printf '\r')" "$f"; then
            echo "FAIL: CRLF line ending found in $f" >&2
            FAIL=1
        fi
        if grep -n '[[:blank:]]$' "$f" >/dev/null 2>&1; then
            echo "FAIL: trailing whitespace found in $f" >&2
            grep -n '[[:blank:]]$' "$f" | head -n 5 >&2
            FAIL=1
        fi
        case "$f" in
            *.py|*.sh)
                if grep -n "$(printf '\t')" "$f" >/dev/null 2>&1; then
                    echo "FAIL: raw tab character found in $f" >&2
                    FAIL=1
                fi
                ;;
        esac
    done
fi
echo "OK: TEXT_HYGIENE_CHECKED"

if [ -n "$READONLY_REPO" ]; then
    echo "=== [5/6] Checking upstream readonly repository boundary ==="
    DIRTY=$(git -C "$READONLY_REPO" status --porcelain)
    if [ -n "$DIRTY" ]; then
        echo "FAIL: readonly repo is dirty: $READONLY_REPO" >&2
        printf '%s\n' "$DIRTY" >&2
        FAIL=1
    else
        echo "OK: READONLY_REPO_CLEAN"
    fi
fi

if [ "$MODE" = "release" ]; then
    echo "=== [6/6] Checking release package constraints ==="
    LINKS=$(find . -type l -not -path "./.git/*")
    if [ -n "$LINKS" ]; then
        echo "FAIL: symlinks found in release package:" >&2
        printf '%s\n' "$LINKS" >&2
        FAIL=1
    else
        echo "OK: ZERO_SYMLINKS"
    fi

    SOS=$(find . -name "*.so*" -not -path "./.git/*")
    if [ -n "$SOS" ]; then
        echo "FAIL: unexpected .so files in release package:" >&2
        printf '%s\n' "$SOS" >&2
        FAIL=1
    else
        echo "OK: ZERO_CUSTOM_SO"
    fi

    if [ -d .git ]; then
        UNTRACKED=$(git status --porcelain)
        if [ -n "$UNTRACKED" ]; then
            echo "FAIL: uncommitted or untracked files in release repo:" >&2
            printf '%s\n' "$UNTRACKED" >&2
            FAIL=1
        fi
    fi

    [ -f WEIGHTS.md5 ] && (md5sum -c WEIGHTS.md5 || FAIL=1)
    [ -f kernels/kernels.md5 ] && ((cd kernels && md5sum -c kernels.md5) || FAIL=1)
    [ -f SHA256SUMS ] && (sha256sum -c SHA256SUMS || FAIL=1)
fi

if [ "$FAIL" -ne 0 ]; then
    echo "AUDIT FAILED" >&2
    exit 1
fi
echo "ALL_AUDIT_CHECKS_PASSED"
