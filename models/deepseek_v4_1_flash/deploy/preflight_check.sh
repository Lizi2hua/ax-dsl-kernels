#!/usr/bin/env bash
# Preflight health, asset, and Strict-AOT SHA256 verification for DeepSeek-V4.1-Flash (4xAX8860).
#
# Usage:
#   bash preflight_check.sh [-h|--help]
#
# Required environment variables:
#   DSV41_CHECKPOINT      Read-only DeepSeek-V4.1-Flash safetensors checkpoint directory
#   DSV41_CACHE_DIR       Directory containing precompiled .compiled.axmodel artifacts
#   DSV41_AOT_MANIFEST    Path to AOT manifest JSON (with SHA256 checksums)
#   DSV41_CPP_SO          Path to libdsv41_cpp_exec.so
#
# Optional environment variables:
#   DSV41_PYTHON          Python interpreter (default: python3)
#   DSV41_SMI_BIN         Path to axcl-smi (default: /usr/local/axhelix/bin/axcl-smi)
#   DSV41_WORLD_SIZE      Expected AX8860 card count (default: 4)
#   DSV41_MAX_IDLE_CMM_MIB Max allowed idle CMM usage per card in MiB (default: 512)
#   DSV41_MIN_AOT_MODELS  Minimum required verified AOT manifest entries (default: 250)
#   DSV41_SKIP_SMI        Set to 1 to skip axcl-smi hardware checks (default: 0)

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)

usage() {
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
}

for arg in "$@"; do
    case "$arg" in
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            usage >&2
            exit 2
            ;;
    esac
done

PYTHON_BIN="${DSV41_PYTHON:-python3}"
SMI_BIN="${DSV41_SMI_BIN:-/usr/local/axhelix/bin/axcl-smi}"
WORLD_SIZE="${DSV41_WORLD_SIZE:-4}"
MAX_IDLE_CMM_MIB="${DSV41_MAX_IDLE_CMM_MIB:-512}"
MIN_AOT_MODELS="${DSV41_MIN_AOT_MODELS:-250}"
SKIP_SMI="${DSV41_SKIP_SMI:-0}"
CHECKPOINT_DIR="${DSV41_CHECKPOINT:-}"
CACHE_DIR="${DSV41_CACHE_DIR:-}"
AOT_MANIFEST="${DSV41_AOT_MANIFEST:-}"
CPP_SO="${DSV41_CPP_SO:-}"

echo "=== [1/4] Checking 4-card AX8860 health & idle state ==="
if [ "$SKIP_SMI" = "1" ]; then
    echo "SKIP: DSV41_SKIP_SMI=1"
else
    if [ ! -x "$SMI_BIN" ]; then
        echo "FAIL: axcl-smi not executable at $SMI_BIN" >&2
        exit 1
    fi
    SMI_OUT=$("$SMI_BIN" 2>&1)
    CARD_COUNT=$(printf '%s\n' "$SMI_OUT" | grep -c "MiB /" || true)
    if [ "$CARD_COUNT" -lt "$WORLD_SIZE" ]; then
        echo "FAIL: expected $WORLD_SIZE AX8860 cards, found $CARD_COUNT" >&2
        printf '%s\n' "$SMI_OUT" >&2
        exit 1
    fi

    # Check active compute processes excluding axcl-smi itself
    ACTIVE_PROCS=$(printf '%s\n' "$SMI_OUT" | awk '
        /Processes:/ { in_proc=1; next }
        in_proc && /\|[[:space:]]+[0-9]+[[:space:]]+[0-9]+/ && !/axcl-smi/ {
            gsub(/^[ \t]+|[ \t]+$/, "")
            if (length($0) > 0) print
        }
    ' || true)
    if [ -n "$ACTIVE_PROCS" ]; then
        echo "FAIL: AX8860 cards are busy with non-axcl-smi processes:" >&2
        printf '%s\n' "$ACTIVE_PROCS" >&2
        exit 1
    fi

    # Verify per-card CMM is near idle baseline
    BAD_CMM=$(printf '%s\n' "$SMI_OUT" | "$PYTHON_BIN" -c '
import re, sys
limit = int(sys.argv[1])
text = sys.stdin.read()
vals = [int(m.group(1)) for m in re.finditer(r"(\d+)\s*MiB\s*/\s*\d+\s*MiB", text)]
bad = [v for v in vals if v > limit]
if not vals:
    print("NO_CMM_PARSED")
elif bad:
    print(f"BUSY_CMM={vals} (limit={limit})")
else:
    print(f"OK_CMM={vals}")
' "$MAX_IDLE_CMM_MIB")
    case "$BAD_CMM" in
        OK_CMM=*)
            echo "OK: $WORLD_SIZE cards healthy and idle ($BAD_CMM)"
            ;;
        *)
            echo "FAIL: card CMM check failed: $BAD_CMM" >&2
            exit 1
            ;;
    esac
fi

echo "=== [2/4] Checking read-only checkpoint directory ==="
if [ -z "$CHECKPOINT_DIR" ] || [ ! -d "$CHECKPOINT_DIR" ]; then
    echo "FAIL: DSV41_CHECKPOINT is unset or missing: $CHECKPOINT_DIR" >&2
    exit 1
fi
for req in config.json tokenizer.json model.safetensors.index.json; do
    if [ ! -f "$CHECKPOINT_DIR/$req" ]; then
        echo "FAIL: missing required checkpoint file: $CHECKPOINT_DIR/$req" >&2
        exit 1
    fi
done
echo "OK: checkpoint assets verified ($CHECKPOINT_DIR)"

echo "=== [3/4] Checking C++ execution shared library ==="
if [ -z "$CPP_SO" ] || [ ! -r "$CPP_SO" ]; then
    echo "FAIL: DSV41_CPP_SO is unset or unreadable: $CPP_SO" >&2
    exit 1
fi
echo "OK: libdsv41_cpp_exec.so readable ($CPP_SO)"

echo "=== [4/4] Verifying Strict-AOT manifest & SHA256 checksums ==="
if [ -z "$AOT_MANIFEST" ] || [ ! -f "$AOT_MANIFEST" ]; then
    echo "FAIL: DSV41_AOT_MANIFEST is unset or missing: $AOT_MANIFEST" >&2
    exit 1
fi
if [ -z "$CACHE_DIR" ] || [ ! -d "$CACHE_DIR" ]; then
    echo "FAIL: DSV41_CACHE_DIR is unset or missing: $CACHE_DIR" >&2
    exit 1
fi

PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$REPO_ROOT" "$PYTHON_BIN" -c '
import sys
from pathlib import Path
from models.deepseek_v4_1_flash.tools.aot_runtime import AOTManifest

manifest_path = Path(sys.argv[1])
raw_dir = Path(sys.argv[2])
cache_dir = (raw_dir / "r0") if (raw_dir / "r0").is_dir() else raw_dir
min_models = int(sys.argv[3])

m = AOTManifest.load(manifest_path)
count = len(m.entries)
if count < min_models:
    print(f"FAIL: manifest has {count} entries < required minimum {min_models}", file=sys.stderr)
    sys.exit(1)

issues = m.verify_all_present(cache_dir, check_sha256=True)
if issues:
    print(f"FAIL: {len(issues)}/{count} AOT artifacts failed verification:", file=sys.stderr)
    for item in issues[:10]:
        print(f"  - {item}", file=sys.stderr)
    sys.exit(1)

print(f"OK: {count}/{count} AOT manifest artifacts verified (SHA256 PASS)")
' "$AOT_MANIFEST" "$CACHE_DIR" "$MIN_AOT_MODELS"

echo "PREFLIGHT CHECK PASSED"
