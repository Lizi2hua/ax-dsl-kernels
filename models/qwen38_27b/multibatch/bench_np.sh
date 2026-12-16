#!/bin/sh
# Multi-concurrency throughput on an AX8860 board: N concurrent /completion requests against -np NP.
#   sh bench_np.sh              N = 1, 2, 4, 8 (each at -np 8; N = 1 also at -np 1 as the baseline)
#   NP=8 N="2 4" sh bench_np.sh
# Every request's tokens_predicted / predicted_per_second is summed into the aggregate (request PIDs are collected
# and waited individually: a bare `wait` also waits for the server; the JSON is parsed with python3 -c because a sed
# on the response broke on field order).
set -u
H=$(cd "$(dirname "$0")" && pwd)
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-/opt/lib}
export GGML_AXERA_KERNEL_DIR=${GGML_AXERA_KERNEL_DIR:-$H/kernels}
G=${GGUF:-$H/qwen3.8-27b-mxfp4.gguf}
SRV=$H/bin/llama-server
D=$H/bench-logs
mkdir -p "$D"
REC="--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0"
NP=${NP:-8}
NS=${N:-"1 2 4 8"}
PORT=${PORT:-18130}
NTOK=${NTOK:-128}

REQ=$D/req_np.json
cat > "$REQ" <<EOF
{"prompt": "Write a detailed essay about the history of computing, from the earliest mechanical calculators to modern GPUs.", "n_predict": $NTOK, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0, "presence_penalty": 0, "repeat_penalty": 1.0, "stream": false}
EOF

hot_mc() {
    max=0
    for f in /sys/class/thermal/thermal_zone*/temp; do
        [ -r "$f" ] || continue
        v=$(cat "$f" 2>/dev/null || printf 0)
        case "$v" in ''|*[!0-9]*) continue ;; esac
        [ "$v" -gt "$max" ] && max=$v
    done
    printf '%s\n' "$max"
}

wait_cool() {
    start=$(date +%s)
    while :; do
        t=$(hot_mc)
        [ "$t" -lt 60000 ] && return 0
        now=$(date +%s)
        [ $((now - start)) -ge 600 ] && return 0
        sleep 10
    done
}

run_case() {
    np=$1; n=$2
    wait_cool
    slog=$D/np${np}_N${n}.server.log
    CTX=65536
    [ "$np" -gt 1 ] || CTX=16384
    EXTRA="-np $np --kv-unified --no-cache-prompt --slot-prompt-similarity 0"
    [ "$np" -gt 1 ] || EXTRA="-np 1"
    "$SRV" -m "$G" -ngl 99 -c $CTX -b 4096 -ub 4096 $EXTRA --cache-ram 0 $REC \
        --host 127.0.0.1 --port $PORT > "$slog" 2>&1 &
    sp=$!
    i=0
    while [ "$i" -lt 300 ]; do
        wget -q -O - http://127.0.0.1:$PORT/health 2>/dev/null | grep -q ok && break
        kill -0 "$sp" 2>/dev/null || break
        i=$((i + 1)); sleep 1
    done
    if [ "$i" -ge 300 ] || ! kill -0 "$sp" 2>/dev/null; then
        printf 'RESULT np=%s N=%s SERVER_FAIL (see %s)\n' "$np" "$n" "$slog"
        kill -TERM "$sp" 2>/dev/null; wait "$sp" 2>/dev/null
        return
    fi
    # one unmeasured warm-up request (the kernels are loaded, the graph built)
    w=$D/np${np}_N${n}.warmup.json
    sed -e 's/"n_predict": *[0-9]*/"n_predict": 8/' "$REQ" > "$w"
    wget -q -O /dev/null --header='Content-Type: application/json' --post-file="$w" http://127.0.0.1:$PORT/completion
    pids=""
    r=0
    while [ "$r" -lt "$n" ]; do
        rlog=$D/np${np}_N${n}.r$r.json
        wget -q -O "$rlog" --header='Content-Type: application/json' --post-file="$REQ" \
            http://127.0.0.1:$PORT/completion &
        pids="$pids $!"
        r=$((r + 1))
    done
    start=$(date +%s)
    for p in $pids; do
        wait "$p"
    done
    elapsed=$(( $(date +%s) - start ))
    python3 - "$D" "$np" "$n" "$start" "$elapsed" <<'PY'
import glob, json, sys, os
d, np, n, start, elapsed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
tot = 0.0; toks = 0; ttfts = []; r = 0
while True:
    f = f"{d}/np{np}_N{n}.r{r}.json"
    if not os.path.exists(f):
        break
    try:
        j = json.load(open(f))
    except Exception:
        r += 1; continue
    tot += j.get("predicted_per_second", 0.0)
    toks += j.get("tokens_predicted", j.get("predicted_n", 0))
    ttfts.append(j.get("prompt_ms", 0.0) + j.get("predicted_ms", 0.0) * 0)
    r += 1
wall = elapsed
print(f"RESULT np={np} N={n} lanes={r} tokens={toks} sum_tok_s={tot:.2f} wall_s={wall} "
      f"wall_tok_s={toks / wall if wall else 0:.2f} ttft_ms={sum(ttfts)/len(ttfts) if ttfts else 0:.0f}")
PY
    kill -TERM "$sp" 2>/dev/null
    wait "$sp" 2>/dev/null
    rm -f "$D"/np${np}_N${n}.r*.json
}

echo "BENCH_META package=$H"
echo "BENCH_META kernels_md5_md5=$(md5sum "$GGML_AXERA_KERNEL_DIR/kernels.md5" 2>/dev/null | awk '{print $1}')"
echo "BENCH_META server_md5=$(md5sum "$SRV" | awk '{print $1}')"
echo "BENCH_META bin_commit=$(cat "$H/BIN_COMMIT" 2>/dev/null | tr -d '\n')"

for n in $NS; do
    if [ "$n" = 1 ]; then
        run_case 1 1   # the baseline: the original -np 1 path
    fi
    run_case "$NP" "$n"
done
echo BENCH_DONE
