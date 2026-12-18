#!/bin/sh
# Qwen3.8-27B (MXFP4) on AX8860 (llama.cpp + ggml-axera), with multi-concurrency (-np 2..8).
#   ./run.sh "<prompt>" [n]              text completion (greedy), n tokens (default 512)
#   ./run.sh -c                          multi-turn chat (recommended non-thinking sampling)
#   ./run.sh -i <image> "<prompt>" [n]   describe an image (greedy)
#   ./run.sh -s [port]                   OpenAI-compatible server; NP=<2..8> concurrent decoding lanes
# NP=1 (the default) is the original single-sequence path: none of the multi-batch kernels is loaded.
# NP=2..8 adds -np N --kv-unified --no-cache-prompt --slot-prompt-similarity 0: every lane's KV cells are its
# position (a slot owns kv_pages / N pages of every pool) and prompt caching is off (a lane does not resume inside
# another lane's pages).
# MTP=1 turns speculative decoding on at NP=1 (the shipped single-sequence path); it is refused at NP > 1 (the MTP
# catch-up assumes one sequence). The server decodes speculatively only with MTP=1; completion and image modes stay
# greedy. The server keeps one rolling context checkpoint set and (at NP=1) a 4096 MiB RAM prompt cache; set CACHE_DIR
# (e.g. on an SSD) to keep prompt-cache snapshots on disk instead (CACHE_DISK_MIB, default 32768). The server's default
# presence penalty is 0 (the model card's 1.5 makes the model avoid repeating text from the prompt, which agents and
# tool calls depend on); PRESENCE_PENALTY=1.5 restores it, and a request's own presence_penalty still wins.
# Override CTX, CTXCP, GGUF or MMPROJ from the environment (at NP > 1 the context defaults to 65536, split over the lanes).
H=$(cd "$(dirname "$0")" && pwd)
chmod +x "$H"/bin/* 2>/dev/null
export LD_LIBRARY_PATH=/opt/lib
export GGML_AXERA_KERNEL_DIR=${GGML_AXERA_KERNEL_DIR:-$H/kernels}
G=${GGUF:-$H/qwen3.8-27b-mxfp4.gguf}
P=${MMPROJ:-$H/mmproj-qwen3.8-27b-bf16.gguf}
M="-m $G -ngl 99"
V="--mmproj $P"
NP=${NP:-1}
S=""
if [ -n "$MTP" ] && [ "$NP" -gt 1 ]; then
    echo "run.sh: MTP=1 is supported at NP=1 only (the MTP catch-up assumes one sequence)" >&2
    exit 1
fi
if [ -n "$MTP" ]; then
    S="--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling greedy"
    # 27B/4B MTP is opt-in: when the user asks for it, force it on (the adaptive gate is for MTP-by-default).
    export LLAMA_SPEC_ADAPTIVE=0
fi
if [ "$NP" -gt 1 ]; then
    NPFLAGS="-np $NP --kv-unified --no-cache-prompt --slot-prompt-similarity 0"
else
    NPFLAGS="-np 1"
fi
REC="--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5 --repeat-penalty 1.0"
RECS="--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty ${PRESENCE_PENALTY:-0} --repeat-penalty 1.0"
CTXCP=${CTXCP:-4}
CACHE="--cache-ram 4096"
if [ "$NP" -gt 1 ]; then
    CACHE="--cache-ram 0"   # --no-cache-prompt: no prompt cache; the context checkpoints stay
elif [ -n "$CACHE_DIR" ] && mkdir -p "$CACHE_DIR" 2>/dev/null && [ -w "$CACHE_DIR" ]; then
    CACHE="--cache-ram 0 --slot-save-path $CACHE_DIR --cache-disk ${CACHE_DISK_MIB:-32768}"
fi
CTX=${CTX:-16384}
if [ "$NP" -gt 1 ] && [ -z "$CTX_SET" ]; then
    CTX=65536   # -np > 1: the context is split over the lanes (8192 cells each at 8 lanes)
fi
case "$1" in
-s) exec "$H/bin/llama-server" $M $V $S $RECS -c $CTX -b 4096 -ub 4096 $NPFLAGS \
        -ctxcp $CTXCP $CACHE --image-max-tokens 768 --jinja --chat-template-file "$H/chat_template.jinja" --reasoning off --host 0.0.0.0 --port ${2:-8080} ;;
-c) exec "$H/bin/llama-completion" $M -c ${CTX:-16384} -b 4096 -ub 4096 -cnv $REC ;;
-i) img=$2; shift 2; exec "$H/bin/llama-mtmd-cli" $M $V -c 8192 -b 4096 -ub 4096 \
        --image "$img" --image-max-tokens 768 -p "$1" -n ${2:-512} --temp 0 ;;
*)  exec "$H/bin/llama-completion" $M -c ${CTX:-16384} -b 4096 -ub 4096 \
        -p "$1" -n ${2:-512} --temp 0 -no-cnv ;;
esac
