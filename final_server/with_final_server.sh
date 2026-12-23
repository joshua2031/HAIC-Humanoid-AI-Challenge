#!/usr/bin/env bash
# Run on the evaluation notebook, with the course environment activated.
set -euo pipefail
host="${HAIC_TEAM_HOST:-gpu-team16}"
llm="${HAIC_TEAM_LOCAL_LLM_PORT:-33616}"
infer="${HAIC_TEAM_LOCAL_INFERENCE_PORT:-33617}"
[[ "$llm" =~ ^[0-9]+$ && "$infer" =~ ^[0-9]+$ && "$llm" != "$infer" ]] || exit 2
ctl=$(mktemp -d)
cleanup() {
    ssh -S "$ctl/ssh" -O exit "$host" >/dev/null 2>&1 || true
    rmdir "$ctl" 2>/dev/null || true
}
trap cleanup EXIT
ssh -M -S "$ctl/ssh" -fNT -o BatchMode=yes -o ConnectTimeout=25 -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    -L "127.0.0.1:$llm:127.0.0.1:33616" -L "127.0.0.1:$infer:127.0.0.1:33617" "$host"
ssh -n -S "$ctl/ssh" "$host" 'bash "$HOME/final_server/start_server.sh"'
export HAIC_TEAM_INFERENCE_URL="http://127.0.0.1:$infer" HAIC_OLLAMA_HOST="http://127.0.0.1:$llm"
export HAIC_PLANNER_BACKEND=local HAIC_OLLAMA_MODEL=qwen3.5:4b HAIC_VLM_BACKEND=team HAIC_M6_STRIKE=entry
unset HAIC_HEADS_URL HAIC_M4_PRACTICE_TWO HAIC_M6_MOTION HAIC_M6_KICK HAIC_M6_STRATEGY
if (( $# == 0 )); then
    cd "$(dirname "$0")/../src"
    set -- python main.py --llm-web
fi
"$@"
