#!/usr/bin/env bash
set -euo pipefail
umask 077
release="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
team_root="$(cd -- "$release/.." && pwd -P)"
lab_venv="${HAIC_TEAM_LAB_VENV:-$team_root/lab7_20261210/.venv}"
cd "$release"
mkdir -p "$release/logs"
exec 9>"$release/logs/start.lock"
flock -w 150 9
sha256sum --check --quiet SHA256SUMS
healthy() {
    curl -fsS --max-time 1 "http://127.0.0.1:$1/$2"
}
wait_until_ready() {
    for ((attempt = 0; attempt < 120; attempt++)); do
        if healthy "$1" "$2" >/dev/null 2>&1; then return; fi
        if ! kill -0 "$3" 2>/dev/null; then break; fi
        sleep 1
    done
    echo "Service on port $1 failed. See $release/logs." >&2
    return 1
}
if ! healthy 33616 api/version >/dev/null 2>&1; then
    export OLLAMA_HOST=127.0.0.1:33616
    export OLLAMA_MODELS="$release/models/llm/qwen3.5-4b"
    export OLLAMA_NO_CLOUD=1 OLLAMA_NOPRUNE=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1
    export OLLAMA_CONTEXT_LENGTH=4096
    test -s "$OLLAMA_MODELS/manifests/registry.ollama.ai/library/qwen3.5/4b"
    nohup "$release/runtime/ollama/bin/ollama" serve </dev/null >>"$release/logs/ollama.log" 2>&1 9>&- &
    echo "$!" >"$release/logs/ollama.pid"
    wait_until_ready 33616 api/version "$!"
fi
healthy 33616 api/tags | "$lab_venv/bin/python" -c '
import json, sys
check = next((m for m in json.load(sys.stdin)["models"] if m["name"] == "qwen3.5:4b"), {})
if check.get("digest") != "e0b8c85c75aad2573ff49bec177ebb1013772fba665a53d64c04266439a2222d":
    raise SystemExit("Expected release Qwen model digest on port 33616")
'
if ! healthy 33617 health >/dev/null 2>&1; then
    test -s "$release/models/vlm/clip-vit-b32/model.safetensors"
    test -s "$release/policies/m05_pencil/cartesian_bc.npz"
    test -s "$release/policies/m06_entry/entry_strike.npz"
    test -s "$release/code/custom/mission_4/room_v1215d.npz"
    export PYTHONPATH="$release/code"
    export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HAIC_VLM_THREADS=2
    nohup "$lab_venv/bin/python" -u "$release/server.py" </dev/null >>"$release/logs/inference.log" 2>&1 9>&- &
    echo "$!" >"$release/logs/inference.pid"
    wait_until_ready 33617 health "$!"
fi
healthy 33617 health | "$lab_venv/bin/python" -c '
import json, sys
reply = json.load(sys.stdin)
if (reply.get("release") != "final_server" or reply.get("status") != "ready"
        or reply.get("room_head") != "v1215d"
        or reply.get("m6") != "entry" or reply.get("room_sha256") != "316513dbf7e2bb077a3579aed22a287e403ae03dfeb293866402f54159410743"
        or reply.get("kick_sha256") != "90958df8a19f25405aee959be652e4a6f5832d650cb4a4f35042fda4df48bd35"
        or reply.get("pencil_sha256") != "7824696cbdfcdf4de106468f3c123ddae6c28b3c8333a54824faf0c0f63cc9f1"):
    raise SystemExit("Check Team 16 final service version")
print("Team 16 final_server ready")
'
printf '\n'
