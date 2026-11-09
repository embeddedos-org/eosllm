#!/usr/bin/env bash
# Checks that eosllm-server only opens model files inside --models-dir.
#
# POST /generate takes a "model" path from an unauthenticated client
# (any local process, or a web page via a simple CORS POST). The server
# must refuse every path outside the operator's --models-dir, and refuse
# all model paths when --models-dir is not given.
#
# Usage: tools/check_server_model_path.sh <path-to-eosllm-server> [port]
# The port defaults to 7791; the check stops if something already
# answers there, so it never talks to a different process.
set -u

SERVER_BIN="${1:?usage: $0 <eosllm-server> [port]}"
PORT="${2:-7791}"
TMP="$(mktemp -d)"
PID=""
FAILS=0

cleanup() {
    if [ -n "${PID}" ]; then kill "${PID}" 2>/dev/null; wait "${PID}" 2>/dev/null; fi
    rm -rf "${TMP}"
}
trap cleanup EXIT

mkdir -p "${TMP}/models"
printf 'not a model' > "${TMP}/models/inside.gguf"
printf 'not a model' > "${TMP}/outside.gguf"
mkdir -p "${TMP}/models-evil"
printf 'not a model' > "${TMP}/models-evil/sibling.gguf"
ln -s "${TMP}/outside.gguf" "${TMP}/models/link-out.gguf"
mkdir -p "${TMP}/models/subdir"
mkfifo "${TMP}/models/fifo.gguf"

start_server() {
    if curl -sS "http://127.0.0.1:${PORT}/healthz" > /dev/null 2>&1; then
        echo "FAIL  port ${PORT} is already in use; pass a free port as the second argument"
        FAILS=$((FAILS + 1))
        return 1
    fi
    "${SERVER_BIN}" --port "${PORT}" "$@" > "${TMP}/server.log" 2>&1 &
    PID=$!
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
        if curl -sS "http://127.0.0.1:${PORT}/healthz" > /dev/null 2>&1; then return 0; fi
        sleep 0.2
    done
    echo "FAIL  server did not start ($*)"; cat "${TMP}/server.log"
    FAILS=$((FAILS + 1))
    return 1
}

stop_server() {
    if [ -n "${PID}" ]; then kill "${PID}" 2>/dev/null; wait "${PID}" 2>/dev/null; fi
    PID=""
}

# post <model> -> prints "<http status> <body on one line>"
post() {
    curl -sS --max-time 10 -o "${TMP}/body" -w '%{http_code}' \
         -H 'Content-Type: application/json' \
         --data "{\"prompt\":\"hi\",\"max_tokens\":1,\"model\":\"$1\"}" \
         "http://127.0.0.1:${PORT}/generate" > "${TMP}/code" 2>/dev/null
    printf '%s %s' "$(cat "${TMP}/code")" "$(tr '\n' ' ' < "${TMP}/body")"
}

# expect_refused <label> <model>: 403, and the server never tried to open it.
expect_refused() {
    local r; r="$(post "$2")"
    case "${r}" in
        403\ *) echo "ok    refused: $1" ;;
        *)      echo "FAIL  refused: $1 -> ${r}"; FAILS=$((FAILS + 1)) ;;
    esac
}

# expect_opened <label> <model>: the server tried to open the file
# (it is not a real model, so model_open reports a format error).
expect_opened() {
    local r; r="$(post "$2")"
    case "${r}" in
        200\ *model_open:*) echo "ok    opened: $1" ;;
        *)                  echo "FAIL  opened: $1 -> ${r}"; FAILS=$((FAILS + 1)) ;;
    esac
}

echo "== no --models-dir: every model path is refused"
if start_server; then
    expect_refused "absolute path, no --models-dir" "${TMP}/outside.gguf"
    expect_refused "path inside would-be dir, no --models-dir" "${TMP}/models/inside.gguf"
    stop_server
fi

echo "== --models-dir ${TMP}/models"
if start_server --models-dir "${TMP}/models"; then
    expect_refused "absolute path outside the dir" "${TMP}/outside.gguf"
    expect_refused "../ traversal" "${TMP}/models/../outside.gguf"
    expect_refused "relative ../ traversal" "../outside.gguf"
    expect_refused "symlink pointing outside" "${TMP}/models/link-out.gguf"
    expect_refused "sibling dir sharing the prefix" "${TMP}/models-evil/sibling.gguf"
    expect_refused "missing file" "${TMP}/models/missing.gguf"
    expect_refused "directory inside the dir" "${TMP}/models/subdir"
    expect_refused "FIFO inside the dir" "${TMP}/models/fifo.gguf"
    expect_opened  "absolute path inside the dir" "${TMP}/models/inside.gguf"
    expect_opened  "name relative to the dir" "inside.gguf"
    stop_server
fi

if [ "${FAILS}" -ne 0 ]; then
    echo "server-model-path: ${FAILS} check(s) FAILED"
    exit 1
fi
echo "server-model-path: OK"
