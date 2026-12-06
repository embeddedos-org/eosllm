#!/bin/bash
# eosllm-cli must refuse a --n / --max-tokens / --ctx value that is not a
# whole number >= 0, and exit 2 (docs/cli.md: "Bad arguments / usage
# error"). atoi() used to turn "abc" into 0, "4k" into 4, "1e3" into 1 and
# "-1" into -1, and the run went ahead with that value.
#
# No model is needed: a bad value must be refused while the arguments are
# read, before the model is opened. A good value gets past argument parsing
# and fails later at the missing model file, with exit 1.
# Exits non-zero on any mismatch.
set -uo pipefail
cd "$(dirname "$0")/../.."

CLI=${EOSLLM_CLI:-tools/eosllm-cli/eosllm-cli}
MISSING=/nonexistent/eosllm-count-args.gguf
fail=0

expect() {  # expect <exit status> <description> <args...>
    local want=$1 what=$2 got out
    shift 2
    out=$("$CLI" --model "$MISSING" --prompt "a" "$@" 2>&1 >/dev/null)
    got=$?
    if [ "$got" -eq "$want" ]; then
        echo "PASS: $what -> exit $got"
    else
        echo "FAIL: $what -> exit $got, expected $want"
        echo "      stderr: $(echo "$out" | head -1)"
        fail=1
    fi
}

for opt in --n --max-tokens --ctx; do
    for bad in abc 4k 1e3 -1 "" " 5" +5 0x10 99999999999; do
        expect 2 "$opt '$bad'" "$opt" "$bad"
    done
    for good in 0 1 64 2048; do
        expect 1 "$opt '$good' (model missing)" "$opt" "$good"
    done
done

if [ "$fail" -ne 0 ]; then
    echo "test_count_args: FAILED"
    exit 1
fi
echo "test_count_args: OK"
