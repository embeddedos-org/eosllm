#!/bin/bash
# eosllm-server must never crash on a malformed Content-Length (#41):
# "Content-Length: -1" used to flow through atoi() into a (size_t) cast
# (SIZE_MAX), and handle_generate() then read out of bounds -> SIGSEGV.
# Malformed values get 400, values over the 64 KiB request cap get 413,
# a declared body that never fully arrives gets 400, and the server
# stays alive for the next request. A valid request still gets its
# 200 SSE stream.
#
# Raw sockets (python3 stdlib) are used because curl rewrites
# Content-Length from the body it sends. Exits non-zero on any mismatch.
# Run in CI (ci.yml) and from `make server-smoke`.
set -uo pipefail
cd "$(dirname "$0")/../.."

SERVER=${EOSLLM_SERVER:-tools/eosllm-server/eosllm-server}
PORT=${EOSLLM_TEST_PORT:-7793}
fail=0

"$SERVER" --port "$PORT" >/tmp/eosllm-server-content-length.log 2>&1 &
srv=$!
trap 'kill $srv 2>/dev/null || true' EXIT

# Wait for the server to listen (a bare connect is a no-op request:
# serve_one sees EOF and returns).
for _ in 1 2 3 4 5 6 7 8 9 10; do
  if python3 -c "import socket; socket.create_connection(('127.0.0.1', $PORT), timeout=0.5).close()" 2>/dev/null; then break; fi
  sleep 0.2
done

# alive: the server answers /healthz with 200. (kill -0 cannot tell a
# crashed server from a live one: a SIGSEGV'd child stays a zombie
# until reaped, so a dead server still answers kill -0.)
alive() {
  python3 -c "
import socket, sys
try:
    s = socket.create_connection(('127.0.0.1', $PORT), timeout=1)
    s.sendall(b'GET /healthz HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n')
    s.shutdown(socket.SHUT_WR)
    data = s.recv(100)
    s.close()
    sys.exit(0 if data.startswith(b'HTTP/1.1 200') else 1)
except OSError:
    sys.exit(1)
"
}

# raw_request: send the request bytes on stdin, half-close, read to EOF,
# print "<status> <done|nodone>". The status is empty when the server
# dies mid-request (the #41 crash) or is already dead. The python
# program comes via -c so stdin stays the request pipe.
raw_request() {
  python3 -c '
import socket, sys
port = int(sys.argv[1])
req = sys.stdin.buffer.read()
try:
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
except OSError:
    print(" nodone")
    sys.exit(0)
s.sendall(req)
s.shutdown(socket.SHUT_WR)
buf = b""
try:
    while True:
        chunk = s.recv(4096)
        if not chunk:
            break
        buf += chunk
except OSError:
    pass
s.close()
status = ""
if buf.startswith(b"HTTP/1.1 "):
    status = buf.split(b" ", 2)[1].decode("ascii", "replace")
print(status, "done" if b"event: done" in buf else "nodone")
' "$PORT"
}

expect() {  # expect <label> <want-status> <content-length> <body>
  # NOTE: the request is assembled with a pipeline, never with $(...)
  # around the head: command substitution strips the trailing \n of
  # the head's final CRLF, which would delete the blank line that
  # terminates the headers and the server would see no request at all.
  local label=$1 want=$2 cl=$3 body=$4 got status
  got=$( { req_head "$cl"; printf '%s' "$body"; } | raw_request )
  status=${got%% *}
  if [ "$status" = "$want" ]; then
    echo "PASS: $label -> $status"
  else
    echo "FAIL: $label -> ${status:-<no response, server died?>}, expected $want"
    fail=1
  fi
  # Once the server is dead every later case is an artifact of the
  # dead server, so stop here with a clear message.
  if ! alive; then
    echo "FAIL: server died after $label"
    echo "test_content_length: FAILED"
    cat /tmp/eosllm-server-content-length.log
    exit 1
  fi
}

req_head() {  # head <content-length-value> -> request head with that value
  printf 'POST /generate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %s\r\nConnection: close\r\n\r\n' "$1"
}

# 1. The #41 crash: negative Content-Length must be a 400, not a SIGSEGV.
expect "Content-Length: -1" 400 "-1" '{"prompt":"hi"}'
# 2. Non-numeric value.
expect "Content-Length: abc" 400 "abc" '{"prompt":"hi"}'
# 3. Trailing junk after the digits.
expect "Content-Length: 12x" 400 "12x" '{"prompt":"hi"}'
# 4. Over the 64 KiB request cap.
expect "Content-Length: 99999999" 413 "99999999" ""
# 5. Overflows a long: well-formed but over the cap, so still 413.
expect "Content-Length: huge" 413 "99999999999999999999" ""
# 6. Declared body never fully arrives (client closes early).
expect "Content-Length: 100, short body" 400 "100" '{"prompt":"hi"}'

# 7. Valid request still works: 200 SSE stream ending in a done event.
body='{"prompt":"hi"}'
got=$( { req_head "${#body}"; printf '%s' "$body"; } | raw_request )
if [ "$got" = "200 done" ]; then
  echo "PASS: valid request -> 200 + done event"
else
  echo "FAIL: valid request -> '$got', expected '200 done'"
  fail=1
fi
if ! alive; then echo "FAIL: server died after valid request"; fail=1; fi

# 8. A sloppy max_tokens ("4k") no longer parses as 4: the strict
# json_parse_int rejects it and the handler falls back to the default,
# so the request still succeeds instead of crashing or misbehaving.
body='{"prompt":"hi","max_tokens":"4k"}'
got=$( { req_head "${#body}"; printf '%s' "$body"; } | raw_request )
if [ "$got" = "200 done" ]; then
  echo "PASS: max_tokens \"4k\" -> 200 + done event (defaulted)"
else
  echo "FAIL: max_tokens \"4k\" -> '$got', expected '200 done'"
  fail=1
fi

if [ "$fail" -ne 0 ]; then
  echo "test_content_length: FAILED"
  cat /tmp/eosllm-server-content-length.log
  exit 1
fi
echo "test_content_length: OK"
