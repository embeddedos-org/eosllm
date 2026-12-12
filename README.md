# eLLM (eAI LLM): on-device LLM inference engine

> Repository: `embeddedos-org/eLLM` (formerly `eosllm`; GitHub redirects the old
> name). Product name: **eAI LLM**. The library, header, symbols and tools keep
> the `eosllm` name. See [Naming](#naming).

[![CI](https://github.com/embeddedos-org/eLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/embeddedos-org/eLLM/actions/workflows/ci.yml)
[![CodeQL](https://github.com/embeddedos-org/eLLM/actions/workflows/codeql.yml/badge.svg)](https://github.com/embeddedos-org/eLLM/actions/workflows/codeql.yml)
[![Scorecard](https://github.com/embeddedos-org/eLLM/actions/workflows/scorecard.yml/badge.svg)](https://github.com/embeddedos-org/eLLM/actions/workflows/scorecard.yml)
[![Release](https://github.com/embeddedos-org/eLLM/actions/workflows/release.yml/badge.svg)](https://github.com/embeddedos-org/eLLM/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

eLLM is an on-device LLM inference engine written in portable ISO C99 with no
third-party runtime dependencies. It builds into one static library
(`libeosllm.a`) with a C ABI (`include/eosllm/eosllm.h`, `extern "C"` for C++
callers), plus a command-line tool and a local HTTP/SSE server that run models
entirely on the local machine.

## Status

**Experimental, early stage.** The public header reports library version
`0.1.0`, ABI `1`. Until `1.0.0`, any release may break the ABI (see
[`docs/abi.md`](docs/abi.md)). The `v3.0.x` entries in
[`CHANGELOG.md`](CHANGELOG.md) and `CITATION.cff` are synchronized
EmbeddedOS-org release tags, not the library version.

What works today ("Phase 1" in the source):

- Greedy text generation from a Llama- or Qwen2-class GGUF model on POSIX
  hosts, with scalar kernels everywhere plus AVX2 (x86_64) and NEON (aarch64)
  kernels.

Present in the tree but not functional yet (stubs that return
`EOS_E_UNSUPPORTED`, or scaffolds):

| Area | Planned / stub |
|------|----------------|
| Kernel backends | AVX-512, SVE, RVV, HVX, NPU delegate, WASM SIMD128 |
| OS shims | Zephyr, FreeRTOS, bare-metal, WASM (POSIX works; a Win32 shim exists for the release pipeline) |
| Quantization | `q2_k` (placeholder); `mixed` and `calibrated` register a name but cannot quantize/dequantize yet |
| Tokenizer | SentencePiece (only byte-level BPE works) |
| Sampling / scheduling | top-k/top-p sampling, deadline scheduler, continuous batching, paged KV cache, speculative decoding |
| Modalities | vision and audio encoders and cross-modal fusion |
| Python tools | `tools/eosllm-quant-lab` is a CLI scaffold; the Python `tools/eosllm-convert` package wraps the C `from-gguf` tool, and its `from-hf` and `calibrate` commands are stubs |

The phase plan (0-5) is summarised in
[`docs/architecture.md`](docs/architecture.md#roadmap).

## What it does

- **Model loading.** Detects the format from magic bytes. Readers exist for
  GGUF (F32, F16, Q8_0 and Q4_K tensors) and the native `.eosm` v1 format,
  which has a SHA-256 trailer that is checked before parsing
  (`src/format/`, [`docs/file_format.md`](docs/file_format.md)).
- **Format conversion.** `eosllm-convert from-gguf <in.gguf> -o <out.eosm>`
  (C tool) copies tensors byte-for-byte and keeps the Llama-style metadata keys
  it knows.
- **Quantization.** `q8_0` and `q4_k` (GGUF-compatible block layouts) and
  `q1_58` (BitNet-style ternary). The scalar kernels are the reference that the
  AVX2 and NEON kernels are tested against
  ([`docs/quant_schemes.md`](docs/quant_schemes.md)).
- **Text decoding.** Llama-class transformer decoder (`src/modality/text/`),
  byte-level BPE tokenizer, greedy scheduler, stop on the model's
  end-of-sequence token.
- **Capability reporting.** `eosllm-cli --caps` prints, as JSON, which
  kernels, quant schemes, formats, tokenizers and schedulers were compiled in
  and which CPU features were detected at runtime.
- **Local server.** `eosllm-server` binds `127.0.0.1:7777` by default and
  serves `GET /healthz`, `GET /caps` and `POST /generate` (token streaming over
  SSE) ([`docs/server.md`](docs/server.md)).
- **Editor and browser clients.** A VS Code extension that shells out to
  `eosllm-cli` (`vscode-extension/`) and a Chrome/Firefox extension that talks
  to a local `eosllm-server` (`browser-extension/`). See each directory's README
  for install and build steps.

## Where it fits in EoS

eLLM is an optional component in the Services tier of EmbeddedOS, in the
Intelligence layer alongside [eAI](https://github.com/embeddedos-org/eAI). Its
intended role is a local text backend behind eAI's text interface, kept outside
any control path. eAI and eLLM do not depend on each other today.

## Quick start

Requires a C99 compiler (`cc`, `gcc` or `clang`) and `make`.

```bash
make            # build libeosllm.a (same as 'make lib')
make tools      # build eosllm-cli, eosllm-bench, eosllm-convert, eosllm-server
make help       # list all targets
```

Run:

```bash
# Self-contained lifecycle check against an in-memory synthetic GGUF (no model file)
tools/eosllm-cli/eosllm-cli --smoke

# What was compiled in and what the CPU supports
tools/eosllm-cli/eosllm-cli --caps

# Greedy generation from a GGUF model you supply
tools/eosllm-cli/eosllm-cli --model <path.gguf> --prompt "Hello" --n 64

# Local HTTP/SSE server (127.0.0.1:7777 by default)
tools/eosllm-server/eosllm-server
tools/eosllm-server/eosllm-server --port 7878
```

The full option list, including `--stream-jsonl`, `--ctx` and `--metadata`, is
in [`docs/cli.md`](docs/cli.md).

## Test

```bash
make test           # build and run the C unit suite (tests/unit/test_runner.c)
make smoke          # CLI --smoke
make smoke-all      # all CLI smoke variants with output checks
make server-smoke   # start eosllm-server, check /healthz and /caps, plus Content-Length tests
make sanitize       # unit suite under ASan/UBSan/LeakSan
make determinism    # run the unit suite 3 times and compare output
make all-checks     # test + smoke-all + determinism + error/include checks + sanitizers + bench-diff if a baseline exists (several minutes)
make fuzz-eosm      # build the libFuzzer + ASan/UBSan harness for the .eosm reader (needs clang with libFuzzer)
make fuzz-gguf      # build the libFuzzer + ASan/UBSan harness for the GGUF reader
```

CI (`.github/workflows/ci.yml`) also runs three of the four CLI regression
scripts in `tests/cli/` (`make smoke-all` runs the fourth, `test_count_args.sh`),
`tests/server/test_content_length.sh`, and the Python suites in `tests/unit/`,
`tests/functional/`, `tests/simulation/` and `tests/performance/` with pytest.
The functional, simulation and performance Python suites test self-contained
Python models and do not call `libeosllm`.

Locally verified on an Apple Silicon (aarch64, NEON) macOS host at commit
`d15f411`: `make lib`, `make tools`, `make smoke`, `make smoke-all` and
`make server-smoke` exited 0, and `make test` reported `181/181 checks passed`.
The check count differs by host (the AVX2 checks only run on x86_64).

## Repository layout

| Path | Contents |
|------|----------|
| `include/eosllm/` | Public headers: `eosllm.h`, `model.h`, `tensor.h`, `quant.h`, `scheduler.h`, `backend.h`, `modality.h`, `os.h` |
| `src/` | Engine: `core/`, `format/` (gguf, eosm), `kernels/`, `quant/`, `sched/`, `tokenizer/`, `modality/`, `os/`, `util/` |
| `tools/` | `eosllm-cli`, `eosllm-server`, `eosllm-bench`, `eosllm-convert` (C tool plus a Python wrapper), `eosllm-quant-lab` (Python scaffold), release scripts |
| `tests/` | C unit runner, CLI and server shell tests, libFuzzer targets and seed corpora, Python suites |
| `build/` | Make configuration and toolchain files |
| `browser-extension/` | Chrome/Firefox extension (talks to `eosllm-server`) |
| `vscode-extension/` | VS Code chat extension (wraps `eosllm-cli`) |
| `docs/` | Reference documentation (below) |

The root `Dockerfile` is a generic Python service template and does not build
the engine.

## Documentation

- [`docs/architecture.md`](docs/architecture.md): module map, build flags, phase roadmap
- [`docs/abi.md`](docs/abi.md): C ABI and stability rules
- [`docs/file_format.md`](docs/file_format.md): `.eosm` v1 format
- [`docs/quant_schemes.md`](docs/quant_schemes.md): quantization schemes and kernels
- [`docs/cli.md`](docs/cli.md) and [`docs/server.md`](docs/server.md): CLI options, server routes, `--stream-jsonl` contract
- [`docs/porting.md`](docs/porting.md): adding an ISA backend, OS shim or NPU delegate
- [`docs/threat_model.md`](docs/threat_model.md): assets, attack surface, mitigations and residual risks
- [`docs/benchmarks.md`](docs/benchmarks.md): matmul microbenchmark and baselines
- [`docs/release.md`](docs/release.md): release pipeline
- [`docs/track1/`](docs/track1/): design notes for using eLLM as an OS inference service (design and spec status, not implemented features)

For LLM tooling, the docs are indexed in [`llms.txt`](llms.txt) and
concatenated in [`llms-full.txt`](llms-full.txt).

## Naming

Per the EmbeddedOS design documents, the repository is **eLLM** and the
product is **eAI LLM**. This is a naming decision only. Nothing in the build
changed:

| | |
|---|---|
| Repository | `embeddedos-org/eLLM` (was `eosllm`) |
| Library | `libeosllm.a` |
| Public header | `include/eosllm/eosllm.h` |
| C ABI | ABI 1 |
| Symbol prefix | `eos_` for public functions and types; `EOS_` and `EOSLLM_` for constants and macros |
| Tools | `eosllm-cli`, `eosllm-server`, `eosllm-bench`, `eosllm-convert` |

Renaming the library, header, symbols or tools would break existing consumers
and needs its own decision record.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) (rules, PR checklist, style, ABI
changes). Report vulnerabilities as described in [`SECURITY.md`](SECURITY.md),
not in public issues.

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2024-2026 EmbeddedOS (EoS)
Research Foundation.

Part of [embeddedos-org](https://github.com/embeddedos-org).
