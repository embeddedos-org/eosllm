/*
 * tools/eosllm-cli/main.c — minimal chat / generate CLI.
 *
 *   eosllm-cli --model <path.gguf> --prompt "Hello" --n 64
 *   eosllm-cli --smoke           # in-memory synthetic-GGUF lifecycle test
 *
 * Phase 1 features: load a Llama / Qwen2 GGUF, run greedy generation
 * for N tokens, print decoded text. The --smoke mode runs the full
 * model-open + session-open + close lifecycle against an in-memory
 * synthetic GGUF — useful as an integration smoke when no real model
 * file is at hand (CI nightly, devcontainers).
 */
#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "eosllm/eosllm.h"
#include "eosllm/model.h"
#include "eosllm/os.h"

/* Internal — same convention as tools/eosllm-bench / tools/eosllm-convert. */
#include "../../src/core/internal.h"

static void usage(void) {
    fprintf(stderr,
        "Usage: eosllm-cli --model <path.gguf> --prompt \"<text>\" [--n N]\n"
        "                  [--max-tokens N] [--scheduler greedy] [--ctx N]\n"
        "                  [--stream-jsonl]\n"
        "       eosllm-cli --smoke\n"
        "       eosllm-cli --smoke --stream-jsonl\n"
        "       eosllm-cli --smoke-bad-magic\n"
        "       eosllm-cli --smoke-empty-stream\n"
        "       eosllm-cli --last-error\n"
        "       eosllm-cli --caps\n"
        "       eosllm-cli --metadata <path.gguf>\n"
        "       eosllm-cli --version\n"
        "\n"
        "Phase 1 generates greedy text from a Llama-class GGUF.\n"
        "--smoke runs the full session lifecycle against an in-memory\n"
        "synthetic GGUF (no model file required).\n"
        "--last-error triggers a known-failing call and prints both\n"
        "eos_status_str() and eos_last_error() (sanity check for\n"
        "distro packagers that the TLS path linked correctly).\n"
        "\n"
        "--stream-jsonl emits one JSON object per line on stdout:\n"
        "  {\"t\":\"<text>\",\"i\":<token_id>}                  per token\n"
        "  {\"done\":true,\"reason\":\"eos|max|user|error\",\n"
        "   \"n_tokens\":N,\"ms\":M,\"tok_per_s\":T}            terminator\n"
        "Documented as a stable contract in docs/cli.md; the VS Code\n"
        "and browser extensions parse this format.\n"
        "\n"
        "Run `make help` from the repo root for the full list of\n"
        "build / test / sanitize / smoke / benchmark / fuzz targets.\n");
}

/* ------------------------------------------------------------------ */
/* Synthetic GGUF builder (same byte-level layout as the unit-test     */
/* synthetic GGUF; duplicated here so the CLI is self-contained.)      */
/* ------------------------------------------------------------------ */

#define GGUF_MAGIC_LE  0x46554747u
#define GGUF_VER       3u
#define GGUFV_U32      4u
#define GGUFV_STRING   8u
#define GGML_F32       0u

static uint8_t  gg_buf[1024];
static size_t   gg_pos;

static int gg_put(const void *data, size_t n) {
    if (gg_pos + n > sizeof(gg_buf)) return -1;
    memcpy(gg_buf + gg_pos, data, n);
    gg_pos += n;
    return 0;
}
static int gg_u32(uint32_t v) { return gg_put(&v, 4); }
static int gg_u64(uint64_t v) { return gg_put(&v, 8); }
static int gg_lstr(const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    if (gg_u64(l) != 0) return -1;
    return gg_put(s, (size_t)l);
}

/* ------------------------------------------------------------------ */
/* Memory-backed eos_stream_t                                          */
/* ------------------------------------------------------------------ */

typedef struct {
    const uint8_t *data;
    size_t         len;
    size_t         pos;
} mem_t;

static int64_t m_read(void *o, void *buf, size_t n) {
    mem_t *m = (mem_t *)o;
    size_t a = (m->pos < m->len) ? m->len - m->pos : 0;
    size_t t = (n < a) ? n : a;
    if (t > 0) memcpy(buf, m->data + m->pos, t);
    m->pos += t;
    return (int64_t)t;
}
static int     m_seek(void *o, int64_t off) {
    mem_t *m = (mem_t *)o;
    if (off < 0 || (size_t)off > m->len) return -1;
    m->pos = (size_t)off; return 0;
}
static int64_t m_size(void *o) { return (int64_t)((mem_t *)o)->len; }
static void    m_close(void *o) { (void)o; }

static const eos_format_vt_t *find_gguf_vt(void) {
    eosi_registry_t *r = eosi_registry();
    size_t i;
    for (i = 0; i < r->n_formats; ++i) {
        if (r->formats[i] && r->formats[i]->name
            && strcmp(r->formats[i]->name, "gguf") == 0) {
            return r->formats[i];
        }
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/* Smoke mode                                                          */
/* ------------------------------------------------------------------ */

static int run_smoke(void) {
    static const float weights[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    eos_status_t s;
    eos_model_t  *m  = NULL;
    eos_session_t *ss = NULL;
    eos_session_params_t params;
    const eos_format_vt_t *vt;
    int rc = 0;

    fprintf(stdout, "[smoke] eosllm %s, ABI %d\n",
            eos_version_string(), eos_abi_version());

    s = eos_init_defaults();
    fprintf(stdout, "[smoke] init_defaults: %s\n", eos_status_str(s));
    if (s != EOS_OK) return 1;

    /* Build a minimal valid GGUF v3 in memory. */
    gg_pos = 0;
    if (gg_u32(GGUF_MAGIC_LE) != 0
     || gg_u32(GGUF_VER)      != 0
     || gg_u64(1)             != 0     /* tensor_count */
     || gg_u64(2)             != 0     /* kv_count */
     || gg_lstr("general.architecture") != 0
     || gg_u32(GGUFV_STRING)             != 0
     || gg_lstr("smoke")                 != 0
     || gg_lstr("general.alignment")     != 0
     || gg_u32(GGUFV_U32)                != 0
     || gg_u32(32)                       != 0
     || gg_lstr("x.f32")                 != 0
     || gg_u32(1)                        != 0     /* n_dims */
     || gg_u64(4)                        != 0
     || gg_u32(GGML_F32)                 != 0
     || gg_u64(0)                        != 0) {  /* tensor offset */
        fprintf(stderr, "[smoke] gguf builder overflow\n");
        return 1;
    }
    while ((gg_pos & 31u) != 0u) {
        uint8_t z = 0;
        if (gg_put(&z, 1) != 0) { fprintf(stderr, "[smoke] pad overflow\n"); return 1; }
    }
    if (gg_put(weights, sizeof(weights)) != 0) {
        fprintf(stderr, "[smoke] data overflow\n"); return 1;
    }
    fprintf(stdout, "[smoke] synthetic GGUF: %zu bytes\n", gg_pos);

    vt = find_gguf_vt();
    if (vt == NULL) {
        fprintf(stderr, "[smoke] gguf format vt not registered\n");
        return 1;
    }

    /* Open the synthetic model via the in-memory stream. */
    {
        mem_t        mst = { gg_buf, gg_pos, 0 };
        eos_stream_t st  = { &mst, m_read, m_seek, m_size, m_close };
        s = vt->open(&st, &m);
    }
    fprintf(stdout, "[smoke] model_open(synthetic): %s%s\n",
            eos_status_str(s),
            (s == EOS_OK ? " (1 tensor, 2 metadata kvs)" : ""));
    if (s != EOS_OK || m == NULL) { rc = 1; goto cleanup_model; }
    fprintf(stdout, "[smoke]   num_tensors = %zu\n", eos_model_num_tensors(m));
    {
        const char *arch = eos_model_meta_str(m, "general.architecture");
        fprintf(stdout, "[smoke]   architecture = \"%s\"\n",
                arch ? arch : "<missing>");
    }

    /* Try to open a session against the synthetic model. Expected to
     * fail at BPE open (no tokenizer.ggml.tokens metadata) — a
     * controlled, documented error path. */
    memset(&params, 0, sizeof(params));
    params.max_context = 64;
    s = eos_session_open(m, &params, &ss);
    fprintf(stdout, "[smoke] session_open(synthetic): %s "
            "(error expected: no tokenizer metadata)\n",
            eos_status_str(s));
    if (s != EOS_OK) {
        const char *e = eos_last_error();
        if (e != NULL) fprintf(stdout, "[smoke]   last_error: %s\n", e);
    }
    if (s == EOS_OK && ss != NULL) {
        eos_session_close(ss);
        ss = NULL;
    }

cleanup_model:
    eos_model_close(m);
    fprintf(stdout, "[smoke] model_close: ok\n");

    /* Open + close a NULL-model session to demonstrate the lifecycle
     * is healthy independently of a loaded model. */
    s = eos_session_open(NULL, &params, &ss);
    fprintf(stdout, "[smoke] session_open(NULL): %s\n", eos_status_str(s));
    if (s == EOS_OK && ss != NULL) {
        /* feed + step are expected to return EOS_E_UNSUPPORTED with
         * a NULL model — exercise the negative paths. */
        s = eos_session_feed(ss, EOS_MODALITY_TEXT, "hi", 2);
        fprintf(stdout, "[smoke] session_feed(NULL model): %s "
                "(EOS_E_UNSUPPORTED expected)\n", eos_status_str(s));
        {
            uint32_t tok = 0;
            s = eos_session_step(ss, &tok);
            fprintf(stdout, "[smoke] session_step(NULL model): %s "
                    "(EOS_E_UNSUPPORTED expected)\n", eos_status_str(s));
        }
        eos_session_close(ss);
        fprintf(stdout, "[smoke] session_close: ok\n");
    } else {
        rc = 1;
    }

    fprintf(stdout, "[smoke] %s\n", rc == 0 ? "OK" : "FAILED");
    return rc;
}

/* --stream-jsonl terminator for a run that fails before its first token.
 * docs/cli.md: every stream ends with exactly one terminator carrying
 * n_tokens/ms/tok_per_s; an error one also names the failing call. */
static void jsonl_error_done(const char *call, eos_status_t s) {
    fprintf(stdout, "{\"done\":true,\"reason\":\"error\",\"n_tokens\":0,"
                    "\"ms\":0,\"tok_per_s\":0,\"detail\":\"%s: %s\"}\n",
            call, eos_status_str(s));
    fflush(stdout);
}

/* Parse a count option (--n, --max-tokens, --ctx). The whole argument must
 * be a non-negative decimal integer that fits in an int; anything else
 * ("abc", "4k", "1e3", "-1", "") is a usage error. atoi() turned those
 * into 0, 4, 1 or -1 and the run went ahead with that value. */
static int parse_count(const char *opt, const char *s, int *out) {
    char *end = NULL;
    long  v;

    if (*s < '0' || *s > '9') {
        fprintf(stderr, "eosllm-cli: bad %s '%s', expected a whole number >= 0\n",
                opt, s);
        return -1;
    }
    errno = 0;
    v = strtol(s, &end, 10);
    if (errno != 0 || *end != '\0' || v > INT_MAX) {
        fprintf(stderr, "eosllm-cli: bad %s '%s', expected a whole number >= 0\n",
                opt, s);
        return -1;
    }
    *out = (int)v;
    return 0;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt     = NULL;
    const char *sched      = "greedy";
    int         n_predict  = 64;
    int         max_ctx    = 2048;
    int         smoke      = 0;
    int         smoke_bad_magic = 0;
    int         smoke_empty_stream = 0;
    int         show_last_error = 0;
    int         show_caps   = 0;
    int         show_version = 0;
    int         stream_jsonl = 0;
    int         exit_code    = 0;
    const char *meta_path   = NULL;
    int         i;
    eos_status_t s;
    eos_model_t   *m  = NULL;
    eos_session_t *ss = NULL;
    eos_session_params_t params;

    for (i = 1; i < argc; ++i) {
        if      (!strcmp(argv[i], "--model")     && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "--prompt")    && i + 1 < argc) prompt     = argv[++i];
        else if ((!strcmp(argv[i], "--n") || !strcmp(argv[i], "--max-tokens"))
                 && i + 1 < argc) {
            if (parse_count(argv[i], argv[i + 1], &n_predict) != 0) return 2;
            ++i;
        }
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) {
            if (parse_count(argv[i], argv[i + 1], &max_ctx) != 0) return 2;
            ++i;
        }
        else if (!strcmp(argv[i], "--scheduler") && i + 1 < argc) sched      = argv[++i];
        else if (!strcmp(argv[i], "--stream-jsonl"))               stream_jsonl = 1;
        else if (!strcmp(argv[i], "--smoke"))                     smoke      = 1;
        else if (!strcmp(argv[i], "--smoke-bad-magic"))           smoke_bad_magic = 1;
        else if (!strcmp(argv[i], "--smoke-empty-stream"))        smoke_empty_stream = 1;
        else if (!strcmp(argv[i], "--last-error"))                 show_last_error = 1;
        else if (!strcmp(argv[i], "--caps"))                       show_caps  = 1;
        else if (!strcmp(argv[i], "--version") || !strcmp(argv[i], "-V"))
            show_version = 1;
        else if (!strcmp(argv[i], "--metadata") && i + 1 < argc)  meta_path  = argv[++i];
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h"))
            { usage(); return 0; }
        else { usage(); return 2; }
    }

    if (smoke) {
        /* --smoke + --stream-jsonl: emit synthetic JSONL token lines so
         * the documented schema can be tested without a real model.
         * Three fake tokens then a done line. The output shape is the
         * stable contract documented in docs/cli.md. */
        if (stream_jsonl) {
            fprintf(stdout, "{\"t\":\"hi\",\"i\":1}\n");
            fprintf(stdout, "{\"t\":\" \",\"i\":2}\n");
            fprintf(stdout, "{\"t\":\"there\",\"i\":3}\n");
            fprintf(stdout, "{\"done\":true,\"reason\":\"max\","
                            "\"n_tokens\":3,\"ms\":0,\"tok_per_s\":0}\n");
            return 0;
        }
        return run_smoke();
    }

    if (show_version) {
        /* Single line, machine-parseable. Common packager request. */
        fprintf(stdout, "eosllm %s abi=%d\n",
                eos_version_string(), eos_abi_version());
        return 0;
    }

    if (smoke_empty_stream) {
        /* Negative-path: 0-byte stream. Reader should reject at the
         * 4-byte magic read. */
        const eos_format_vt_t *vt;
        eos_status_t rc = eos_init_defaults();
        if (rc != EOS_OK) {
            fprintf(stderr, "init: %s\n", eos_status_str(rc)); return 1;
        }
        vt = find_gguf_vt();
        if (vt == NULL) { fprintf(stderr, "gguf vt not registered\n"); return 1; }
        {
            mem_t        mst = { (const uint8_t *)"", 0, 0 };
            eos_stream_t st  = { &mst, m_read, m_seek, m_size, m_close };
            eos_model_t *bm  = NULL;
            const char  *e;
            rc = vt->probe(&st);
            fprintf(stdout, "probe(empty):     %s\n", eos_status_str(rc));
            (void)st.seek(&mst, 0);
            rc = vt->open(&st, &bm);
            e  = eos_last_error();
            fprintf(stdout, "open(empty):      %s\n", eos_status_str(rc));
            fprintf(stdout, "last_error:       %s\n", e ? e : "(null)");
            if (bm != NULL) eos_model_close(bm);
            return (rc == EOS_OK) ? 1 : 0;
        }
    }

    if (show_caps) {
        eos_caps_t c;
        eos_status_t init_rc = eos_init_defaults();
        if (init_rc != EOS_OK) {
            fprintf(stderr, "init: %s\n", eos_status_str(init_rc)); return 1;
        }
        if (eos_caps(&c) != EOS_OK) {
            fprintf(stderr, "eos_caps failed\n"); return 1;
        }
        fprintf(stdout, "{\n");
        fprintf(stdout, "  \"library_version\": \"%s\",\n", eos_version_string());
        fprintf(stdout, "  \"abi_version\": %d,\n",          eos_abi_version());
        fprintf(stdout, "  \"compile_time\": {\n");
        fprintf(stdout, "    \"posix\": %u, \"zephyr\": %u, \"freertos\": %u, \"baremetal\": %u,\n",
                c.have_posix, c.have_zephyr, c.have_freertos, c.have_baremetal);
        fprintf(stdout, "    \"threads\": %u,\n", c.have_threads);
        fprintf(stdout, "    \"kernels\": { \"scalar\": %u, \"avx2\": %u, \"avx512\": %u, "
                "\"neon\": %u, \"sve\": %u, \"rvv\": %u, \"hvx\": %u, \"npu\": %u },\n",
                c.have_k_scalar, c.have_k_avx2, c.have_k_avx512, c.have_k_neon,
                c.have_k_sve, c.have_k_rvv, c.have_k_hvx, c.have_k_npu);
        fprintf(stdout, "    \"quants\": { \"q8_0\": %u, \"q4_k\": %u, \"q2_k\": %u, "
                "\"q1_58\": %u, \"mixed\": %u, \"calibrated\": %u },\n",
                c.have_q_q8_0, c.have_q_q4_k, c.have_q_q2_k,
                c.have_q_q1_58, c.have_q_mixed, c.have_q_calibrtd);
        fprintf(stdout, "    \"modalities\": { \"text\": %u, \"vision\": %u, \"audio\": %u },\n",
                c.have_m_text, c.have_m_vision, c.have_m_audio);
        fprintf(stdout, "    \"tokenizers\": { \"bpe\": %u, \"spm\": %u },\n",
                c.have_t_bpe, c.have_t_spm);
        fprintf(stdout, "    \"formats\": { \"eosm\": %u, \"gguf\": %u },\n",
                c.have_f_eosm, c.have_f_gguf);
        fprintf(stdout, "    \"schedulers\": { \"greedy\": %u, \"deadline\": %u, \"batched\": %u }\n",
                c.have_s_greedy, c.have_s_deadline, c.have_s_batched);
        fprintf(stdout, "  },\n");
        fprintf(stdout, "  \"runtime_bits\": {\n");
        fprintf(stdout, "    \"avx2\":   %u,\n", (c.runtime_bits & EOS_CAPS_RT_AVX2)   ? 1u : 0u);
        fprintf(stdout, "    \"avx512\": %u,\n", (c.runtime_bits & EOS_CAPS_RT_AVX512) ? 1u : 0u);
        fprintf(stdout, "    \"neon\":   %u,\n", (c.runtime_bits & EOS_CAPS_RT_NEON)   ? 1u : 0u);
        fprintf(stdout, "    \"sve\":    %u,\n", (c.runtime_bits & EOS_CAPS_RT_SVE)    ? 1u : 0u);
        fprintf(stdout, "    \"rvv\":    %u,\n", (c.runtime_bits & EOS_CAPS_RT_RVV)    ? 1u : 0u);
        fprintf(stdout, "    \"hvx\":    %u,\n", (c.runtime_bits & EOS_CAPS_RT_HVX)    ? 1u : 0u);
        fprintf(stdout, "    \"npu\":    %u\n",  (c.runtime_bits & EOS_CAPS_RT_NPU)    ? 1u : 0u);
        fprintf(stdout, "  },\n");
        fprintf(stdout, "  \"eosm_max_version\": %u\n", c.eosm_max_version);
        fprintf(stdout, "}\n");
        return 0;
    }

    if (meta_path != NULL) {
        /* AZ: dump every known metadata key from a real GGUF as JSON.
         * Pure pass-through of public ABI accessors — proves the
         * surface is sufficient for tooling without engine internals. */
        eos_model_t *mm = NULL;
        eos_status_t rc = eos_init_defaults();
        if (rc != EOS_OK) { fprintf(stderr, "init: %s\n", eos_status_str(rc)); return 1; }
        rc = eos_model_open(meta_path, &mm);
        if (rc != EOS_OK) {
            fprintf(stderr, "open(%s): %s — %s\n", meta_path, eos_status_str(rc),
                    eos_last_error() ? eos_last_error() : "(no context)");
            return 1;
        }
        fprintf(stdout, "{\n  \"path\": \"%s\",\n  \"num_tensors\": %zu,\n  \"metadata\": {\n",
                meta_path, eos_model_num_tensors(mm));
        {
            /* Walk a fixed list of well-known Llama / Qwen / generic
             * keys. Each accessor is the public eos_model_meta_*; if
             * the key is missing the reader returns NULL/EOS_E_NOT_FOUND
             * and we skip it. Output is JSON. */
            static const char *str_keys[] = {
                "general.architecture", "general.name", "general.author",
                "general.license", "general.url",
                "tokenizer.ggml.model", "tokenizer.ggml.pre",
                NULL,
            };
            /* general.file_type is a uint32 in GGUF, not a string. */
            static const char *u64_keys[] = {
                "general.alignment", "general.quantization_version",
                "general.file_type",
                "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
                "tokenizer.ggml.unknown_token_id", "tokenizer.ggml.padding_token_id",
                NULL,
            };
            int first = 1;
            const char **k;
            for (k = str_keys; *k != NULL; ++k) {
                const char *v = eos_model_meta_str(mm, *k);
                if (v == NULL) continue;
                if (!first) fprintf(stdout, ",\n");
                fprintf(stdout, "    \"%s\": \"%s\"", *k, v);
                first = 0;
            }
            for (k = u64_keys; *k != NULL; ++k) {
                uint64_t v = 0;
                if (eos_model_meta_u64(mm, *k, &v) != EOS_OK) continue;
                if (!first) fprintf(stdout, ",\n");
                fprintf(stdout, "    \"%s\": %llu", *k, (unsigned long long)v);
                first = 0;
            }
            fprintf(stdout, "\n  }\n}\n");
        }
        eos_model_close(mm);
        return 0;
    }

    if (smoke_bad_magic) {
        /* Demonstrate the GGUF reader's negative path through the CLI:
         * craft a 4-byte stream with magic "XXXX", feed it via the
         * registered format vt, surface status + last_error. */
        static const uint8_t bad_magic[4] = { 'X', 'X', 'X', 'X' };
        const eos_format_vt_t *vt;
        eos_status_t rc = eos_init_defaults();
        if (rc != EOS_OK) {
            fprintf(stderr, "init: %s\n", eos_status_str(rc)); return 1;
        }
        vt = find_gguf_vt();
        if (vt == NULL) {
            fprintf(stderr, "gguf vt not registered\n"); return 1;
        }
        {
            mem_t        mst = { bad_magic, sizeof(bad_magic), 0 };
            eos_stream_t st  = { &mst, m_read, m_seek, m_size, m_close };
            eos_model_t *bm  = NULL;
            const char  *e;
            rc = vt->probe(&st);
            fprintf(stdout, "probe(bad-magic): %s\n", eos_status_str(rc));
            (void)st.seek(&mst, 0);
            rc = vt->open(&st, &bm);
            e  = eos_last_error();
            fprintf(stdout, "open(bad-magic):  %s\n", eos_status_str(rc));
            fprintf(stdout, "last_error:       %s\n", e ? e : "(null)");
            if (bm != NULL) eos_model_close(bm);
            return (rc == EOS_OK) ? 1 : 0;
        }
    }

    if (show_last_error) {
        /* Sanity check for packagers: trigger a guaranteed-failing
         * call, then surface eos_last_error() to confirm the TLS
         * + EOSI_LOG_ERROR wiring is intact. */
        eos_model_t *dummy = NULL;
        const char *e;
        s = eos_init_defaults();
        if (s != EOS_OK) {
            fprintf(stderr, "init: %s\n", eos_status_str(s));
            return 1;
        }
        s = eos_model_open("/eosllm/no-such-file.gguf", &dummy);
        e = eos_last_error();
        fprintf(stdout, "status:     %s\n", eos_status_str(s));
        fprintf(stdout, "last_error: %s\n", e ? e : "(null)");
        return (s == EOS_OK || e == NULL) ? 1 : 0;
    }

    if (model_path == NULL || prompt == NULL) { usage(); return 2; }

    s = eos_init_defaults();
    if (s != EOS_OK) {
        if (stream_jsonl) jsonl_error_done("init", s);
        fprintf(stderr, "init: %s\n", eos_status_str(s));
        return 1;
    }

    s = eos_model_open(model_path, &m);
    if (s != EOS_OK) {
        if (stream_jsonl) jsonl_error_done("model_open", s);
        fprintf(stderr, "open model: %s\n", eos_status_str(s));
        return 1;
    }

    memset(&params, 0, sizeof(params));
    params.max_context = (uint32_t)max_ctx;
    params.scheduler   = sched;

    s = eos_session_open(m, &params, &ss);
    if (s != EOS_OK) {
        if (stream_jsonl) jsonl_error_done("session_open", s);
        fprintf(stderr, "open session: %s\n", eos_status_str(s));
        eos_model_close(m); return 1;
    }

    s = eos_session_feed(ss, EOS_MODALITY_TEXT, prompt, strlen(prompt));
    if (s != EOS_OK) {
        if (stream_jsonl) {
            jsonl_error_done("feed", s);
        } else {
            fprintf(stderr, "feed: %s\n", eos_status_str(s));
        }
        eos_session_close(ss); eos_model_close(m); return 1;
    }

    if (!stream_jsonl) {
        fputs(prompt, stdout);
        fflush(stdout);
    }

    {
        int n_emitted = 0;
        const char *reason = "max";
        /* The greedy scheduler returns the end-of-sequence id like any
         * other token, so the stop is decided here. A model without
         * tokenizer.ggml.eos_token_id runs to --n as before. */
        uint64_t eos_id = 0;
        int      have_eos =
            (eos_model_meta_u64(m, "tokenizer.ggml.eos_token_id", &eos_id) == EOS_OK);
        for (i = 0; i < n_predict; ++i) {
            uint32_t tok;
            char     buf[64];
            size_t   len = sizeof(buf);
            s = eos_session_step(ss, &tok);
            if (s != EOS_OK) {
                reason = (s == EOS_E_DEADLINE) ? "user" : "error";
                /* docs/cli.md: a failed generation is an engine failure. */
                if (s != EOS_E_DEADLINE) exit_code = 1;
                if (!stream_jsonl) fprintf(stderr, "\nstep: %s\n", eos_status_str(s));
                break;
            }
            if (have_eos && (uint64_t)tok == eos_id) {
                reason = "eos";
                break;
            }
            s = eos_session_decode(ss, &tok, 1, buf, &len);
            if (s == EOS_OK && len <= sizeof(buf)) {
                if (stream_jsonl) {
                    /* Emit one line per token: minimal JSON-encoded text
                     * + token id. Escapes ", \, control bytes. */
                    char enc[256];
                    size_t w = 0, k;
                    for (k = 0; k < len && w < sizeof(enc) - 6; ++k) {
                        unsigned char c = (unsigned char)buf[k];
                        if (c == '"' || c == '\\') { enc[w++] = '\\'; enc[w++] = (char)c; }
                        else if (c == '\n') { enc[w++] = '\\'; enc[w++] = 'n'; }
                        else if (c == '\r') { enc[w++] = '\\'; enc[w++] = 'r'; }
                        else if (c == '\t') { enc[w++] = '\\'; enc[w++] = 't'; }
                        else if (c < 0x20)  { /* drop other control bytes */ }
                        else                { enc[w++] = (char)c; }
                    }
                    enc[w] = '\0';
                    fprintf(stdout, "{\"t\":\"%s\",\"i\":%u}\n",
                            enc, (unsigned)tok);
                    fflush(stdout);
                } else {
                    fwrite(buf, 1, len, stdout);
                    fflush(stdout);
                }
                n_emitted++;
            }
        }
        if (stream_jsonl) {
            fprintf(stdout, "{\"done\":true,\"reason\":\"%s\","
                            "\"n_tokens\":%d,\"ms\":0,\"tok_per_s\":0}\n",
                    reason, n_emitted);
            fflush(stdout);
        } else {
            fputc('\n', stdout);
        }
    }

    eos_session_close(ss);
    eos_model_close(m);
    return exit_code;
}
