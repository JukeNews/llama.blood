// Windows compute bridge: implements the bc_* interface of metal_bridge.h on Windows.
// Uses Win32 file mapping, a persistent Win32 worker thread pool, and runtime-dispatched
// AVX2/FMA/F16C kernels with a portable scalar fallback. Zero external SDK dependencies.
#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <float.h>
#include <math.h>
#include <malloc.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "metal_bridge.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(__clang__) || defined(__GNUC__)
#include <cpuid.h>
#define BC_HAVE_X86_SIMD 1
#define BC_AVX2_TARGET __attribute__((target("avx2,fma,f16c")))
#endif
#endif

// ---- Error reporting ----

static _Thread_local char bc_err[2048];

static int32_t bc_fail(const char *msg) {
    snprintf(bc_err, sizeof bc_err, "%s", msg ? msg : "unknown error");
    return -1;
}

static int32_t bc_fail_win32(const char *what) {
    DWORD code = GetLastError();
    char sys[512];
    DWORD n = FormatMessageA(
        FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        NULL, code, 0, sys, (DWORD)sizeof sys, NULL);
    while (n > 0 && (sys[n - 1] == '\r' || sys[n - 1] == '\n' || sys[n - 1] == ' ')) sys[--n] = '\0';
    if (n > 0) snprintf(bc_err, sizeof bc_err, "%s: %s (Win32 %lu)", what, sys, (unsigned long)code);
    else snprintf(bc_err, sizeof bc_err, "%s: Win32 error %lu", what, (unsigned long)code);
    return -1;
}

uint64_t bc_last_error(uint8_t *buf, size_t len) {
    size_t n = strlen(bc_err);
    if (n > len) n = len;
    if (n > 0 && buf) memcpy(buf, bc_err, n);
    return (uint64_t)n;
}

// ---- Timing ----

static uint64_t bc_now_ns(void) {
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (uint64_t)((double)t.QuadPart * 1e9 / (double)freq.QuadPart);
}

// ---- CPU feature detection ----

#if defined(BC_HAVE_X86_SIMD)
__attribute__((target("xsave")))
static uint64_t bc_xgetbv0(void) {
    return _xgetbv(0);
}
#endif

static bool bc_has_avx2_fma_f16c(void) {
#if defined(BC_HAVE_X86_SIMD)
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, NULL) < 7) { cached = 0; return false; }
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    bool osxsave = (ecx & (1u << 27)) != 0;
    bool fma     = (ecx & (1u << 12)) != 0;
    bool f16c    = (ecx & (1u << 29)) != 0;
    if (!osxsave || !fma || !f16c) { cached = 0; return false; }
    uint64_t xcr0 = bc_xgetbv0();
    if ((xcr0 & 0x6u) != 0x6u) { cached = 0; return false; }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    bool avx2 = (ebx & (1u << 5)) != 0;
    cached = avx2 ? 1 : 0;
    return avx2;
#else
    return false;
#endif
}

// ---- IEEE-754 float16 <-> float32 ----

static inline float bc_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

static inline uint16_t bc_f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        // Round once, preserving low sticky bits at subnormal midpoints.
        uint32_t sig = mant | 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp); // 14..24
        uint32_t rounded = sig >> shift;
        uint32_t halfway = 1u << (shift - 1u);
        uint32_t remainder = sig & ((1u << shift) - 1u);
        if (remainder > halfway || (remainder == halfway && (rounded & 1u))) ++rounded;
        return (uint16_t)(sign | rounded);
    } else if (exp == 0xFF - 127 + 15) {
        if (mant == 0) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7C00u | (mant >> 13) | ((mant >> 13) == 0 ? 1u : 0u));
    } else if (exp > 30) {
        return (uint16_t)(sign | 0x7C00u);
    }
    // Round to nearest even
    uint32_t round_bit = mant & 0x00001000u;
    uint32_t sticky    = mant & 0x00000FFFu;
    uint32_t lsb       = mant & 0x00002000u;
    if (round_bit && (sticky || lsb)) {
        mant += 0x00002000u;
        if (mant & 0x00800000u) {
            mant = 0;
            exp++;
            if (exp > 30) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static inline float bc_load_half(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return bc_f16_to_f32(h);
}

static inline float bc_load_bf16(const uint8_t *p) {
    uint16_t b;
    memcpy(&b, p, 2);
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// ---- Persistent Win32 thread pool ----

#define BC_MAX_THREADS 64

typedef void (*bc_work_fn)(uint32_t tid, uint32_t n_threads, void *ctx);

typedef struct {
    HANDLE threads[BC_MAX_THREADS];
    uint32_t n_threads;
    CRITICAL_SECTION submit_lock; // Serializes a complete generation, including caller work and worker wait.
    CRITICAL_SECTION lock;
    CONDITION_VARIABLE cv_start;
    CONDITION_VARIABLE cv_done;
    bc_work_fn fn;
    void *ctx;
    uint64_t gen;
    uint32_t remaining;
    bool shutdown;
} bc_pool;

typedef struct {
    bc_pool *pool;
    uint32_t tid;
} bc_worker_arg;

static DWORD WINAPI bc_worker_main(LPVOID param) {
    bc_worker_arg *arg = (bc_worker_arg *)param;
    bc_pool *p = arg->pool;
    uint32_t tid = arg->tid;
    free(arg);
    uint64_t seen = 0;
    for (;;) {
        EnterCriticalSection(&p->lock);
        while (!p->shutdown && p->gen == seen) {
            SleepConditionVariableCS(&p->cv_start, &p->lock, INFINITE);
        }
        if (p->shutdown) {
            LeaveCriticalSection(&p->lock);
            return 0;
        }
        seen = p->gen;
        bc_work_fn fn = p->fn;
        void *ctx = p->ctx;
        uint32_t n = p->n_threads;
        LeaveCriticalSection(&p->lock);

        fn(tid, n, ctx);

        EnterCriticalSection(&p->lock);
        if (--p->remaining == 0) {
            WakeConditionVariable(&p->cv_done);
        }
        LeaveCriticalSection(&p->lock);
    }
}

static bc_pool *bc_pool_create(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    uint32_t n = si.dwNumberOfProcessors;
    const char *env = getenv("LLAMA_BLOOD_THREADS");
    if (env && *env) {
        long v = strtol(env, NULL, 10);
        if (v >= 1 && v <= BC_MAX_THREADS) n = (uint32_t)v;
    }
    if (n < 1) n = 1;
    if (n > BC_MAX_THREADS) n = BC_MAX_THREADS;

    bc_pool *p = (bc_pool *)calloc(1, sizeof *p);
    if (!p) return NULL;
    p->n_threads = n;
    InitializeCriticalSection(&p->submit_lock);
    InitializeCriticalSection(&p->lock);
    InitializeConditionVariable(&p->cv_start);
    InitializeConditionVariable(&p->cv_done);

    for (uint32_t i = 1; i < n; i++) {
        bc_worker_arg *arg = (bc_worker_arg *)malloc(sizeof *arg);
        if (!arg) { p->n_threads = i; break; }
        arg->pool = p;
        arg->tid = i;
        p->threads[i] = CreateThread(NULL, 0, bc_worker_main, arg, 0, NULL);
        if (!p->threads[i]) {
            free(arg);
            p->n_threads = i;
            break;
        }
    }
    return p;
}

static void bc_pool_destroy(bc_pool *p) {
    if (!p) return;
    // As with other handles, callers must keep p alive until submissions return.
    EnterCriticalSection(&p->lock);
    p->shutdown = true;
    WakeAllConditionVariable(&p->cv_start);
    LeaveCriticalSection(&p->lock);
    if (p->n_threads > 1) {
        WaitForMultipleObjects(p->n_threads - 1, &p->threads[1], TRUE, INFINITE);
        for (uint32_t i = 1; i < p->n_threads; i++) CloseHandle(p->threads[i]);
    }
    DeleteCriticalSection(&p->lock);
    DeleteCriticalSection(&p->submit_lock);
    free(p);
}

static void bc_pool_run(bc_pool *p, uint32_t work_items, bc_work_fn fn, void *ctx) {
    if (work_items == 0) return;
    if (!p) {
        fn(0, 1, ctx);
        return;
    }
    EnterCriticalSection(&p->submit_lock);
    if (p->n_threads <= 1 || work_items <= 1) {
        fn(0, 1, ctx);
        LeaveCriticalSection(&p->submit_lock);
        return;
    }
    uint32_t n = p->n_threads;
    EnterCriticalSection(&p->lock);
    p->fn = fn;
    p->ctx = ctx;
    p->remaining = n - 1;
    p->gen++;
    WakeAllConditionVariable(&p->cv_start);
    LeaveCriticalSection(&p->lock);

    fn(0, n, ctx);

    EnterCriticalSection(&p->lock);
    while (p->remaining > 0) {
        SleepConditionVariableCS(&p->cv_done, &p->lock, INFINITE);
    }
    LeaveCriticalSection(&p->lock);
    LeaveCriticalSection(&p->submit_lock);
}

// ---- Handle types ----

typedef enum {
    BC_OBJ_DEV = 1,
    BC_OBJ_QUEUE,
    BC_OBJ_LIB,
    BC_OBJ_BUF,
    BC_OBJ_PIPE,
    BC_OBJ_RES,
    BC_OBJ_CB,
    BC_OBJ_ENC,
} bc_obj_kind;

typedef struct {
    bc_obj_kind kind;
} bc_obj;

typedef struct {
    bc_obj base;
    bc_pool *pool;
    _Atomic uint64_t allocated;
    uint64_t total_phys;
    uint32_t page_size;
    bool use_avx2;
} bc_dev;

typedef struct {
    bc_obj base;
    bc_dev *dev;
} bc_queue;

typedef struct {
    bc_obj base;
    bc_dev *dev;
} bc_lib;

typedef struct {
    bc_obj base;
    bc_dev *dev;
    uint8_t *data;
    uint64_t len;
    bool mapped;
    HANDLE file;
    HANDLE mapping;
} bc_buf;

typedef struct {
    uint32_t rows, heads, kv_heads, head_dim, chunk;
} bc_consts;

typedef enum {
    BC_Q_Q4_0 = 0,
    BC_Q_Q4_1,
    BC_Q_Q4_K,
    BC_Q_Q6_K,
    BC_Q_Q8_0,
    BC_Q_F16,
    BC_Q_BF16,
} bc_qtype;

typedef enum {
    BC_K_EMBED = 1,
    BC_K_RMS_NORM,
    BC_K_ADD_RMS_NORM,
    BC_K_ROPE_Q,
    BC_K_ROPE_Q_SPLIT,
    BC_K_KV_STORE,
    BC_K_KV_STORE_SPLIT,
    BC_K_SWIGLU,
    BC_K_ADD,
    BC_K_ARGMAX,
    BC_K_MM_DEC,
    BC_K_MM_PRE,
    BC_K_ATTN_PREFIX,
    BC_K_ATTN_MERGE,
    BC_K_ATTN_TAIL,
    BC_K_ATTN_PREFILL,
} bc_kernel_kind;

typedef struct {
    bc_obj base;
    bc_kernel_kind kkind;
    bc_qtype qtype;
    uint32_t b_param; // B for attn_prefix/tail or rows for mm_dec
    uint32_t r_param; // heads / kv_heads
    uint32_t d_param; // head_dim
    bc_consts consts;
} bc_pipe;

typedef struct {
    bc_obj base;
} bc_res;

#define BC_MAX_SLOTS 16
#define BC_MAX_U32S  16

typedef struct {
    uint8_t kind; // 0 = unset, 1 = buf, 2 = u32s
    uint8_t *ptr;
    uint32_t u32s[BC_MAX_U32S];
    uint32_t n_u32s;
} bc_slot;

typedef struct {
    bc_pipe *pipe;
    bc_slot slots[BC_MAX_SLOTS];
    uint32_t gx, gy, gz;
    uint32_t tx, ty, tz;
} bc_dispatch;

typedef struct {
    bc_obj base;
    bc_dev *dev;
    bc_dispatch *ops;
    size_t n_ops;
    size_t cap_ops;
    uint64_t t0_ns;
    uint64_t t1_ns;
    int32_t status;
    char err_msg[256];
} bc_cb;

typedef struct {
    bc_obj base;
    bc_cb *cb;
    bc_pipe *cur_pipe;
    bc_slot cur_slots[BC_MAX_SLOTS];
} bc_enc;

// ---- Parameter structs (match common.cuh / common.metal) ----

typedef struct { uint32_t n_in, n_out, n_rows, row_bytes; } bc_mm_params;
typedef struct { uint32_t prefix_len, prefix_cap, tail_cap, agent_stride, n_prefix_parts, n_parts; float scale; uint32_t pos0; } bc_attn_params;
typedef struct { uint32_t n_rows, n_embd; float eps; } bc_norm_params;
typedef struct { uint32_t n_rows, n_heads, head_dim, head_stride; } bc_rope_params;
typedef struct { uint32_t n, n_rows, row_bytes; } bc_vec_params;

// ---- Quantization block decoders ----

static inline void bc_decode_q4_0_block(const uint8_t *b, float out[32]) {
    const float d = bc_load_half(b);
    const uint8_t *q = b + 2;
    for (uint32_t i = 0; i < 16; i++) {
        out[i]      = ((float)(q[i] & 0x0Fu) - 8.0f) * d;
        out[i + 16] = ((float)(q[i] >> 4)    - 8.0f) * d;
    }
}

static inline void bc_decode_q4_1_block(const uint8_t *b, float out[32]) {
    const float d = bc_load_half(b);
    const float m = bc_load_half(b + 2);
    const uint8_t *q = b + 4;
    for (uint32_t i = 0; i < 16; i++) {
        out[i]      = (float)(q[i] & 0x0Fu) * d + m;
        out[i + 16] = (float)(q[i] >> 4)    * d + m;
    }
}

static inline void bc_decode_q4_k_subblock(const uint8_t *b, uint32_t j, float out[32]) {
    const uint8_t *sc = b + 4;
    const uint32_t ls = j < 4 ? (sc[j] & 63u) : ((sc[j + 4] & 15u) | ((uint32_t)(sc[j - 4] >> 6) << 4));
    const uint32_t lm = j < 4 ? (sc[j + 4] & 63u) : ((uint32_t)(sc[j + 4] >> 4) | ((uint32_t)(sc[j] >> 6) << 4));
    const float d = bc_load_half(b) * (float)ls;
    const float m = bc_load_half(b + 2) * (float)lm;
    const uint32_t shift = 4u * (j & 1u);
    const uint8_t *q = b + 16 + 32 * (j / 2);
    for (uint32_t i = 0; i < 32; i++) {
        out[i] = (float)((q[i] >> shift) & 0x0Fu) * d - m;
    }
}

static inline void bc_decode_q6_k_subblock(const uint8_t *b, uint32_t sub32, float out[32]) {
    const uint32_t h = sub32 / 4;
    const uint32_t s = sub32 % 4;
    const uint32_t lshift = 4u * (s / 2);
    const uint32_t hshift = 2u * s;
    const uint8_t *lo = b + 64 * h + 32 * (s & 1u);
    const uint8_t *hi = b + 128 + 32 * h;
    const int8_t *scales = (const int8_t *)(b + 192);
    const float d0 = bc_load_half(b + 208);
    const float d_lo = d0 * (float)scales[8 * h + 2 * s];
    const float d_hi = d0 * (float)scales[8 * h + 2 * s + 1];
    for (uint32_t i = 0; i < 16; i++) {
        uint32_t c = ((uint32_t)(lo[i] >> lshift) & 0x0Fu) | (((uint32_t)(hi[i] >> hshift) & 0x03u) << 4);
        out[i] = ((float)c - 32.0f) * d_lo;
    }
    for (uint32_t i = 16; i < 32; i++) {
        uint32_t c = ((uint32_t)(lo[i] >> lshift) & 0x0Fu) | (((uint32_t)(hi[i] >> hshift) & 0x03u) << 4);
        out[i] = ((float)c - 32.0f) * d_hi;
    }
}

static inline void bc_decode_q8_0_block(const uint8_t *b, float out[32]) {
    const float d = bc_load_half(b);
    const int8_t *q = (const int8_t *)(b + 2);
    for (uint32_t i = 0; i < 32; i++) out[i] = (float)q[i] * d;
}

static inline void bc_decode_32(bc_qtype qt, const uint8_t *row, uint32_t k, float out[32]) {
    switch (qt) {
        case BC_Q_Q4_0: bc_decode_q4_0_block(row + (size_t)(k / 32) * 18, out); break;
        case BC_Q_Q4_1: bc_decode_q4_1_block(row + (size_t)(k / 32) * 20, out); break;
        case BC_Q_Q4_K: bc_decode_q4_k_subblock(row + (size_t)(k / 256) * 144, (k % 256) / 32, out); break;
        case BC_Q_Q6_K: bc_decode_q6_k_subblock(row + (size_t)(k / 256) * 210, (k % 256) / 32, out); break;
        case BC_Q_Q8_0: bc_decode_q8_0_block(row + (size_t)(k / 32) * 34, out); break;
        case BC_Q_F16: {
            const uint8_t *p = row + (size_t)k * 2;
            for (uint32_t i = 0; i < 32; i++) out[i] = bc_load_half(p + 2 * i);
            break;
        }
        case BC_Q_BF16: {
            const uint8_t *p = row + (size_t)k * 2;
            for (uint32_t i = 0; i < 32; i++) out[i] = bc_load_bf16(p + 2 * i);
            break;
        }
    }
}

// ---- AVX2 dot-product helpers ----

#if defined(BC_HAVE_X86_SIMD)
BC_AVX2_TARGET
static inline float bc_hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

BC_AVX2_TARGET
static void bc_mm_row_avx2(bc_qtype qt, const uint8_t *w_row, const float *x, float *y_col,
                           uint32_t n_in, uint32_t n_out, uint32_t n_rows) {
    // Process up to 16 rows at once so each weight block is decoded once and reused across all rows.
    for (uint32_t r0 = 0; r0 < n_rows; r0 += 16) {
        uint32_t nr = n_rows - r0;
        if (nr > 16) nr = 16;
        __m256 acc[16];
        for (uint32_t r = 0; r < nr; r++) acc[r] = _mm256_setzero_ps();

        if (qt == BC_Q_Q4_0) {
            const __m128i mask = _mm_set1_epi8(0x0F);
            const __m256i eight = _mm256_set1_epi32(8);
            const uint32_t nb = n_in / 32;
            for (uint32_t bi = 0; bi < nb; bi++) {
                const uint8_t *b = w_row + (size_t)bi * 18;
                uint16_t dh;
                memcpy(&dh, b, 2);
                __m256 d = _mm256_set1_ps(_cvtsh_ss(dh));
                __m128i qb = _mm_loadu_si128((const __m128i *)(b + 2));
                __m128i lo = _mm_and_si128(qb, mask);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(qb, 4), mask);
                __m256 w0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), eight));
                __m256 w1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), eight));
                __m256 w2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), eight));
                __m256 w3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), eight));
                uint32_t k = bi * 32;
                for (uint32_t r = 0; r < nr; r++) {
                    const float *xr = x + (size_t)(r0 + r) * n_in + k;
                    __m256 s = _mm256_mul_ps(w0, _mm256_loadu_ps(xr));
                    s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xr + 8), s);
                    s = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xr + 16), s);
                    s = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xr + 24), s);
                    acc[r] = _mm256_fmadd_ps(s, d, acc[r]);
                }
            }
        } else if (qt == BC_Q_Q8_0) {
            const uint32_t nb = n_in / 32;
            for (uint32_t bi = 0; bi < nb; bi++) {
                const uint8_t *b = w_row + (size_t)bi * 34;
                uint16_t dh;
                memcpy(&dh, b, 2);
                __m256 d = _mm256_set1_ps(_cvtsh_ss(dh));
                __m128i q0 = _mm_loadu_si128((const __m128i *)(b + 2));
                __m128i q1 = _mm_loadu_si128((const __m128i *)(b + 18));
                __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
                __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
                __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
                __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
                uint32_t k = bi * 32;
                for (uint32_t r = 0; r < nr; r++) {
                    const float *xr = x + (size_t)(r0 + r) * n_in + k;
                    __m256 s = _mm256_mul_ps(w0, _mm256_loadu_ps(xr));
                    s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xr + 8), s);
                    s = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xr + 16), s);
                    s = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xr + 24), s);
                    acc[r] = _mm256_fmadd_ps(s, d, acc[r]);
                }
            }
        } else {
            for (uint32_t k = 0; k < n_in; k += 32) {
                float wv[32];
                bc_decode_32(qt, w_row, k, wv);
                __m256 w0 = _mm256_loadu_ps(wv);
                __m256 w1 = _mm256_loadu_ps(wv + 8);
                __m256 w2 = _mm256_loadu_ps(wv + 16);
                __m256 w3 = _mm256_loadu_ps(wv + 24);
                for (uint32_t r = 0; r < nr; r++) {
                    const float *xr = x + (size_t)(r0 + r) * n_in + k;
                    __m256 a = acc[r];
                    a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xr), a);
                    a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xr + 8), a);
                    a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xr + 16), a);
                    a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xr + 24), a);
                    acc[r] = a;
                }
            }
        }
        for (uint32_t r = 0; r < nr; r++) {
            y_col[(size_t)(r0 + r) * n_out] = bc_hsum256(acc[r]);
        }
    }
}

BC_AVX2_TARGET
static float bc_dot_f32_f16_avx2(const float *q, const uint16_t *k, uint32_t d) {
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __m128i kh = _mm_loadu_si128((const __m128i *)(k + i));
        __m256 kf  = _mm256_cvtph_ps(kh);
        __m256 qf  = _mm256_loadu_ps(q + i);
        acc = _mm256_fmadd_ps(qf, kf, acc);
    }
    float s = bc_hsum256(acc);
    for (; i < d; i++) s += q[i] * bc_f16_to_f32(k[i]);
    return s;
}

BC_AVX2_TARGET
static void bc_axpy_f16_avx2(float *o, const uint16_t *v, float w, uint32_t d) {
    __m256 vw = _mm256_set1_ps(w);
    uint32_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __m128i vh = _mm_loadu_si128((const __m128i *)(v + i));
        __m256 vf  = _mm256_cvtph_ps(vh);
        __m256 of  = _mm256_loadu_ps(o + i);
        _mm256_storeu_ps(o + i, _mm256_fmadd_ps(vw, vf, of));
    }
    for (; i < d; i++) o[i] += w * bc_f16_to_f32(v[i]);
}
#endif

static void bc_mm_row_scalar(bc_qtype qt, const uint8_t *w_row, const float *x, float *y_col,
                             uint32_t n_in, uint32_t n_out, uint32_t n_rows) {
    for (uint32_t r0 = 0; r0 < n_rows; r0 += 16) {
        uint32_t nr = n_rows - r0;
        if (nr > 16) nr = 16;
        float acc[16] = {0};
        for (uint32_t k = 0; k < n_in; k += 32) {
            float wv[32];
            bc_decode_32(qt, w_row, k, wv);
            for (uint32_t r = 0; r < nr; r++) {
                const float *xr = x + (size_t)(r0 + r) * n_in + k;
                float s = acc[r];
                for (uint32_t i = 0; i < 32; i++) s += wv[i] * xr[i];
                acc[r] = s;
            }
        }
        for (uint32_t r = 0; r < nr; r++) {
            y_col[(size_t)(r0 + r) * n_out] = acc[r];
        }
    }
}

static inline float bc_dot_f32_f16(const float *q, const uint16_t *k, uint32_t d, bool use_avx2) {
#if defined(BC_HAVE_X86_SIMD)
    if (use_avx2) return bc_dot_f32_f16_avx2(q, k, d);
#else
    (void)use_avx2;
#endif
    float s = 0.0f;
    for (uint32_t i = 0; i < d; i++) s += q[i] * bc_f16_to_f32(k[i]);
    return s;
}

static inline void bc_axpy_f16(float *o, const uint16_t *v, float w, uint32_t d, bool use_avx2) {
#if defined(BC_HAVE_X86_SIMD)
    if (use_avx2) { bc_axpy_f16_avx2(o, v, w, d); return; }
#else
    (void)use_avx2;
#endif
    for (uint32_t i = 0; i < d; i++) o[i] += w * bc_f16_to_f32(v[i]);
}

// ---- Exact Cody-Waite cos/sin (matches ops.cu / NumPy 2.3) ----

static inline void bc_np_cos_sin(float x, float *out_c, float *out_s) {
    const float q = rintf(x * 0x1.45f306p-1f);
    float r = fmaf(q, -0x1.921fb0p+00f, x);
    r = fmaf(q, -0x1.5110b4p-22f, r);
    r = fmaf(q, -0x1.846988p-48f, r);
    const float r2 = r * r;
    float cp = fmaf(0x1.98e616p-16f, r2, -0x1.6c06dcp-10f);
    cp = fmaf(cp, r2, 0x1.55553cp-05f);
    cp = fmaf(cp, r2, -0x1.000000p-01f);
    cp = fmaf(cp, r2, 0x1.000000p+00f);
    float sp = fmaf(0x1.7d3bbcp-19f, r2, -0x1.a06bbap-13f);
    sp = fmaf(sp, r2, 0x1.11119ap-07f);
    sp = fmaf(sp, r2, -0x1.555556p-03f);
    sp = sp * r2;
    sp = fmaf(sp, r, r);
    const int iq = (int)q, ic = iq + 1;
    float s = (iq & 1) == 0 ? sp : cp;
    float c = (ic & 1) == 0 ? sp : cp;
    if ((iq & 2) == 2) s = -s;
    if ((ic & 2) == 2) c = -c;
    *out_c = c;
    *out_s = s;
}

// ---- Kernel execution ----

typedef struct {
    const bc_dispatch *d;
    bool use_avx2;
} bc_exec_ctx;

static void bc_work_mm(uint32_t tid, uint32_t n_threads, void *vctx) {
    const bc_exec_ctx *ctx = (const bc_exec_ctx *)vctx;
    const bc_dispatch *d = ctx->d;
    const uint8_t *w = d->slots[0].ptr;
    const float *x   = (const float *)d->slots[1].ptr;
    float *y         = (float *)d->slots[2].ptr;
    bc_mm_params p;
    memcpy(&p, d->slots[3].u32s, sizeof p);

    uint32_t chunk = (p.n_out + n_threads - 1) / n_threads;
    uint32_t o0 = tid * chunk;
    uint32_t o1 = o0 + chunk;
    if (o1 > p.n_out) o1 = p.n_out;
    bc_qtype qt = d->pipe->qtype;

    for (uint32_t o = o0; o < o1; o++) {
        const uint8_t *w_row = w + (size_t)o * p.row_bytes;
#if defined(BC_HAVE_X86_SIMD)
        if (ctx->use_avx2) {
            bc_mm_row_avx2(qt, w_row, x, y + o, p.n_in, p.n_out, p.n_rows);
            continue;
        }
#endif
        bc_mm_row_scalar(qt, w_row, x, y + o, p.n_in, p.n_out, p.n_rows);
    }
}

static void bc_run_embed(const bc_dispatch *d) {
    const uint32_t *tokens = (const uint32_t *)d->slots[0].ptr;
    const uint8_t *w       = d->slots[1].ptr;
    float *out             = (float *)d->slots[2].ptr;
    bc_vec_params p;
    memcpy(&p, d->slots[3].u32s, sizeof p);
    bc_qtype qt = d->pipe->qtype;

    for (uint32_t row = 0; row < p.n_rows; row++) {
        const uint8_t *w_row = w + (size_t)tokens[row] * p.row_bytes;
        float *o_row = out + (size_t)row * p.n;
        for (uint32_t k = 0; k < p.n; k += 32) {
            float tmp[32];
            bc_decode_32(qt, w_row, k, tmp);
            uint32_t rem = p.n - k;
            if (rem > 32) rem = 32;
            memcpy(o_row + k, tmp, rem * sizeof(float));
        }
    }
}

static void bc_run_rms_norm(const bc_dispatch *d, bool add_res) {
    float *x         = (float *)d->slots[0].ptr;
    const float *res = add_res ? (const float *)d->slots[1].ptr : NULL;
    const float *w   = (const float *)d->slots[add_res ? 2 : 1].ptr;
    float *out       = (float *)d->slots[add_res ? 3 : 2].ptr;
    bc_norm_params p;
    memcpy(&p, d->slots[add_res ? 4 : 3].u32s, sizeof p);

    for (uint32_t row = 0; row < p.n_rows; row++) {
        float *xr = x + (size_t)row * p.n_embd;
        const float *rr = res ? res + (size_t)row * p.n_embd : NULL;
        float *orow = out + (size_t)row * p.n_embd;
        double sum = 0.0;
        for (uint32_t i = 0; i < p.n_embd; i++) {
            float v = xr[i];
            if (rr) {
                v += rr[i];
                xr[i] = v;
            }
            sum += (double)v * (double)v;
        }
        float inv = 1.0f / sqrtf((float)(sum / (double)p.n_embd) + p.eps);
        for (uint32_t i = 0; i < p.n_embd; i++) {
            orow[i] = xr[i] * inv * w[i];
        }
    }
}

static void bc_run_rope_q(const bc_dispatch *d, bool split) {
    const float *q_in     = (const float *)d->slots[0].ptr;
    float *q_out          = (float *)d->slots[1].ptr;
    const float *inv_freq = (const float *)d->slots[2].ptr;
    const uint32_t *pos   = (const uint32_t *)d->slots[3].ptr;
    bc_rope_params p;
    memcpy(&p, d->slots[4].u32s, sizeof p);

    const uint32_t half_d = p.head_dim / 2;
    const uint32_t step   = split ? half_d : 1u;
    for (uint32_t row = 0; row < p.n_rows; row++) {
        const float fpos = (float)pos[row];
        for (uint32_t h = 0; h < p.n_heads; h++) {
            const size_t base = ((size_t)row * p.n_heads + h) * p.head_dim;
            for (uint32_t i = 0; i < half_d; i++) {
                float c, s;
                bc_np_cos_sin(fpos * inv_freq[i], &c, &s);
                const size_t at = base + (split ? i : 2u * i);
                const float a = q_in[at];
                const float b = q_in[at + step];
                q_out[at]        = a * c - b * s;
                q_out[at + step] = a * s + b * c;
            }
        }
    }
}

static void bc_run_kv_store(const bc_dispatch *d, bool split) {
    const float *k          = (const float *)d->slots[0].ptr;
    const float *v          = (const float *)d->slots[1].ptr;
    uint16_t *k_cache       = (uint16_t *)d->slots[2].ptr;
    uint16_t *v_cache       = (uint16_t *)d->slots[3].ptr;
    const float *inv_freq   = (const float *)d->slots[4].ptr;
    const uint32_t *pos     = (const uint32_t *)d->slots[5].ptr;
    const uint32_t *row_base = (const uint32_t *)d->slots[6].ptr;
    bc_rope_params p;
    memcpy(&p, d->slots[7].u32s, sizeof p);

    const uint32_t half_d = p.head_dim / 2;
    const uint32_t step   = split ? half_d : 1u;
    for (uint32_t row = 0; row < p.n_rows; row++) {
        const float fpos = (float)pos[row];
        const size_t rbase = (size_t)row_base[row];
        for (uint32_t g = 0; g < p.n_heads; g++) {
            const size_t sbase = ((size_t)row * p.n_heads + g) * p.head_dim;
            const size_t dbase = rbase + (size_t)g * p.head_stride;
            for (uint32_t i = 0; i < half_d; i++) {
                float c, s;
                bc_np_cos_sin(fpos * inv_freq[i], &c, &s);
                const size_t off = split ? i : 2u * i;
                const float a = k[sbase + off];
                const float b = k[sbase + off + step];
                k_cache[dbase + off]        = bc_f32_to_f16(a * c - b * s);
                k_cache[dbase + off + step] = bc_f32_to_f16(a * s + b * c);
                v_cache[dbase + off]        = bc_f32_to_f16(v[sbase + off]);
                v_cache[dbase + off + step] = bc_f32_to_f16(v[sbase + off + step]);
            }
        }
    }
}

static void bc_run_swiglu(const bc_dispatch *d) {
    const float *gate = (const float *)d->slots[0].ptr;
    const float *up   = (const float *)d->slots[1].ptr;
    float *out        = (float *)d->slots[2].ptr;
    bc_vec_params p;
    memcpy(&p, d->slots[3].u32s, sizeof p);
    for (uint32_t i = 0; i < p.n; i++) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

static void bc_run_add(const bc_dispatch *d) {
    const float *a = (const float *)d->slots[0].ptr;
    const float *b = (const float *)d->slots[1].ptr;
    float *out     = (float *)d->slots[2].ptr;
    bc_vec_params p;
    memcpy(&p, d->slots[3].u32s, sizeof p);
    for (uint32_t i = 0; i < p.n; i++) out[i] = a[i] + b[i];
}

static void bc_run_argmax(const bc_dispatch *d) {
    const float *logits = (const float *)d->slots[0].ptr;
    uint32_t *tokens    = (uint32_t *)d->slots[1].ptr;
    bc_vec_params p;
    memcpy(&p, d->slots[2].u32s, sizeof p);
    for (uint32_t r = 0; r < p.n_rows; r++) {
        const float *z = logits + (size_t)r * p.n;
        float best_v = -FLT_MAX;
        uint32_t best_i = 0xFFFFFFFFu;
        for (uint32_t i = 0; i < p.n; i++) {
            if (z[i] > best_v || (z[i] == best_v && i < best_i)) {
                best_v = z[i];
                best_i = i;
            }
        }
        tokens[r] = best_i;
    }
}

static void bc_attend_one(const float *q, const uint16_t *k, const uint16_t *v,
                          uint32_t n_tok, uint32_t D, float scale,
                          float *out_o, float *out_m, float *out_z, bool use_avx2) {
    for (uint32_t d = 0; d < D; d++) out_o[d] = 0.0f;
    if (n_tok == 0) {
        *out_m = -INFINITY;
        *out_z = 0.0f;
        return;
    }
    float m = -FLT_MAX;
    float z = 0.0f;
    for (uint32_t t = 0; t < n_tok; t++) {
        float s = bc_dot_f32_f16(q, k + (size_t)t * D, D, use_avx2) * scale;
        if (s > m) {
            float f = expf(m - s);
            z *= f;
            for (uint32_t d = 0; d < D; d++) out_o[d] *= f;
            m = s;
        }
        float w = expf(s - m);
        z += w;
        bc_axpy_f16(out_o, v + (size_t)t * D, w, D, use_avx2);
    }
    *out_m = z > 0.0f ? m : -INFINITY;
    *out_z = z;
}

static void bc_work_attn_prefix(uint32_t tid, uint32_t n_threads, void *vctx) {
    const bc_exec_ctx *ctx = (const bc_exec_ctx *)vctx;
    const bc_dispatch *d = ctx->d;
    const float *q      = (const float *)d->slots[0].ptr;
    const uint16_t *k   = (const uint16_t *)d->slots[1].ptr;
    const uint16_t *v   = (const uint16_t *)d->slots[2].ptr;
    float *part_o       = (float *)d->slots[3].ptr;
    float *part_ms      = (float *)d->slots[4].ptr;
    bc_attn_params p;
    memcpy(&p, d->slots[5].u32s, sizeof p);
    const bc_consts c = d->pipe->consts;
    const uint32_t D = c.head_dim;
    const uint32_t total_jobs = p.n_prefix_parts * c.rows * c.heads;
    const uint32_t R = c.heads / c.kv_heads;

    for (uint32_t job = tid; job < total_jobs; job += n_threads) {
        uint32_t part  = job / (c.rows * c.heads);
        uint32_t rem   = job % (c.rows * c.heads);
        uint32_t agent = rem / c.heads;
        uint32_t head  = rem % c.heads;
        uint32_t g     = head / R;

        uint32_t start = part * c.chunk;
        uint32_t n = start < p.prefix_len ? (p.prefix_len - start) : 0u;
        if (n > c.chunk) n = c.chunk;

        const size_t row = (size_t)agent * c.heads + head;
        const size_t out = (size_t)part * c.rows * c.heads + row;
        const size_t kv  = ((size_t)g * p.prefix_cap + start) * D;
        float m, z;
        bc_attend_one(q + row * D, k + kv, v + kv, n, D, p.scale, part_o + out * D, &m, &z, ctx->use_avx2);
        part_ms[out * 2]     = m;
        part_ms[out * 2 + 1] = z;
    }
}

static void bc_work_attn_tail(uint32_t tid, uint32_t n_threads, void *vctx) {
    const bc_exec_ctx *ctx = (const bc_exec_ctx *)vctx;
    const bc_dispatch *d = ctx->d;
    const float *q           = (const float *)d->slots[0].ptr;
    const uint16_t *k        = (const uint16_t *)d->slots[1].ptr;
    const uint16_t *v        = (const uint16_t *)d->slots[2].ptr;
    float *part_o            = (float *)d->slots[3].ptr;
    float *part_ms           = (float *)d->slots[4].ptr;
    bc_attn_params p;
    memcpy(&p, d->slots[5].u32s, sizeof p);
    const uint32_t *tail_len = (const uint32_t *)d->slots[6].ptr;
    const bc_consts c = d->pipe->consts;
    const uint32_t D = c.head_dim;
    const uint32_t R = c.heads / c.kv_heads;
    const uint32_t total_jobs = c.rows * c.heads;

    for (uint32_t job = tid; job < total_jobs; job += n_threads) {
        uint32_t agent = job / c.heads;
        uint32_t head  = job % c.heads;
        uint32_t g     = head / R;
        uint32_t n     = tail_len[agent];

        const size_t row = (size_t)agent * c.heads + head;
        const size_t out = (size_t)p.n_prefix_parts * c.rows * c.heads + row;
        const size_t kv  = (size_t)agent * p.agent_stride + (size_t)g * p.tail_cap * D;
        float m, z;
        bc_attend_one(q + row * D, k + kv, v + kv, n, D, p.scale, part_o + out * D, &m, &z, ctx->use_avx2);
        part_ms[out * 2]     = m;
        part_ms[out * 2 + 1] = z;
    }
}

static void bc_run_attn_merge(const bc_dispatch *d) {
    const float *part_o  = (const float *)d->slots[0].ptr;
    const float *part_ms = (const float *)d->slots[1].ptr;
    float *out           = (float *)d->slots[2].ptr;
    bc_attn_params p;
    memcpy(&p, d->slots[3].u32s, sizeof p);
    const bc_consts c = d->pipe->consts;
    const uint32_t rows = c.rows * c.heads;
    const uint32_t D    = c.head_dim;

    for (uint32_t row = 0; row < rows; row++) {
        float top = -FLT_MAX;
        for (uint32_t i = 0; i < p.n_parts; i++) {
            float m = part_ms[((size_t)i * rows + row) * 2];
            float z = part_ms[((size_t)i * rows + row) * 2 + 1];
            if (z > 0.0f && m > top) top = m;
        }
        float *orow = out + (size_t)row * D;
        for (uint32_t col = 0; col < D; col++) orow[col] = 0.0f;
        float zsum = 0.0f;
        for (uint32_t i = 0; i < p.n_parts; i++) {
            float m = part_ms[((size_t)i * rows + row) * 2];
            float z = part_ms[((size_t)i * rows + row) * 2 + 1];
            if (!(z > 0.0f)) continue;
            float f = expf(m - top);
            const float *po = part_o + ((size_t)i * rows + row) * D;
            for (uint32_t col = 0; col < D; col++) orow[col] += f * po[col];
            zsum += f * z;
        }
        float inv = zsum > 0.0f ? 1.0f / zsum : 0.0f;
        for (uint32_t col = 0; col < D; col++) orow[col] *= inv;
    }
}

static void bc_work_attn_prefill(uint32_t tid, uint32_t n_threads, void *vctx) {
    const bc_exec_ctx *ctx = (const bc_exec_ctx *)vctx;
    const bc_dispatch *d = ctx->d;
    const float *q    = (const float *)d->slots[0].ptr;
    const uint16_t *k = (const uint16_t *)d->slots[1].ptr;
    const uint16_t *v = (const uint16_t *)d->slots[2].ptr;
    float *out        = (float *)d->slots[3].ptr;
    bc_attn_params p;
    memcpy(&p, d->slots[4].u32s, sizeof p);
    const uint32_t n = d->slots[5].u32s[0];
    const bc_consts c = d->pipe->consts;
    const uint32_t D = c.head_dim;
    const uint32_t R = c.heads / c.kv_heads;
    const uint32_t total_jobs = n * c.heads;

    for (uint32_t job = tid; job < total_jobs; job += n_threads) {
        uint32_t qi   = job / c.heads;
        uint32_t head = job % c.heads;
        uint32_t g    = head / R;
        uint32_t seen = p.pos0 + qi + 1;

        const size_t row = (size_t)qi * c.heads + head;
        const size_t kv  = (size_t)g * p.prefix_cap * D;
        float *orow = out + row * D;
        float m, z;
        bc_attend_one(q + row * D, k + kv, v + kv, seen, D, p.scale, orow, &m, &z, ctx->use_avx2);
        float inv = z > 0.0f ? 1.0f / z : 0.0f;
        for (uint32_t col = 0; col < D; col++) orow[col] *= inv;
    }
}

static void bc_exec_dispatch(bc_dev *dev, const bc_dispatch *d) {
    bc_exec_ctx ctx = { .d = d, .use_avx2 = dev->use_avx2 };
    switch (d->pipe->kkind) {
        case BC_K_EMBED:          bc_run_embed(d); break;
        case BC_K_RMS_NORM:       bc_run_rms_norm(d, false); break;
        case BC_K_ADD_RMS_NORM:   bc_run_rms_norm(d, true); break;
        case BC_K_ROPE_Q:         bc_run_rope_q(d, false); break;
        case BC_K_ROPE_Q_SPLIT:   bc_run_rope_q(d, true); break;
        case BC_K_KV_STORE:       bc_run_kv_store(d, false); break;
        case BC_K_KV_STORE_SPLIT: bc_run_kv_store(d, true); break;
        case BC_K_SWIGLU:         bc_run_swiglu(d); break;
        case BC_K_ADD:            bc_run_add(d); break;
        case BC_K_ARGMAX:         bc_run_argmax(d); break;
        case BC_K_MM_DEC:
        case BC_K_MM_PRE: {
            bc_mm_params p;
            memcpy(&p, d->slots[3].u32s, sizeof p);
            bc_pool_run(dev->pool, p.n_out, bc_work_mm, &ctx);
            break;
        }
        case BC_K_ATTN_PREFIX: {
            bc_attn_params p;
            memcpy(&p, d->slots[5].u32s, sizeof p);
            bc_pool_run(dev->pool, p.n_prefix_parts * d->pipe->consts.rows * d->pipe->consts.heads,
                        bc_work_attn_prefix, &ctx);
            break;
        }
        case BC_K_ATTN_TAIL:
            bc_pool_run(dev->pool, d->pipe->consts.rows * d->pipe->consts.heads,
                        bc_work_attn_tail, &ctx);
            break;
        case BC_K_ATTN_MERGE:
            bc_run_attn_merge(d);
            break;
        case BC_K_ATTN_PREFILL: {
            uint32_t n = d->slots[5].u32s[0];
            bc_pool_run(dev->pool, n * d->pipe->consts.heads, bc_work_attn_prefill, &ctx);
            break;
        }
    }
}

// ---- Kernel name parser ----

static bool bc_parse_qtype(const char *s, size_t len, bc_qtype *out) {
    if (len == 4 && memcmp(s, "q4_0", 4) == 0) { *out = BC_Q_Q4_0; return true; }
    if (len == 4 && memcmp(s, "q4_1", 4) == 0) { *out = BC_Q_Q4_1; return true; }
    if (len == 4 && memcmp(s, "q4_K", 4) == 0) { *out = BC_Q_Q4_K; return true; }
    if (len == 4 && memcmp(s, "q6_K", 4) == 0) { *out = BC_Q_Q6_K; return true; }
    if (len == 4 && memcmp(s, "q8_0", 4) == 0) { *out = BC_Q_Q8_0; return true; }
    if (len == 3 && memcmp(s, "f16",  3) == 0) { *out = BC_Q_F16;  return true; }
    if (len == 4 && memcmp(s, "bf16", 4) == 0) { *out = BC_Q_BF16; return true; }
    return false;
}

static bool bc_parse_pipeline(const char *name, bc_pipe *pipe) {
    if (strcmp(name, "rms_norm") == 0)       { pipe->kkind = BC_K_RMS_NORM; return true; }
    if (strcmp(name, "add_rms_norm") == 0)   { pipe->kkind = BC_K_ADD_RMS_NORM; return true; }
    if (strcmp(name, "rope_q") == 0)         { pipe->kkind = BC_K_ROPE_Q; return true; }
    if (strcmp(name, "rope_q_split") == 0)   { pipe->kkind = BC_K_ROPE_Q_SPLIT; return true; }
    if (strcmp(name, "kv_store") == 0)       { pipe->kkind = BC_K_KV_STORE; return true; }
    if (strcmp(name, "kv_store_split") == 0) { pipe->kkind = BC_K_KV_STORE_SPLIT; return true; }
    if (strcmp(name, "swiglu") == 0)         { pipe->kkind = BC_K_SWIGLU; return true; }
    if (strcmp(name, "add") == 0)            { pipe->kkind = BC_K_ADD; return true; }
    if (strcmp(name, "argmax") == 0)         { pipe->kkind = BC_K_ARGMAX; return true; }
    if (strcmp(name, "attn_merge") == 0)     { pipe->kkind = BC_K_ATTN_MERGE; return true; }

    if (strncmp(name, "embed_", 6) == 0) {
        pipe->kkind = BC_K_EMBED;
        return bc_parse_qtype(name + 6, strlen(name + 6), &pipe->qtype);
    }
    if (strncmp(name, "mul_mm_pre_", 11) == 0) {
        pipe->kkind = BC_K_MM_PRE;
        return bc_parse_qtype(name + 11, strlen(name + 11), &pipe->qtype);
    }
    if (strncmp(name, "mul_mm_dec_", 11) == 0) {
        const char *rest = name + 11;
        const char *rpos = strstr(rest, "_r");
        if (!rpos) return false;
        pipe->kkind = BC_K_MM_DEC;
        if (!bc_parse_qtype(rest, (size_t)(rpos - rest), &pipe->qtype)) return false;
        unsigned long r = strtoul(rpos + 2, NULL, 10);
        if (r == 0) return false;
        pipe->b_param = (uint32_t)r;
        return true;
    }
    unsigned b = 0, r = 0, d = 0;
    if (sscanf(name, "attn_prefix_b%u_r%u_d%u", &b, &r, &d) == 3) {
        pipe->kkind = BC_K_ATTN_PREFIX;
        pipe->b_param = b; pipe->r_param = r; pipe->d_param = d;
        return true;
    }
    if (sscanf(name, "attn_tail_b%u_r%u_d%u", &b, &r, &d) == 3) {
        pipe->kkind = BC_K_ATTN_TAIL;
        pipe->b_param = b; pipe->r_param = r; pipe->d_param = d;
        return true;
    }
    if (sscanf(name, "attn_prefill_r%u_d%u", &r, &d) == 2) {
        pipe->kkind = BC_K_ATTN_PREFILL;
        pipe->r_param = r; pipe->d_param = d;
        return true;
    }
    return false;
}

// ---- UTF-8 -> UTF-16 helper ----

static wchar_t *bc_utf8_to_wide(const uint8_t *s, size_t len) {
    if (!s || len == 0 || len > 32767 || memchr(s, 0, len)) return NULL;
    int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)s, (int)len, NULL, 0);
    if (need <= 0) return NULL;
    wchar_t *w = (wchar_t *)malloc(((size_t)need + 1) * sizeof(wchar_t));
    if (!w) return NULL;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)s, (int)len, w, need) != need) {
        free(w);
        return NULL;
    }
    w[need] = L'\0';
    return w;
}

// ---- Public bc_* API ----

int32_t bc_device_open(uint64_t *out_dev, uint64_t *out_queue) {
    bc_dev *dev = (bc_dev *)calloc(1, sizeof *dev);
    bc_queue *q = (bc_queue *)calloc(1, sizeof *q);
    if (!dev || !q) { free(dev); free(q); return bc_fail("out of memory"); }

    dev->base.kind = BC_OBJ_DEV;
    dev->pool = bc_pool_create();
    if (!dev->pool) { free(dev); free(q); return bc_fail("cannot create worker thread pool"); }

    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    GlobalMemoryStatusEx(&ms);
    dev->total_phys = (uint64_t)ms.ullTotalPhys;

    SYSTEM_INFO si;
    GetSystemInfo(&si);
    dev->page_size = si.dwPageSize ? (uint32_t)si.dwPageSize : 4096u;
    dev->use_avx2 = bc_has_avx2_fma_f16c();

    q->base.kind = BC_OBJ_QUEUE;
    q->dev = dev;

    *out_dev   = (uint64_t)(uintptr_t)dev;
    *out_queue = (uint64_t)(uintptr_t)q;
    return 0;
}

uint64_t bc_device_info(uint64_t dev_h, uint32_t what) {
    bc_dev *dev = (bc_dev *)(uintptr_t)dev_h;
    if (!dev) return 0;
    switch (what) {
        case 0: return dev->total_phys;
        case 1: return (dev->total_phys * 3u) / 4u;
        case 2: return atomic_load(&dev->allocated);
        case 3: return 0;
        case 5: return dev->page_size;
        default: return 0;
    }
}

int32_t bc_map_file(uint64_t dev_h, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len) {
    bc_dev *dev = (bc_dev *)(uintptr_t)dev_h;
    if (!dev) return bc_fail("invalid device");
    wchar_t *wpath = bc_utf8_to_wide(path, path_len);
    if (!wpath) return bc_fail("invalid file path");

    HANDLE fh = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    free(wpath);
    if (fh == INVALID_HANDLE_VALUE) return bc_fail_win32("CreateFileW");

    LARGE_INTEGER sz;
    if (!GetFileSizeEx(fh, &sz) || sz.QuadPart <= 0) {
        CloseHandle(fh);
        return bc_fail("cannot stat model file");
    }

    HANDLE mh = CreateFileMappingW(fh, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!mh) {
        int32_t rc = bc_fail_win32("CreateFileMappingW");
        CloseHandle(fh);
        return rc;
    }

    void *view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        int32_t rc = bc_fail_win32("MapViewOfFile");
        CloseHandle(mh);
        CloseHandle(fh);
        return rc;
    }

    bc_buf *b = (bc_buf *)calloc(1, sizeof *b);
    if (!b) {
        UnmapViewOfFile(view);
        CloseHandle(mh);
        CloseHandle(fh);
        return bc_fail("out of memory");
    }
    b->base.kind = BC_OBJ_BUF;
    b->dev       = dev;
    b->data      = (uint8_t *)view;
    b->len       = (uint64_t)sz.QuadPart;
    b->mapped    = true;
    b->file      = fh;
    b->mapping   = mh;

    *out_buf      = (uint64_t)(uintptr_t)b;
    *out_file_len = (uint64_t)sz.QuadPart;
    return 0;
}

// Like the upstream Windows CUDA bridge, do not pretend Inkling range uploads are supported.
int32_t bc_upload_range(uint64_t dst, uint64_t dst_off, const uint8_t *path, size_t path_len, uint64_t file_off, uint64_t len) {
    (void)dst; (void)dst_off; (void)path; (void)path_len; (void)file_off; (void)len;
    return bc_fail("Inkling 2 models are not supported on Windows yet");
}

int32_t bc_buffer_new(uint64_t dev_h, uint64_t len, uint64_t *out_buf) {
    bc_dev *dev = (bc_dev *)(uintptr_t)dev_h;
    if (!dev) return bc_fail("invalid device");
    size_t alloc_len = len > 0 ? (size_t)len : 64u;
    uint8_t *mem = (uint8_t *)_aligned_malloc(alloc_len, 64);
    if (!mem) return bc_fail("buffer allocation failed");
    memset(mem, 0, alloc_len);

    bc_buf *b = (bc_buf *)calloc(1, sizeof *b);
    if (!b) { _aligned_free(mem); return bc_fail("out of memory"); }
    b->base.kind = BC_OBJ_BUF;
    b->dev       = dev;
    b->data      = mem;
    b->len       = len;
    b->mapped    = false;
    atomic_fetch_add(&dev->allocated, len);

    *out_buf = (uint64_t)(uintptr_t)b;
    return 0;
}

int32_t bc_buffer_write(uint64_t buf_h, uint64_t off, const uint8_t *src, size_t len) {
    bc_buf *b = (bc_buf *)(uintptr_t)buf_h;
    if (!b || b->mapped) return bc_fail("buffer write on invalid or read-only buffer");
    if (off > b->len || len > b->len - off) return bc_fail("buffer write out of range");
    if (len > 0) memcpy(b->data + off, src, len);
    return 0;
}

int32_t bc_buffer_read(uint64_t buf_h, uint64_t off, uint8_t *dst, size_t len) {
    bc_buf *b = (bc_buf *)(uintptr_t)buf_h;
    if (!b) return bc_fail("buffer read without a buffer");
    if (off > b->len || len > b->len - off) return bc_fail("buffer read out of range");
    if (len > 0) memcpy(dst, b->data + off, len);
    return 0;
}

int32_t bc_buffer_copy(uint64_t dst_h, uint64_t doff, uint64_t src_h, uint64_t soff, uint64_t len) {
    bc_buf *d = (bc_buf *)(uintptr_t)dst_h;
    bc_buf *s = (bc_buf *)(uintptr_t)src_h;
    if (!d || !s) return bc_fail("buffer copy without a buffer");
    if (d->mapped) return bc_fail("buffer copy into read-only buffer");
    if (doff > d->len || len > d->len - doff) return bc_fail("buffer copy out of range of the destination");
    if (soff > s->len || len > s->len - soff) return bc_fail("buffer copy out of range of the source");
    if (len > 0) memmove(d->data + doff, s->data + soff, (size_t)len);
    return 0;
}

int32_t bc_disk_free(const uint8_t *path, size_t path_len, uint64_t *out_bytes) {
    wchar_t *wpath = bc_utf8_to_wide(path, path_len);
    if (!wpath) return bc_fail("invalid path");
    ULARGE_INTEGER avail;
    BOOL ok = GetDiskFreeSpaceExW(wpath, &avail, NULL, NULL);
    free(wpath);
    if (!ok) return bc_fail_win32("GetDiskFreeSpaceExW");
    *out_bytes = (uint64_t)avail.QuadPart;
    return 0;
}

int32_t bc_library_new(uint64_t dev_h, uint64_t *out_lib) {
    bc_dev *dev = (bc_dev *)(uintptr_t)dev_h;
    if (!dev) return bc_fail("invalid device");
    bc_lib *lib = (bc_lib *)calloc(1, sizeof *lib);
    if (!lib) return bc_fail("out of memory");
    lib->base.kind = BC_OBJ_LIB;
    lib->dev = dev;
    *out_lib = (uint64_t)(uintptr_t)lib;
    return 0;
}

int32_t bc_pipeline_new(uint64_t dev_h, uint64_t lib_h, const uint8_t *name, size_t name_len,
                        const uint32_t *consts, size_t n_consts, uint64_t *out_pipe) {
    (void)dev_h; (void)lib_h;
    if (!name || name_len == 0 || name_len >= 128) return bc_fail("invalid kernel name");
    char cname[128];
    memcpy(cname, name, name_len);
    cname[name_len] = '\0';

    bc_pipe *p = (bc_pipe *)calloc(1, sizeof *p);
    if (!p) return bc_fail("out of memory");
    p->base.kind = BC_OBJ_PIPE;
    if (consts && n_consts >= 5) {
        p->consts.rows     = consts[0];
        p->consts.heads    = consts[1];
        p->consts.kv_heads = consts[2];
        p->consts.head_dim = consts[3];
        p->consts.chunk    = consts[4];
    }
    if (!bc_parse_pipeline(cname, p)) {
        free(p);
        char msg[256];
        snprintf(msg, sizeof msg, "unknown kernel: %s", cname);
        return bc_fail(msg);
    }
    *out_pipe = (uint64_t)(uintptr_t)p;
    return 0;
}

uint64_t bc_pipeline_info(uint64_t pipe_h, uint32_t what) {
    (void)pipe_h;
    switch (what) {
        case 0: return 1024;
        case 1: return 32;
        case 2: return 0;
        default: return 0;
    }
}

int32_t bc_residency_new(uint64_t dev_h, uint64_t queue_h, const uint64_t *bufs, size_t n, uint64_t *out_set) {
    (void)dev_h; (void)queue_h; (void)bufs; (void)n;
    bc_res *r = (bc_res *)calloc(1, sizeof *r);
    if (!r) return bc_fail("out of memory");
    r->base.kind = BC_OBJ_RES;
    *out_set = (uint64_t)(uintptr_t)r;
    return 0;
}

int32_t bc_cb_begin(uint64_t queue_h, uint64_t *out_cb, uint64_t *out_enc) {
    bc_queue *q = (bc_queue *)(uintptr_t)queue_h;
    if (!q || !q->dev) return bc_fail("invalid command queue");
    bc_cb *cb = (bc_cb *)calloc(1, sizeof *cb);
    bc_enc *enc = (bc_enc *)calloc(1, sizeof *enc);
    if (!cb || !enc) { free(cb); free(enc); return bc_fail("out of memory"); }
    cb->base.kind  = BC_OBJ_CB;
    cb->dev        = q->dev;
    enc->base.kind = BC_OBJ_ENC;
    enc->cb        = cb;
    *out_cb  = (uint64_t)(uintptr_t)cb;
    *out_enc = (uint64_t)(uintptr_t)enc;
    return 0;
}

int32_t bc_enc_pipeline(uint64_t enc_h, uint64_t pipe_h) {
    bc_enc *e = (bc_enc *)(uintptr_t)enc_h;
    bc_pipe *p = (bc_pipe *)(uintptr_t)pipe_h;
    if (!e || !p) return bc_fail("invalid encoder or pipeline");
    e->cur_pipe = p;
    return 0;
}

int32_t bc_enc_buffer(uint64_t enc_h, uint32_t index, uint64_t buf_h, uint64_t off) {
    bc_enc *e = (bc_enc *)(uintptr_t)enc_h;
    bc_buf *b = (bc_buf *)(uintptr_t)buf_h;
    if (!e || !b || index >= BC_MAX_SLOTS || off >= b->len) return bc_fail("bad buffer binding");
    e->cur_slots[index].kind = 1;
    e->cur_slots[index].ptr  = b->data + off;
    return 0;
}

int32_t bc_enc_u32s(uint64_t enc_h, uint32_t index, const uint32_t *src, size_t n) {
    bc_enc *e = (bc_enc *)(uintptr_t)enc_h;
    if (!e || !src || n == 0 || n > BC_MAX_U32S || index >= BC_MAX_SLOTS) return bc_fail("bad params binding");
    e->cur_slots[index].kind   = 2;
    e->cur_slots[index].n_u32s = (uint32_t)n;
    memcpy(e->cur_slots[index].u32s, src, n * sizeof(uint32_t));
    return 0;
}

int32_t bc_enc_threadgroup_mem(uint64_t enc_h, uint32_t index, uint64_t bytes) {
    (void)enc_h; (void)index;
    if (bytes % 16 != 0) return bc_fail("threadgroup memory must be a multiple of 16");
    return 0;
}

int32_t bc_enc_dispatch(uint64_t enc_h, uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t tx, uint32_t ty, uint32_t tz) {
    bc_enc *e = (bc_enc *)(uintptr_t)enc_h;
    if (!e || !e->cb || !e->cur_pipe) return bc_fail("dispatch without pipeline");
    bc_cb *cb = e->cb;
    if (cb->n_ops == cb->cap_ops) {
        size_t new_cap = cb->cap_ops ? cb->cap_ops * 2 : 64;
        bc_dispatch *next = (bc_dispatch *)realloc(cb->ops, new_cap * sizeof *next);
        if (!next) return bc_fail("out of memory");
        cb->ops = next;
        cb->cap_ops = new_cap;
    }
    bc_dispatch *op = &cb->ops[cb->n_ops++];
    op->pipe = e->cur_pipe;
    memcpy(op->slots, e->cur_slots, sizeof op->slots);
    op->gx = gx; op->gy = gy; op->gz = gz;
    op->tx = tx; op->ty = ty; op->tz = tz;
    return 0;
}

int32_t bc_enc_barrier(uint64_t enc_h) {
    (void)enc_h;
    // Dispatches execute sequentially in command order; barrier is a no-op.
    return 0;
}

int32_t bc_cb_commit(uint64_t cb_h, uint64_t enc_h) {
    bc_cb *cb = (bc_cb *)(uintptr_t)cb_h;
    bc_enc *e = (bc_enc *)(uintptr_t)enc_h;
    free(e);
    if (!cb) return bc_fail("invalid command buffer");

    cb->t0_ns = bc_now_ns();
    for (size_t i = 0; i < cb->n_ops; i++) {
        bc_exec_dispatch(cb->dev, &cb->ops[i]);
    }
    cb->t1_ns = bc_now_ns();
    cb->status = 0;
    return 0;
}

int32_t bc_cb_wait(uint64_t cb_h, uint64_t *out_gpu_start_ns, uint64_t *out_gpu_end_ns) {
    bc_cb *cb = (bc_cb *)(uintptr_t)cb_h;
    if (!cb) return bc_fail("invalid command buffer");
    if (out_gpu_start_ns) *out_gpu_start_ns = cb->t0_ns;
    if (out_gpu_end_ns)   *out_gpu_end_ns   = cb->t1_ns;
    int32_t st = cb->status;
    free(cb->ops);
    free(cb);
    return st;
}

void bc_release(uint64_t handle) {
    if (!handle) return;
    bc_obj *obj = (bc_obj *)(uintptr_t)handle;
    switch (obj->kind) {
        case BC_OBJ_DEV: {
            bc_dev *d = (bc_dev *)obj;
            bc_pool_destroy(d->pool);
            free(d);
            break;
        }
        case BC_OBJ_BUF: {
            bc_buf *b = (bc_buf *)obj;
            if (b->mapped) {
                if (b->data) UnmapViewOfFile(b->data);
                if (b->mapping) CloseHandle(b->mapping);
                if (b->file && b->file != INVALID_HANDLE_VALUE) CloseHandle(b->file);
            } else {
                if (b->dev) atomic_fetch_sub(&b->dev->allocated, b->len);
                if (b->data) _aligned_free(b->data);
            }
            free(b);
            break;
        }
        case BC_OBJ_CB: {
            bc_cb *cb = (bc_cb *)obj;
            free(cb->ops);
            free(cb);
            break;
        }
        case BC_OBJ_QUEUE:
        case BC_OBJ_LIB:
        case BC_OBJ_PIPE:
        case BC_OBJ_RES:
        case BC_OBJ_ENC:
            free(obj);
            break;
    }
}
