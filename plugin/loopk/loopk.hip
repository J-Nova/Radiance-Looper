/* plugin/loopk/loopk.hip -- loop_entry_pre and loop_scale_cols on the card (gfx12).
 *
 * loop_entry_pre: one block of 256 threads a (row, stream). Thread t sums the squares of elements
 * t, t + 256, ... of the stream for both inputs; the 256 partials are combined in LDS by halving
 * strides; then each thread writes its elements. Every element of `m` is read into a register by
 * the thread that later writes that element of `h`, and nothing is written before the block's
 * reductions are done, so `h` may alias `m`. Built with -ffp-contract=off (rad_add_plugin), and
 * ref_loopk.cpp takes the sums in the same order, so the host row gives the same bytes.
 *
 * loop_scale_cols: one thread an element, 256 a block.
 *
 * loop_lora_site, loop_expand: see the kernels below.
 *
 * Chained forms (RadKernelChainFn, abi/rad_abi.h): every kernel has a second entry, named
 * r4dchain_*, whose blocks wait for the launches in front on the queue's counter before their
 * first read (r4d_chain_wait, which also empties the scalar data cache behind its acquire) and
 * add one each after their last write (r4d_chain_done), so the engine can drop the packet
 * processor's barrier between this launch and its neighbours. The launch takes the chained form
 * where the engine resolved the row with `chain` = 1 and the step has at most 64 rows. Every block
 * reaches the add exactly once: no body returns early.
 *
 * No hostcall, no dynamic stack, static LDS only (docs/PLUGIN.md section 5).
 */
#include "loopk.h"
#include "../../libr4d/r4d_chain.h"

#include <hip/hip_runtime.h>

namespace {

constexpr uint32_t kThreads = 256;

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
/* rad_f32_to_bf16: round to nearest even, a NaN forced quiet. */
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct EntryArgs {
    const uint16_t* anchor;
    const uint16_t* m;
    const float*    w_s;
    const float*    gs;
    uint16_t*       cat;
    uint16_t*       h;
    uint32_t n, hc;
    uint32_t a_ld, m_ld, cat_ld, h_ld;
    float    eps;
};

template <bool CHAIN>
__device__ __forceinline__ void entry_body(const EntryArgs& P, float* sa, float* sm) {
    if (CHAIN) r4d_chain_wait();
    const uint32_t t = threadIdx.x;
    const uint32_t s = blockIdx.x, row = blockIdx.y;
    const uint32_t D = P.n * P.hc;
    const uint16_t* ar = P.anchor + (size_t)row * P.a_ld + (size_t)s * P.n;
    const uint16_t* mr = P.m + (size_t)row * P.m_ld + (size_t)s * P.n;

    float acc_a = 0.0f, acc_m = 0.0f;
    for (uint32_t k = t; k < P.n; k += kThreads) {
        const float av = bf2f(ar[k]);
        const float mv = bf2f(mr[k]);
        acc_a = acc_a + av * av;
        acc_m = acc_m + mv * mv;
    }
    sa[t] = acc_a;
    sm[t] = acc_m;
    __syncthreads();
    for (uint32_t st = kThreads / 2; st > 0; st >>= 1) {
        if (t < st) {
            sa[t] = sa[t] + sa[t + st];
            sm[t] = sm[t] + sm[t + st];
        }
        __syncthreads();
    }
    const float inv_n = 1.0f / (float)P.n;
    const float rms_a = sqrtf(sa[0] * inv_n + P.eps);
    const float rms_m = sqrtf(sm[0] * inv_n + P.eps);
    const float ia = 1.0f / rms_a, im = 1.0f / rms_m;

    uint16_t* cr = P.cat + (size_t)row * P.cat_ld;
    uint16_t* hr = P.h + (size_t)row * P.h_ld;
    const float* ws = P.w_s + (size_t)s * P.n;
    const float* gs = P.gs + (size_t)s * P.n;
    for (uint32_t k = t; k < P.n; k += kThreads) {
        const float av = bf2f(ar[k]);
        const float mv = bf2f(mr[k]);
        const float u = mv * im;
        const uint32_t g = s * P.n + k;
        cr[g] = f2bf(u);
        cr[D + g] = f2bf(av * ia);
        const float s_hat = (u * ws[k]) * rms_a;
        hr[g] = f2bf(av + gs[k] * (s_hat - av));
    }
    if (CHAIN) r4d_chain_done();
}
__global__ __launch_bounds__(256) void loopk_entry_pre_kernel(EntryArgs P) {
    __shared__ float sa[kThreads];
    __shared__ float sm[kThreads];
    entry_body<false>(P, sa, sm);
}
__global__ __launch_bounds__(256) void r4dchain_loopk_entry_pre(EntryArgs P) {
    __shared__ float sa[kThreads];
    __shared__ float sm[kThreads];
    entry_body<true>(P, sa, sm);
}

/* loop_row_norm: one block of 256 threads a row, the same reduction as entry_pre's two sums. */
struct NormArgs {
    const uint16_t* h;
    const uint16_t* anchor;
    float*          out;
    uint32_t n, h_ld, a_ld;
};

template <bool CHAIN>
__device__ __forceinline__ void norm_body(const NormArgs& P, float* sd, float* sa) {
    if (CHAIN) r4d_chain_wait();
    const uint32_t t = threadIdx.x;
    const uint32_t row = blockIdx.x;
    const uint16_t* hr = P.h + (size_t)row * P.h_ld;
    const uint16_t* ar = P.anchor + (size_t)row * P.a_ld;

    float acc_d = 0.0f, acc_a = 0.0f;
    for (uint32_t k = t; k < P.n; k += kThreads) {
        const float hv = bf2f(hr[k]);
        const float av = bf2f(ar[k]);
        const float d = hv - av;
        acc_d = acc_d + d * d;
        acc_a = acc_a + av * av;
    }
    sd[t] = acc_d;
    sa[t] = acc_a;
    __syncthreads();
    for (uint32_t st = kThreads / 2; st > 0; st >>= 1) {
        if (t < st) {
            sd[t] = sd[t] + sd[t + st];
            sa[t] = sa[t] + sa[t + st];
        }
        __syncthreads();
    }
    if (t == 0) {
        P.out[(size_t)row * 2] = sd[0];
        P.out[(size_t)row * 2 + 1] = sa[0];
    }
    if (CHAIN) r4d_chain_done();
}
__global__ __launch_bounds__(256) void loopk_row_norm_kernel(NormArgs P) {
    __shared__ float sd[kThreads];
    __shared__ float sa[kThreads];
    norm_body<false>(P, sd, sa);
}
__global__ __launch_bounds__(256) void r4dchain_loopk_row_norm(NormArgs P) {
    __shared__ float sd[kThreads];
    __shared__ float sa[kThreads];
    norm_body<true>(P, sd, sa);
}

struct ScaleArgs {
    const uint16_t* x;
    const float*    scale;
    uint16_t*       y;
    uint32_t n, x_ld, y_ld;
};

template <bool CHAIN>
__device__ __forceinline__ void scale_body(const ScaleArgs& P) {
    if (CHAIN) r4d_chain_wait();
    const uint32_t k = blockIdx.x * kThreads + threadIdx.x;
    if (k < P.n) {
        const uint32_t row = blockIdx.y;
        const uint16_t v = P.x[(size_t)row * P.x_ld + k];
        P.y[(size_t)row * P.y_ld + k] = P.scale ? f2bf(bf2f(v) * P.scale[k]) : v;
    }
    if (CHAIN) r4d_chain_done();
}
__global__ __launch_bounds__(256) void loopk_scale_cols_kernel(ScaleArgs P) { scale_body<false>(P); }
__global__ __launch_bounds__(256) void r4dchain_loopk_scale_cols(ScaleArgs P) { scale_body<true>(P); }


/* ---------------------------------------------------------------- loop_lora_site
 *
 * One launch for a LoRA site at a decode step's height: one block of 1,024 threads a row takes
 * t = A x into LDS, then every output's y += B t.
 *
 * Phase 1: thread tid owns partial (j = tid / S, s = tid % S) of t[j]: the sum, in order, of
 * A[j, k] * x[k] over the s-th of S equal runs of k. The S partials of a j are combined in LDS by
 * halving strides.
 * Phase 2: thread tid owns elements n = tid, tid + 1,024, ... of every output; each is one sum in
 * order over the `r` columns of B's row n against t[j0 .. j0 + r), j0 by the output's segment
 * table (a stacked site's outputs each read one module's rank block; no table: j0 = 0, r = R).
 * ref_loopk.cpp takes the sums in the same order and gives the same bytes.
 *
 * A workgroup runs on one compute unit, whose load pipeline is what bounds it, so loads are taken
 * 16 bytes at a time (eight bf16) where the operands are aligned for it (`wide`). */

typedef short loopk_v8s __attribute__((ext_vector_type(8)));
typedef float loopk_v4f __attribute__((ext_vector_type(4)));

struct SiteArgs {
    const uint16_t* x;        /* [M, K] */
    const uint16_t* A;        /* [R, K] */
    float*          t;        /* [M, R], written when not null */
    const uint16_t* B[3];     /* [N_i, r_i] */
    void*           y[3];     /* [M, N_i] bf16 or f32 */
    const int32_t*  seg[3];   /* [8]: four column ends, four j0; or null */
    const float*    g;        /* [N_0] or null: output 0's delta scale */
    uint32_t K, R, S, chunk, x_ld, t_ld;
    uint32_t N[3], y_ld[3], r[3];
    uint32_t n_out, y_f32, wide;      /* wide: bit 0 the shrink, bit 1 + i output i */
};

template <bool CHAIN>
__device__ __forceinline__ void site_body(const SiteArgs& P, float* part, float* tv) {
    if (CHAIN) r4d_chain_wait();
    const uint32_t tid = threadIdx.x, row = blockIdx.x;
    const uint32_t R = P.R, S = P.S;
    {
        float acc = 0.0f;
        if (tid < R * S) {
            const uint32_t j = tid / S, s = tid % S;
            const uint16_t* a = P.A + (size_t)j * P.K;
            const uint16_t* xr = P.x + (size_t)row * P.x_ld;
            uint32_t k = s * P.chunk;
            uint32_t k1 = k + P.chunk;
            if (k1 > P.K) k1 = P.K;
            if (P.wide & 1u) {
                for (; k + 16 <= k1; k += 16) {
                    const loopk_v8s a0 = *(const loopk_v8s*)(a + k), a1 = *(const loopk_v8s*)(a + k + 8);
                    const loopk_v8s x0 = *(const loopk_v8s*)(xr + k), x1 = *(const loopk_v8s*)(xr + k + 8);
                    for (int e = 0; e < 8; ++e) acc = acc + bf2f((uint16_t)a0[e]) * bf2f((uint16_t)x0[e]);
                    for (int e = 0; e < 8; ++e) acc = acc + bf2f((uint16_t)a1[e]) * bf2f((uint16_t)x1[e]);
                }
                for (; k + 8 <= k1; k += 8) {
                    const loopk_v8s a0 = *(const loopk_v8s*)(a + k);
                    const loopk_v8s x0 = *(const loopk_v8s*)(xr + k);
                    for (int e = 0; e < 8; ++e) acc = acc + bf2f((uint16_t)a0[e]) * bf2f((uint16_t)x0[e]);
                }
            }
            for (; k < k1; ++k) acc = acc + bf2f(a[k]) * bf2f(xr[k]);
        }
        part[tid] = acc;
        __syncthreads();
        for (uint32_t st = S / 2; st > 0; st >>= 1) {
            if (tid < R * S && (tid % S) < st) part[tid] = part[tid] + part[tid + st];
            __syncthreads();
        }
        if (tid < R) {
            const float v = part[tid * S];
            tv[tid] = v;
            if (P.t) P.t[(size_t)row * P.t_ld + tid] = v;
        }
    }
    __syncthreads();
    for (uint32_t o = 0; o < P.n_out; ++o) {
        const uint16_t* Bm = P.B[o];
        const uint32_t r = P.r[o];
        uint32_t end[4] = { 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu }, j0s[4] = { 0, 0, 0, 0 };
        if (P.seg[o])
            for (int q = 0; q < 4; ++q) { end[q] = (uint32_t)P.seg[o][q]; j0s[q] = (uint32_t)P.seg[o][4 + q]; }
        const bool w8 = ((P.wide >> (1 + o)) & 1u) != 0;        /* r is a multiple of 8 */
        for (uint32_t n = tid; n < P.N[o]; n += 1024u) {
            const uint32_t j0 = n < end[0] ? j0s[0] : n < end[1] ? j0s[1] : n < end[2] ? j0s[2] : j0s[3];
            const uint16_t* b = Bm + (size_t)n * r;
            const float* tp = tv + j0;
            float acc = 0.0f;
            if (w8 && !(j0 & 3u)) {
                uint32_t j = 0;
                for (; j + 16 <= r; j += 16) {
                    const loopk_v8s b0 = *(const loopk_v8s*)(b + j), b1 = *(const loopk_v8s*)(b + j + 8);
                    const loopk_v4f t0 = *(const loopk_v4f*)(tp + j), t1 = *(const loopk_v4f*)(tp + j + 4);
                    const loopk_v4f t2 = *(const loopk_v4f*)(tp + j + 8), t3 = *(const loopk_v4f*)(tp + j + 12);
                    for (int e = 0; e < 4; ++e) acc = acc + t0[e] * bf2f((uint16_t)b0[e]);
                    for (int e = 0; e < 4; ++e) acc = acc + t1[e] * bf2f((uint16_t)b0[4 + e]);
                    for (int e = 0; e < 4; ++e) acc = acc + t2[e] * bf2f((uint16_t)b1[e]);
                    for (int e = 0; e < 4; ++e) acc = acc + t3[e] * bf2f((uint16_t)b1[4 + e]);
                }
                for (; j < r; j += 8) {
                    const loopk_v8s b0 = *(const loopk_v8s*)(b + j);
                    const loopk_v4f t0 = *(const loopk_v4f*)(tp + j), t1 = *(const loopk_v4f*)(tp + j + 4);
                    for (int e = 0; e < 4; ++e) acc = acc + t0[e] * bf2f((uint16_t)b0[e]);
                    for (int e = 0; e < 4; ++e) acc = acc + t1[e] * bf2f((uint16_t)b0[4 + e]);
                }
            } else {
                for (uint32_t j = 0; j < r; ++j) acc = acc + tp[j] * bf2f(b[j]);
            }
            const size_t at = (size_t)row * P.y_ld[o] + n;
            if (o == 0 && P.g) acc = P.g[n] * acc;
            if (P.y_f32) {
                float* yp = (float*)P.y[o] + at;
                *yp = *yp + acc;
            } else {
                uint16_t* yp = (uint16_t*)P.y[o] + at;
                *yp = f2bf(bf2f(*yp) + acc);
            }
        }
    }
    if (CHAIN) r4d_chain_done();
}

__global__ __launch_bounds__(1024) void loopk_site_kernel(SiteArgs P) {
    __shared__ float part[1024];
    __shared__ __attribute__((aligned(16))) float tv[LOOPK_SITE_MAX_R];
    site_body<false>(P, part, tv);
}
__global__ __launch_bounds__(1024) void r4dchain_loopk_site(SiteArgs P) {
    __shared__ float part[1024];
    __shared__ __attribute__((aligned(16))) float tv[LOOPK_SITE_MAX_R];
    site_body<true>(P, part, tv);
}

/* ---------------------------------------------------------------- loop_expand
 *
 * y = y * k1 + g * (t @ B^T), tiled so B is read once for up to 32 rows: one block of 256 threads
 * a (128 columns, 32 rows); wave w owns rows 4w .. 4w+3 and lane l columns 4l .. 4l+3, sixteen
 * outputs a thread. B's slab [32 j][128 columns] is staged in LDS as f32 and t's [32 j][32 rows]
 * beside it, slab after slab; every output is one sum over j in order (the host row's bytes). A
 * wave none of whose rows is in the step only stages. */
enum { kXThreads = 256, kXRows = 32, kXCols = 128, kXJ = 32 };

struct ExpandArgs {
    const float*    t;        /* [M, R] */
    const uint16_t* B;        /* [N, R] */
    void*           y;        /* [M, N] bf16 or f32 */
    const float*    g;        /* [N] or null */
    const float*    k1;       /* [N] or null */
    uint32_t M, N, R, t_ld, y_ld, y_f32, wide;
};

template <bool CHAIN>
__device__ __forceinline__ void expand_body(const ExpandArgs& P, float (*bs)[kXCols], float (*ts)[kXRows]) {
    if (CHAIN) r4d_chain_wait();
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const uint32_t n0 = blockIdx.x * kXCols, m0 = blockIdx.y * kXRows;
    const bool live = m0 + 4u * (uint32_t)wave < P.M;
    float acc[4][4];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;
    for (uint32_t j0 = 0; j0 < P.R; j0 += kXJ) {
        const int jc = (int)(P.R - j0 < (uint32_t)kXJ ? P.R - j0 : (uint32_t)kXJ);
        __syncthreads();                               /* the last slab's readers are done */
        if (P.wide && jc == kXJ) {
            /* four lanes cover a column's 32 j, eight bf16 a load */
            for (int v = tid; v < kXCols * 4; v += kXThreads) {
                const int nl = v >> 2, jv = v & 3;
                const uint32_t n = n0 + (uint32_t)nl;
                loopk_v8s q = (loopk_v8s)(short)0;
                if (n < P.N) q = *(const loopk_v8s*)(P.B + (size_t)n * P.R + j0 + (uint32_t)jv * 8u);
                for (int e = 0; e < 8; ++e) bs[jv * 8 + e][nl] = bf2f((uint16_t)q[e]);
            }
        } else {
            for (int v = tid; v < kXCols * jc; v += kXThreads) {
                const int jj = v / kXCols, nl = v - jj * kXCols;
                const uint32_t n = n0 + (uint32_t)nl;
                bs[jj][nl] = n < P.N ? bf2f(P.B[(size_t)n * P.R + j0 + (uint32_t)jj]) : 0.0f;
            }
        }
        for (int v = tid; v < kXRows * jc; v += kXThreads) {
            const int jj = v / kXRows, r = v - jj * kXRows;
            const uint32_t m = m0 + (uint32_t)r;
            ts[jj][r] = m < P.M ? P.t[(size_t)m * P.t_ld + j0 + (uint32_t)jj] : 0.0f;
        }
        __syncthreads();
        if (!live) continue;
        /* Four j a round, their LDS reads issued together; the adds stay in j order. */
        int jj = 0;
        for (; jj + 4 <= jc; jj += 4) {
            float tq[4][4], bq[4][4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                for (int r = 0; r < 4; ++r) tq[q][r] = ts[jj + q][4 * wave + r];
                for (int c = 0; c < 4; ++c) bq[q][c] = bs[jj + q][4 * lane + c];
            }
#pragma unroll
            for (int q = 0; q < 4; ++q)
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c) acc[r][c] = acc[r][c] + tq[q][r] * bq[q][c];
        }
        for (; jj < jc; ++jj) {
            float tq[4], bq[4];
            for (int r = 0; r < 4; ++r) tq[r] = ts[jj][4 * wave + r];
            for (int c = 0; c < 4; ++c) bq[c] = bs[jj][4 * lane + c];
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) acc[r][c] = acc[r][c] + tq[r] * bq[c];
        }
    }
    for (int r = 0; r < 4; ++r) {
        const uint32_t m = m0 + 4u * (uint32_t)wave + (uint32_t)r;
        if (!live || m >= P.M) continue;
        for (int c = 0; c < 4; ++c) {
            const uint32_t n = n0 + 4u * (uint32_t)lane + (uint32_t)c;
            if (n >= P.N) continue;
            float d = acc[r][c];
            if (P.g) d = P.g[n] * d;
            const size_t at = (size_t)m * P.y_ld + n;
            if (P.y_f32) {
                float* yp = (float*)P.y + at;
                float yv = *yp;
                if (P.k1) yv = yv * P.k1[n];
                *yp = yv + d;
            } else {
                uint16_t* yp = (uint16_t*)P.y + at;
                float yv = bf2f(*yp);
                if (P.k1) yv = yv * P.k1[n];
                *yp = f2bf(yv + d);
            }
        }
    }
    if (CHAIN) r4d_chain_done();
}

__global__ __launch_bounds__(256) void loopk_expand_kernel(ExpandArgs P) {
    __shared__ float bs[kXJ][kXCols];
    __shared__ float ts[kXJ][kXRows];
    expand_body<false>(P, bs, ts);
}
__global__ __launch_bounds__(256) void r4dchain_loopk_expand(ExpandArgs P) {
    __shared__ float bs[kXJ][kXCols];
    __shared__ float ts[kXJ][kXRows];
    expand_body<true>(P, bs, ts);
}

template <class A>
int launch1(void (*kernel)(A), dim3 grid, const A& args, RadStream stream) {
    A copy = args;
    void* params[1] = { (void*)&copy };
    return hipLaunchKernel((const void*)kernel, grid, dim3(kThreads), params, 0,
                           (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

bool fits32(int64_t v) { return v >= 0 && v <= 0x7fffffff; }

/* The chained form (RadKernelChainFn): where the engine resolved the row with `chain` = 1, on a
 * step of at most 64 rows (a taller step's waiting blocks would hold room its predecessor needs). */
bool want_chain(const RadArgs* a, int64_t rows) {
    return rad_args_geti_or(a, "chain", 0) != 0 && rows <= 64;
}

}  /* namespace */

extern "C" int loopk_dev_entry_pre(const RadArgs* a, RadStream stream) {
    LoopkEntryCall c{};
    const int rc = loopk_entry_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (!fits32(c.a_ld) || !fits32(c.m_ld) || !fits32(c.cat_ld) || !fits32(c.h_ld) ||
        !fits32(c.n * c.hc * 2) || c.M > 65535)
        return RAD_E_SHAPE;
    EntryArgs P{};
    P.anchor = c.anchor; P.m = c.m; P.w_s = c.w_s; P.gs = c.gs; P.cat = c.cat; P.h = c.h;
    P.n = (uint32_t)c.n; P.hc = (uint32_t)c.hc;
    P.a_ld = (uint32_t)c.a_ld; P.m_ld = (uint32_t)c.m_ld;
    P.cat_ld = (uint32_t)c.cat_ld; P.h_ld = (uint32_t)c.h_ld;
    P.eps = c.eps;
    return launch1(want_chain(a, c.M) ? r4dchain_loopk_entry_pre : loopk_entry_pre_kernel,
                   dim3((uint32_t)c.hc, (uint32_t)c.M), P, stream);
}

extern "C" int loopk_dev_row_norm(const RadArgs* a, RadStream stream) {
    LoopkNormCall c{};
    const int rc = loopk_norm_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (!fits32(c.h_ld) || !fits32(c.a_ld) || !fits32(c.n) || c.M > 65535) return RAD_E_SHAPE;
    NormArgs P{};
    P.h = c.h; P.anchor = c.anchor; P.out = c.out;
    P.n = (uint32_t)c.n; P.h_ld = (uint32_t)c.h_ld; P.a_ld = (uint32_t)c.a_ld;
    return launch1(want_chain(a, c.M) ? r4dchain_loopk_row_norm : loopk_row_norm_kernel,
                   dim3((uint32_t)c.M), P, stream);
}

extern "C" int loopk_dev_scale_cols(const RadArgs* a, RadStream stream) {
    LoopkScaleCall c{};
    const int rc = loopk_scale_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (!fits32(c.x_ld) || !fits32(c.y_ld) || !fits32(c.n) || c.M > 65535) return RAD_E_SHAPE;
    ScaleArgs P{};
    P.x = c.x; P.scale = c.scale; P.y = c.y;
    P.n = (uint32_t)c.n; P.x_ld = (uint32_t)c.x_ld; P.y_ld = (uint32_t)c.y_ld;
    const uint32_t gx = (uint32_t)((c.n + kThreads - 1) / kThreads);
    return launch1(want_chain(a, c.M) ? r4dchain_loopk_scale_cols : loopk_scale_cols_kernel,
                   dim3(gx, (uint32_t)c.M), P, stream);
}

namespace {

bool al16(const void* p) { return ((uintptr_t)p & 15u) == 0; }

int launch_site(const LoopkSiteCall& c, bool chain, RadStream stream) {
    if (!fits32(c.x_ld) || !fits32(c.t_ld) || !fits32(c.K) || c.M > 65535) return RAD_E_SHAPE;
    SiteArgs P{};
    P.x = c.x; P.A = c.A; P.t = c.t; P.g = c.g;
    P.K = (uint32_t)c.K; P.R = (uint32_t)c.R; P.S = (uint32_t)c.S; P.chunk = (uint32_t)c.chunk;
    P.x_ld = (uint32_t)c.x_ld; P.t_ld = (uint32_t)c.t_ld;
    P.n_out = (uint32_t)c.n_out; P.y_f32 = (uint32_t)c.y_f32;
    /* 16-byte loads where every run starts on one: the result is the same either way. */
    if (al16(c.x) && al16(c.A) && c.x_ld % 8 == 0 && c.K % 8 == 0 && c.chunk % 8 == 0) P.wide |= 1u;
    for (int o = 0; o < c.n_out; ++o) {
        if (!fits32(c.out[o].N) || !fits32(c.out[o].y_ld)) return RAD_E_SHAPE;
        P.B[o] = c.out[o].B; P.y[o] = c.out[o].y; P.seg[o] = c.out[o].seg;
        P.N[o] = (uint32_t)c.out[o].N; P.y_ld[o] = (uint32_t)c.out[o].y_ld;
        P.r[o] = (uint32_t)c.out[o].r;
        if (al16(c.out[o].B) && c.out[o].r % 8 == 0) P.wide |= 2u << o;
    }
    void* params[1] = { (void*)&P };
    return hipLaunchKernel(chain ? (const void*)r4dchain_loopk_site : (const void*)loopk_site_kernel,
                           dim3((uint32_t)c.M),
                           dim3(LOOPK_SITE_THREADS), params, 0, (hipStream_t)stream) == hipSuccess
               ? RAD_OK : RAD_E_DEVICE;
}

int launch_expand(const LoopkSiteCall& c, bool chain, RadStream stream) {
    const LoopkSiteCall::Out& q = c.out[0];
    if (!fits32(c.t_ld) || !fits32(q.N) || !fits32(q.y_ld) || c.M > 65535 * kXRows) return RAD_E_SHAPE;
    ExpandArgs P{};
    P.t = c.t; P.B = q.B; P.y = q.y; P.g = c.g; P.k1 = c.k1;
    P.M = (uint32_t)c.M; P.N = (uint32_t)q.N; P.R = (uint32_t)c.R;
    P.t_ld = (uint32_t)c.t_ld; P.y_ld = (uint32_t)q.y_ld; P.y_f32 = (uint32_t)c.y_f32;
    P.wide = al16(q.B) && c.R % 8 == 0 ? 1u : 0u;
    void* params[1] = { (void*)&P };
    const dim3 grid((uint32_t)((q.N + kXCols - 1) / kXCols), (uint32_t)((c.M + kXRows - 1) / kXRows));
    return hipLaunchKernel(chain ? (const void*)r4dchain_loopk_expand : (const void*)loopk_expand_kernel,
                           grid, dim3(kXThreads), params, 0, (hipStream_t)stream) == hipSuccess
               ? RAD_OK : RAD_E_DEVICE;
}

}  /* namespace */

extern "C" int loopk_dev_lora_site(const RadArgs* a, RadStream stream) {
    LoopkSiteCall c{};
    const int rc = loopk_site_args(a, &c);
    return rc != RAD_OK ? rc : launch_site(c, want_chain(a, c.M), stream);
}

extern "C" int loopk_dev_expand(const RadArgs* a, RadStream stream) {
    LoopkSiteCall c{};
    const int rc = loopk_expand_args(a, &c);
    return rc != RAD_OK ? rc : launch_expand(c, want_chain(a, c.M), stream);
}
