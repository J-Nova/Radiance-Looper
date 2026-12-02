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
 * No hostcall, no dynamic stack, static LDS only (docs/PLUGIN.md section 5).
 */
#include "loopk.h"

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

__global__ __launch_bounds__(256) void loopk_entry_pre_kernel(EntryArgs P) {
    __shared__ float sa[kThreads];
    __shared__ float sm[kThreads];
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
}

struct ScaleArgs {
    const uint16_t* x;
    const float*    scale;
    uint16_t*       y;
    uint32_t n, x_ld, y_ld;
};

__global__ __launch_bounds__(256) void loopk_scale_cols_kernel(ScaleArgs P) {
    const uint32_t k = blockIdx.x * kThreads + threadIdx.x;
    if (k >= P.n) return;
    const uint32_t row = blockIdx.y;
    const uint16_t v = P.x[(size_t)row * P.x_ld + k];
    P.y[(size_t)row * P.y_ld + k] = P.scale ? f2bf(bf2f(v) * P.scale[k]) : v;
}

template <class A>
int launch1(void (*kernel)(A), dim3 grid, const A& args, RadStream stream) {
    A copy = args;
    void* params[1] = { (void*)&copy };
    return hipLaunchKernel((const void*)kernel, grid, dim3(kThreads), params, 0,
                           (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

bool fits32(int64_t v) { return v >= 0 && v <= 0x7fffffff; }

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
    return launch1(loopk_entry_pre_kernel, dim3((uint32_t)c.hc, (uint32_t)c.M), P, stream);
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
    return launch1(loopk_scale_cols_kernel, dim3(gx, (uint32_t)c.M), P, stream);
}
