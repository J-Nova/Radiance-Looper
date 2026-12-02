/* plugin/loopk/ref_loopk.cpp -- the host reference rows: the device rows' arithmetic in the same
 * order (a sum of squares is taken as 256 strided partials combined pairwise, as loopk.hip's
 * block does), so the two agree bit for bit. Compiled with -ffp-contract=off. */
#include "loopk.h"

#include <cmath>
#include <vector>

namespace {

constexpr int kThreads = 256;

/* The device block's reduction: thread t sums elements t, t + 256, ... in order; the 256 partials
 * are then combined by halving strides (p[i] += p[i + s], s = 128, 64, ... 1). */
float sumsq_blockwise(const uint16_t* x, int64_t n) {
    float p[kThreads];
    for (int t = 0; t < kThreads; ++t) {
        float acc = 0.0f;
        for (int64_t k = t; k < n; k += kThreads) {
            const float v = rad_bf16_to_f32(x[k]);
            acc = acc + v * v;
        }
        p[t] = acc;
    }
    for (int s = kThreads / 2; s > 0; s >>= 1)
        for (int i = 0; i < s; ++i) p[i] = p[i] + p[i + s];
    return p[0];
}

}  /* namespace */

int loopk_ref_entry_pre(const RadArgs* a, RadStream) {
    LoopkEntryCall c{};
    const int rc = loopk_entry_args(a, &c);
    if (rc != RAD_OK) return rc;
    const int64_t D = c.n * c.hc;
    std::vector<uint16_t> mrow((size_t)D);
    for (int64_t r = 0; r < c.M; ++r) {
        const uint16_t* ar = c.anchor + r * c.a_ld;
        const uint16_t* mr = c.m + r * c.m_ld;
        uint16_t* cr = c.cat + r * c.cat_ld;
        uint16_t* hr = c.h + r * c.h_ld;
        for (int64_t k = 0; k < D; ++k) mrow[(size_t)k] = mr[k];     /* h may be m */
        for (int64_t s = 0; s < c.hc; ++s) {
            const float inv_n = 1.0f / (float)c.n;
            const float rms_a = std::sqrt(sumsq_blockwise(ar + s * c.n, c.n) * inv_n + c.eps);
            const float rms_m = std::sqrt(sumsq_blockwise(mrow.data() + s * c.n, c.n) * inv_n + c.eps);
            const float ia = 1.0f / rms_a, im = 1.0f / rms_m;
            for (int64_t j = 0; j < c.n; ++j) {
                const int64_t k = s * c.n + j;
                const float av = rad_bf16_to_f32(ar[k]);
                const float mv = rad_bf16_to_f32(mrow[(size_t)k]);
                const float u = mv * im;
                cr[k] = rad_f32_to_bf16(u);
                cr[D + k] = rad_f32_to_bf16(av * ia);
                const float s_hat = (u * c.w_s[k]) * rms_a;
                hr[k] = rad_f32_to_bf16(av + c.gs[k] * (s_hat - av));
            }
        }
    }
    return RAD_OK;
}

int loopk_ref_scale_cols(const RadArgs* a, RadStream) {
    LoopkScaleCall c{};
    const int rc = loopk_scale_args(a, &c);
    if (rc != RAD_OK) return rc;
    for (int64_t r = 0; r < c.M; ++r) {
        const uint16_t* xr = c.x + r * c.x_ld;
        uint16_t* yr = c.y + r * c.y_ld;
        if (!c.scale) {
            for (int64_t k = 0; k < c.n; ++k) yr[k] = xr[k];
        } else {
            for (int64_t k = 0; k < c.n; ++k)
                yr[k] = rad_f32_to_bf16(rad_bf16_to_f32(xr[k]) * c.scale[k]);
        }
    }
    return RAD_OK;
}
