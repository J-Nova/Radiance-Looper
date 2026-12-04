/* plugin/loopk/ref_loopk.cpp -- the host reference rows: the device rows' arithmetic in the same
 * order (a sum of squares is taken as 256 strided partials combined pairwise, as loopk.hip's
 * block does; a LoRA site's shrink as its S ordered partials a t[j] combined pairwise, its expand
 * as one ordered sum a value), so the two agree bit for bit. Compiled with -ffp-contract=off. */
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

/* loopk.hip's norm_body, a row at a time: the two sums over the same strided partials. */
void diffsq_blockwise(const uint16_t* h, const uint16_t* a, int64_t n, float* d_out, float* a_out) {
    float pd[kThreads], pa[kThreads];
    for (int t = 0; t < kThreads; ++t) {
        float accd = 0.0f, acca = 0.0f;
        for (int64_t k = t; k < n; k += kThreads) {
            const float hv = rad_bf16_to_f32(h[k]);
            const float av = rad_bf16_to_f32(a[k]);
            const float d = hv - av;
            accd = accd + d * d;
            acca = acca + av * av;
        }
        pd[t] = accd;
        pa[t] = acca;
    }
    for (int s = kThreads / 2; s > 0; s >>= 1)
        for (int i = 0; i < s; ++i) { pd[i] = pd[i] + pd[i + s]; pa[i] = pa[i] + pa[i + s]; }
    *d_out = pd[0];
    *a_out = pa[0];
}

}  /* namespace */

int loopk_ref_row_norm(const RadArgs* a, RadStream) {
    LoopkNormCall c{};
    const int rc = loopk_norm_args(a, &c);
    if (rc != RAD_OK) return rc;
    for (int64_t r = 0; r < c.M; ++r) {
        float d = 0.0f, s = 0.0f;
        diffsq_blockwise(c.h + (size_t)r * c.h_ld, c.anchor + (size_t)r * c.a_ld, c.n, &d, &s);
        c.out[(size_t)r * 2] = d;
        c.out[(size_t)r * 2 + 1] = s;
    }
    return RAD_OK;
}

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

namespace {

/* loopk.hip's site and expand kernels, a row at a time. */
int ref_site(const LoopkSiteCall& c) {
    std::vector<float> tv((size_t)c.R), part((size_t)(c.R * c.S));
    for (int64_t m = 0; m < c.M; ++m) {
        if (c.x) {
            const uint16_t* xr = c.x + m * c.x_ld;
            for (int64_t j = 0; j < c.R; ++j) {
                const uint16_t* a = c.A + j * c.K;
                for (int64_t s = 0; s < c.S; ++s) {
                    int64_t k1 = (s + 1) * c.chunk;
                    if (k1 > c.K) k1 = c.K;
                    float acc = 0.0f;
                    for (int64_t k = s * c.chunk; k < k1; ++k)
                        acc = acc + rad_bf16_to_f32(a[k]) * rad_bf16_to_f32(xr[k]);
                    part[(size_t)(j * c.S + s)] = acc;
                }
                float* p = part.data() + j * c.S;
                for (int64_t st = c.S / 2; st > 0; st >>= 1)
                    for (int64_t i = 0; i < st; ++i) p[i] = p[i] + p[i + st];
                tv[(size_t)j] = p[0];
                if (c.t) c.t[m * c.t_ld + j] = p[0];
            }
        } else {
            for (int64_t j = 0; j < c.R; ++j) tv[(size_t)j] = c.t[m * c.t_ld + j];
        }
        for (int o = 0; o < c.n_out; ++o) {
            const LoopkSiteCall::Out& q = c.out[o];
            for (int64_t n = 0; n < q.N; ++n) {
                const uint16_t* b = q.B + n * q.r;
                int64_t j0 = 0;
                if (q.seg) {
                    int s = 0;
                    while (s < 3 && n >= q.seg[s]) ++s;
                    j0 = q.seg[4 + s];
                }
                float acc = 0.0f;
                for (int64_t j = 0; j < q.r; ++j) acc = acc + tv[(size_t)(j0 + j)] * rad_bf16_to_f32(b[j]);
                if (o == 0 && c.g) acc = c.g[n] * acc;
                if (c.y_f32) {
                    float* yp = (float*)q.y + m * q.y_ld + n;
                    float yv = *yp;
                    if (o == 0 && c.k1) yv = yv * c.k1[n];
                    *yp = yv + acc;
                } else {
                    uint16_t* yp = (uint16_t*)q.y + m * q.y_ld + n;
                    float yv = rad_bf16_to_f32(*yp);
                    if (o == 0 && c.k1) yv = yv * c.k1[n];
                    *yp = rad_f32_to_bf16(yv + acc);
                }
            }
        }
    }
    return RAD_OK;
}

}  /* namespace */

int loopk_ref_lora_site(const RadArgs* a, RadStream) {
    LoopkSiteCall c{};
    const int rc = loopk_site_args(a, &c);
    return rc != RAD_OK ? rc : ref_site(c);
}

int loopk_ref_expand(const RadArgs* a, RadStream) {
    LoopkSiteCall c{};
    const int rc = loopk_expand_args(a, &c);
    return rc != RAD_OK ? rc : ref_site(c);
}
