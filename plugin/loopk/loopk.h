/* plugin/loopk/loopk.h -- the looped Qwen4-Exp adapter's own ops, as a kernel library beside libr4d.
 *
 * Two ops, both elementwise or a per-row reduction over the wide residual stream (hc streams of n,
 * 4 x 2560 on Qwen3.8-Flash-Next). The adapter's low-rank products are not here: the plugin issues
 * the stock `lora_shrink` / `lora_expand` for those.
 *
 *   loop_entry_pre    the workspace entry's norms and state mix, for one looped pass:
 *                       rms_a[s] = sqrt(mean(anchor[s]^2) + eps),  rms_m[s] likewise over m
 *                       cat      = [ bf16(m / rms_m) | bf16(anchor / rms_a) ]      (gain-free norms)
 *                       h        = bf16(anchor + gs * ((m / rms_m) * w_s * rms_a - anchor))
 *                     per row and per stream s, f32 throughout, one rounding per stored value.
 *                     `h` may be `m` itself (each element is read before it is written, behind the
 *                     row's reductions). What is left of the reference's Entry is
 *                     `h += gm * (cat @ A'^T) @ B^T` with the two norm gains folded into A''s
 *                     columns, which is a lora_shrink / lora_expand pair. `cat`'s first half is
 *                     also the cross-pass mixers' normed input.
 *   loop_scale_cols   y[m, k] = bf16(x[m, k] * scale[k]); without `scale`, y = x (a copy). The
 *                     mixer's `x + dkappa * x` (scale = 1 + dkappa) and the anchor's snapshot.
 *
 * Device rows for gfx12 and a host reference row each (rad_kernel_reference). Schemas, rows and
 * argument readers: loopk.cpp. Launches: loopk.hip (device), ref_loopk.cpp (host).
 */
#pragma once
#include "rad_abi.h"
#include "rad_plugin.h"

#include <cstdint>

enum { LOOPK_N_OPS = 2 };

/* Strides in elements. */
struct LoopkEntryCall {
    const uint16_t* anchor;   /* [M, hc*n] bf16 */
    const uint16_t* m;        /* [M, hc*n] bf16 */
    const float*    w_s;      /* [hc*n] f32: norm_s.weight */
    const float*    gs;       /* [hc*n] f32: tanh(g_state) of this pass */
    uint16_t*       cat;      /* [M, 2*hc*n] bf16 */
    uint16_t*       h;        /* [M, hc*n] bf16, may alias m */
    int64_t M, n, hc;
    int64_t a_ld, m_ld, cat_ld, h_ld;
    float   eps;
};

struct LoopkScaleCall {
    const uint16_t* x;        /* [M, n] bf16 */
    const float*    scale;    /* [n] f32, or null for a copy */
    uint16_t*       y;        /* [M, n] bf16, may alias x */
    int64_t M, n;
    int64_t x_ld, y_ld;
};

int loopk_schema_count();
const RadOpSchema* loopk_schema_at(int i);
RadKernelInfo loopk_row(int op, RadLaunchFn launch, const char* name, int domain);

int loopk_entry_args(const RadArgs* a, LoopkEntryCall* out);
int loopk_scale_args(const RadArgs* a, LoopkScaleCall* out);

int loopk_ref_entry_pre(const RadArgs* a, RadStream s);
int loopk_ref_scale_cols(const RadArgs* a, RadStream s);
extern "C" int loopk_dev_entry_pre(const RadArgs* a, RadStream s);
extern "C" int loopk_dev_scale_cols(const RadArgs* a, RadStream s);
