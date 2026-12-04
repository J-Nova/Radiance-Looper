/* plugin/loopk/loopk.h -- the looped Qwen4-Exp adapter's own ops, as a kernel library beside libr4d.
 *
 * Five ops. Three are elementwise or a per-row reduction over the wide residual stream (hc streams
 * of n, 4 x 2560 on Qwen3.8-Flash-Next); two are the adapter's low-rank products at a decode
 * step's height, one launch a site (a wide step issues the stock `lora_shrink` / `lora_expand`).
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
 *   loop_lora_site    a LoRA site in one launch: t = x @ A^T (f32, [M, R], R <= 128), then for each
 *                     of up to three outputs y_i = y_i + t @ B_i^T, output 0's delta times `scale`
 *                     where given; `t` is also written out where given (a later loop_expand reads
 *                     it). y is bf16 (one rounding a value) or f32. An output of a stacked site
 *                     may give B as [N, r] with a segment table saying which r columns of t each
 *                     run of its columns reads, instead of [N, R] padded with zeros.
 *   loop_expand       y = y * k1 + g * (t @ B^T) from a `t` already made: a LoRA expand (no k1, no
 *                     g) and the cross-pass mixer (both; one rounding where loop_scale_cols +
 *                     lora_expand round twice).
 *                     Both take their sums in a fixed order (loopk.hip), the same on the host row.
 *   loop_row_norm     out[r] = [sum_k (h[r,k] - anchor[r,k])^2, sum_k anchor[r,k]^2] (f32, one
 *                     row a block, the sums in a fixed order). The loop's exit gate reads it:
 *                     rel = sqrt(out[r][0]) / (sqrt(out[r][1]) + eps) is how far pass 0 moved the
 *                     wide stream away from the anchor, per row.
 *
 * Device rows for gfx12 and a host reference row each (rad_kernel_reference). Schemas, rows and
 * argument readers: loopk.cpp. Launches: loopk.hip (device), ref_loopk.cpp (host).
 */
#pragma once
#include "rad_abi.h"
#include "rad_plugin.h"

#include <cstdint>

enum { LOOPK_N_OPS = 5 };
enum { LOOPK_SITE_OUTS = 3, LOOPK_SITE_MAX_R = 128, LOOPK_SITE_THREADS = 1024 };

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

/* loop_row_norm: one row a block, the two sums of squares the loop's exit gate reads. A row's
 * columns are summed as 256 strided partials combined pairwise (loopk.hip), so the host row's
 * bytes equal the device row's. */
struct LoopkNormCall {
    const uint16_t* h;        /* [M, n] bf16 */
    const uint16_t* anchor;   /* [M, n] bf16 */
    float*          out;      /* [M, 2] f32: column 0 sum (h - anchor)^2, column 1 sum anchor^2 */
    int64_t M, n;
    int64_t h_ld, a_ld, o_ld;
};

/* loop_lora_site (x set) and loop_expand (x null, t read). */
struct LoopkSiteCall {
    const uint16_t* x;        /* [M, K] bf16 */
    const uint16_t* A;        /* [R, K] bf16 */
    float*          t;        /* [M, R] f32: read without x; with x, written where not null */
    int64_t M, K, R;
    int64_t x_ld, t_ld;
    int     n_out;
    struct Out {
        const uint16_t* B;    /* [N, r] bf16 */
        void*           y;    /* [M, N] bf16 or f32 */
        int64_t N, y_ld;
        int64_t r;            /* B's columns: R, or with `seg` one module's rank */
        /* [8] i32 or null: four ascending column ends and four j0. Column n of the output reads
         * t[j0_q .. j0_q + r) for the first q with n < end_q (the last q past every end). Read
         * on the device by the device row. */
        const int32_t*  seg;
    } out[LOOPK_SITE_OUTS];
    const float* g;           /* [N0] f32 or null: scales output 0's delta */
    const float* k1;          /* [N0] f32 or null: scales output 0's own value */
    int     y_f32;
    /* The fixed split of phase 1: S partials a t[j], each over `chunk` consecutive k. */
    int64_t S, chunk;
};
int loopk_schema_count();
const RadOpSchema* loopk_schema_at(int i);
RadKernelInfo loopk_row(int op, RadLaunchFn launch, const char* name, int domain);

int loopk_entry_args(const RadArgs* a, LoopkEntryCall* out);
int loopk_scale_args(const RadArgs* a, LoopkScaleCall* out);
int loopk_norm_args(const RadArgs* a, LoopkNormCall* out);
int loopk_site_args(const RadArgs* a, LoopkSiteCall* out);
int loopk_expand_args(const RadArgs* a, LoopkSiteCall* out);

int loopk_ref_entry_pre(const RadArgs* a, RadStream s);
int loopk_ref_scale_cols(const RadArgs* a, RadStream s);
int loopk_ref_row_norm(const RadArgs* a, RadStream s);
int loopk_ref_lora_site(const RadArgs* a, RadStream s);
int loopk_ref_expand(const RadArgs* a, RadStream s);
extern "C" int loopk_dev_lora_site(const RadArgs* a, RadStream s);
extern "C" int loopk_dev_expand(const RadArgs* a, RadStream s);
extern "C" int loopk_dev_entry_pre(const RadArgs* a, RadStream s);
extern "C" int loopk_dev_scale_cols(const RadArgs* a, RadStream s);
extern "C" int loopk_dev_row_norm(const RadArgs* a, RadStream s);
