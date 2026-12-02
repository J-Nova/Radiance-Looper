/* loop_qwen4exp.h -- the looped adapter's state inside the qwen4exp plugin: what one rank declared
 * and uploaded, and the layer copies its extra passes issue. docs/LOOP.md says how to run it.
 *
 * Types only, and not a standalone header: qwen4exp_fp8.cpp includes it inside
 * `namespace qwen4exp_fp8`, after `Layer` (a LoopLayer holds one) and ahead of `Model` (which holds
 * a Loop). The functions over the Model are in loop_qwen4exp.inc.h.
 *
 * The loop, as built (plan/looped-qfn/out/spike/SPIKE.md sections 1, 4 and 5):
 *
 *   layers 0 .. core_start-1          stock
 *   anchor = h                        one copy of the wide stream (loop_scale_cols without scale)
 *   layers core_start .. core_end-1   stock: pass 0, on the real layers' KV
 *   for p in 1 .. T-1:                h holds m, the previous pass's output
 *       entry      loop_entry_pre (norms, cat, state mix) + lora_shrink/expand (rank 128)
 *       mixers     one lora_shrink of cat's first half against all 16 stacked A' (rank 16 x 128)
 *       for each core layer i:
 *           mixer i    h = h * (1 + dkappa) + gamma * t_i @ B_i^T (one loop_expand)
 *           the layer  a copy of the real layer whose blocks carry `layer` = the pass's virtual
 *                      layer id, so the delta net's state and convolution window, the attention's K
 *                      and V and the indexer's tail and block keys are the pass's own, and the
 *                      per-pass LoRAs issued from the blocks' hooks (arch/common/rad_loop_hook.h)
 *   layers core_end .. core_end+n_coda-1   copies with the coda LoRAs (no pass terms)
 *   the rest                          stock
 *
 * A LoRA site is one launch (loopk's loop_lora_site; the feed-forward's two hooks: a site that
 * also writes `t`, then a loop_expand) on a step of at most Loop::fused_rows rows. A wider step
 * issues libr4d's lora_shrink / lora_expand pair for every site, and loop_scale_cols + lora_expand
 * for a mixer: those are tiled for many rows.
 *
 * A step of more than kLoopWideRows rows (prefill) takes the pair in its wide form, where the
 * expands are most of the adapter's time: a stacked site's output is expanded one module at a
 * time, each run of columns against its own module's rank block of `t` (LoopExpand::run; the
 * zero-padded B makes every column pay for the whole stacked rank), and a mixer is one tiled
 * loop_expand (no separate pass over the stream for the scale). The site expands give the padded
 * form's bytes; the mixer rounds once, as it does on a decode step.
 *
 * Nothing here exists when the adapter is absent or T is 1: `on` is false, declare adds no group
 * binding, buffer or op, and the step issues the stock program.
 */
#ifndef LOOPED_QFN_LOOP_QWEN4EXP_H
#define LOOPED_QFN_LOOP_QWEN4EXP_H

}  /* namespace qwen4exp_fp8: the loop's own includes go at file scope */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <dlfcn.h>
#include <unistd.h>

#include "loop_adapter.h"

namespace qwen4exp_fp8 {

using namespace rad::arch;

/* The virtual layer id of core layer `l` in pass p >= 1, used only as a KV operand: unique in
 * every group and clear of the trunk's ids and the MTP head's (n_layer). */
constexpr int kLoopVlBase = 64;
inline int loop_vl(int p, int l, int core_start, int n_core) {
    return kLoopVlBase + (p - 1) * n_core + (l - core_start);
}

/* One lora_expand: `t`'s first R columns against B [N, R] into columns [col0, col0 + N) of `y`. */
struct LoopExpand {
    rad_op  op = 0;
    rad_buf y = 0;
    int64_t pitch = 0, col0 = 0, N = 0;
    const uint16_t* B = nullptr;            /* device, bf16 */
    /* For the one-launch form: B without the zero padding, [N, rc], and which rc columns of t
     * each run of the output's columns reads (loopk.h, LoopkSiteCall::Out::seg). Null: B as it
     * is. */
    const uint16_t* Bc = nullptr;
    const int32_t*  seg = nullptr;
    int64_t rc = 0;
    /* For a wide step (kLoopWideRows): the output as runs of columns that each read one module's
     * rank block, columns [j0, j0 + rw) of `t`, against that module's own B [N, rw]. n_run 0: the
     * site is one module, or the form is off, and the padded expand above is issued. */
    struct Run {
        rad_op  op = 0;
        int64_t col0 = 0, N = 0, j0 = 0;
        const uint16_t* B = nullptr;        /* device, bf16, [N, rw] */
    };
    int     n_run = 0;
    Run     run[4];
    int64_t rw = 0;
};

/* A step of more rows than this takes the wide forms (RADIANCE_LOOP_PREFILL, default on). */
constexpr int64_t kLoopWideRows = 64;
/* ...and only an output of at least this many columns is expanded in runs. */
constexpr int64_t kLoopWideMinCols = 128;

/* One LoRA site: a lora_shrink of the projection(s)' shared plain input against the stacked A
 * [R, K], then one expand per output buffer (their B zero-padded over the stacked rank). */
struct LoopSite {
    rad_op  op_shrink = 0;
    rad_buf x = 0;
    int64_t x_pitch = 0, K = 0, R = 0;
    const uint16_t* A = nullptr;            /* device, bf16 */
    int     n_out = 0;
    LoopExpand out[3];
    /* The one-launch forms (0: not declared, the pair is issued at every height). */
    rad_op  op_fused = 0;       /* loop_lora_site over every output */
    rad_op  op_fused0 = 0;      /* ...over output 0 alone, writing t (the feed-forward's router hook) */
    rad_op  op_exp1 = 0;        /* loop_expand of output 1 from that t (its shared gate_up hook) */
    bool on() const { return op_shrink != 0 && R > 0; }
};

struct Loop;

/* A layer as a looped pass (or the coda) issues it. Its blocks' hooks point at it, so a LoopLayer
 * never moves once wired (Loop's vectors are sized before any is). */
struct LoopLayer {
    const Loop* L = nullptr;
    int      layer = 0;                     /* the real layer: weights, routing rows, cvec */
    int      pass = 0;                      /* 1..T-1; 0 for a coda layer (the dump's file names) */
    bool     full = false;
    LoopSite in, out, ffn, down;
    /* The cross-pass mixer in front of this layer (core passes only), device. */
    const float*    mix_k1 = nullptr;       /* [D] f32: 1 + delta_kappa + slot */
    const float*    mix_g  = nullptr;       /* [D] f32: gamma + slot */
    const uint16_t* mix_B  = nullptr;       /* [D, R_mix] bf16 */
    /* The layer the step issues: the real layer as declared, with its blocks' hooks pointing at
     * this LoopLayer, a pass's virtual layer id, and the unfused router and shared gate_up
     * (loop_wire). Set once declare is done with the real layers. */
    Layer    lay;
};

struct Loop {
    bool on = false;
    int  T = 1;
    int  core_start = 0, core_end = 0, n_coda = 0;
    int  n_core() const { return core_end - core_start; }
    /* Whether the control vector's projection also follows a looped pass's FFN write. Strata
     * applies it on every pass (plan/looped-qfn/out/ref/STRATA-CVEC.md), which is also the stock
     * layer's own semantics; RADIANCE_LOOP_CVEC=pass0 keeps it to pass 0. */
    bool cvec_in_passes = true;
    /* RADIANCE_LOOP_DUMP (loop_qwen4exp.inc.h): steps dumped so far on this rank, and the step
     * being dumped (-1: none). Debugging only; touched by the rank's own thread. */
    mutable int dump_step = 0, dump_cur = -1;
    std::shared_ptr<const loopq::Adapter> ad;
    std::string path;                          /* the adapter file, for the load line */

    int64_t D = 0, R_mix = 0, R_ent = 0, t_pitch = 0;
    rad_buf b_h = 0;
    rad_buf b_anchor = 0, b_cat = 0, b_zmix = 0, b_tent = 0, b_t = 0;      /* PERSIST */
    rad_op  op_entry_pre = 0, op_scale = 0, op_copy = 0;
    rad_op  op_ent_shrink = 0, op_ent_expand = 0, op_mix_shrink = 0, op_mix_expand = 0;
    /* A mixer's one-launch form, for steps of at most `fused_rows` rows (as the sites' forms:
     * RADIANCE_LOOP_FUSED_ROWS, default 64; 0: never). */
    rad_op  op_mix_apply = 0;
    int64_t fused_rows = 64;
    /* The wide step's forms (kLoopWideRows): whether the sites' and the mixers' are issued, and
     * the mixer's loop_expand declared for every height. */
    bool    wide = true, wide_mix = true;
    rad_op  op_mix_wide = 0;

    /* The rank's device allocation and the arrays in it. */
    void*   dev = nullptr;
    int64_t dev_bytes = 0;
    const int32_t*  slot0 = nullptr;        /* [max_tok] zeros: every row takes slot 0 */
    const float*    ones = nullptr;         /* [max N] ones: a LoRA expand's scale */
    const float*    ent_ws = nullptr;       /* [D] */
    const uint16_t* ent_A = nullptr;        /* [R_ent, 2D] */
    const uint16_t* ent_B = nullptr;        /* [D, R_ent] */
    const uint16_t* mix_A = nullptr;        /* [n_core * R_mix, D] */
    std::vector<const float*> ent_gs, ent_gm;       /* [T-1] x [D] */

    std::vector<std::vector<LoopLayer>> pass;       /* [T-1][n_core] */
    std::vector<LoopLayer> coda;                    /* [n_coda] */

    /* Whether the adapter puts a LoRA on layer l (a core layer in a pass, or a coda layer). */
    bool touches(int64_t l) const { return on && l >= core_start && l < core_end + n_coda; }
    const LoopLayer* coda_at(int64_t l) const {
        return on && l >= core_end && l < core_end + n_coda ? &coda[(size_t)(l - core_end)]
                                                            : nullptr;
    }
};

#endif /* LOOPED_QFN_LOOP_QWEN4EXP_H */
