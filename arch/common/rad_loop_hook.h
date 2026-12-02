/* rad_loop_hook.h -- LOOP: the one thing the shared blocks know about the looped adapter of
 * arch/qwen4exp_fp8/loop/ (docs/LOOP.md): a callback issued at fixed sites of a block's step, and
 * one flag a MoeQ reads at declare.
 *
 * Every GdnQ, AttnGatedQ and MoeQ carries a `LoopHook loop` by value. Unset (no callback, no flag)
 * it issues nothing and changes nothing: every plugin's blocks, and qwen4exp's own with no adapter,
 * issue exactly what upstream issues. The looped plugin sets the callback only on the block copies
 * a looped pass (or a coda layer) issues; the callback issues that site's low-rank adapter ops
 * (lora_shrink / lora_expand over the projection's own plain bf16 input and output), so a block
 * knows nothing of the adapter's shapes, pools or pass. A hooked MoeQ copy takes the unfused router
 * and shared gate_up (the loop sets its `router_fused_rows` and `sh_gated_rows` to 0), so the
 * plain outputs the hooks read exist on it.
 *
 * Sites, in issue order within a block:
 *   gdn    kLoopGdnIn     after in_proj_qkv|z and in_proj_a|b wrote `in.x` and `ab`
 *          kLoopGdnOut    after out_proj wrote the block's partial sum, before any reduce
 *   attn   kLoopAttnIn    after the q|gate, k and v projections, before the prologue reads them
 *          kLoopAttnOut   after o_proj wrote the block's partial sum, before any reduce
 *   moe    kLoopFfnRouter after the router GEMM wrote the logits, before top-k
 *          kLoopFfnSgu    after the shared expert's gate_up GEMM, before its SwiGLU quantiser
 *          kLoopFfnDown   after the shared expert's down projection, before the gather
 *
 * `T` is the step's rows; `[r0, r0 + rows)` the rows this issue covers (a MoE pass; the whole step
 * for the other blocks).
 *
 * Flag (declare): `want_sff_x`, MoeQ: the shared expert's SwiGLU quantiser also writes its
 * unrotated bf16 product (`sff.x`), the plain input of down_proj that the down LoRA reads. The
 * codes are the same bytes either way. Set on the real layers the adapter touches.
 */
#ifndef RAD_LOOP_HOOK_H
#define RAD_LOOP_HOOK_H

#include <cstdint>

struct RadCtx;

namespace rad {
namespace arch {

enum LoopSiteId {
    kLoopGdnIn = 0, kLoopGdnOut, kLoopAttnIn, kLoopAttnOut,
    kLoopFfnRouter, kLoopFfnSgu, kLoopFfnDown,
};

struct LoopHook {
    void (*fn)(const void* u, RadCtx* c, int site, int64_t T, int64_t r0, int64_t rows) = nullptr;
    const void* u = nullptr;
    bool want_sff_x = false;
    void at(RadCtx* c, int site, int64_t T, int64_t r0, int64_t rows) const {
        if (fn) fn(u, c, site, T, r0, rows);
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_LOOP_HOOK_H */
