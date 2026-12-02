/* loop_adapter.h -- the looped Qwen4-Exp adapter on the host: the safetensors file, its config, and
 * the per-pass fold of every module into the arrays the plugin uploads.
 *
 * Pure host code with no engine dependency beyond rad_plugin.h's bf16 conversion, so the plugin
 * and tests/loop_module_test.cpp run the same loader and the same folds.
 *
 * The math is plan/looped-qfn/out/spike/SPIKE.md section 4 (from Strata's vLLM plugin, layers.py):
 *
 *   pass p = 1..T-1:  p_idx = p - 1, rem_idx = T - 1 - p, each clamped to [0, min(n_slots-1, max_slot)]
 *   slot(X) = X_pass[p_idx] + X_rem[rem_idx]
 *   LoRA   gate[j] = 1 + pass_delta[p_idx][j] + rem_delta[rem_idx][j];  B_eff = B * (gate * alpha/r)
 *          y += (x @ A^T) @ B_eff^T                      A and B_eff rounded to bf16 (as vLLM folds)
 *   coda   the same with gate = 1
 *   Entry  gs = tanh(g_state_base + slot(g_state));  gm = g_mix_base + slot(g_mix)
 *          out = a + gs * (gn(m; w_s) * rms(a) - a) + gm * ([gn(m; w_s) | gn(a; w_a)] @ Ea^T) @ Eb^T
 *   Mix_i  out = x * (1 + dk) + g * (gn(m; w) @ Ma^T) @ Mb^T,  g = gamma + slot, dk = delta_kappa + slot
 *
 * As built, every norm gain is folded into the columns of the matrix that reads the norm
 * (Ea' = Ea * [w_s | w_a], Ma' = Ma * w), so the card holds the gain-free rows gn(.; 1) once and
 * the low-rank products are plain lora_shrink / lora_expand pairs.
 */
#ifndef LOOPED_QFN_LOOP_ADAPTER_H
#define LOOPED_QFN_LOOP_ADAPTER_H

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace loopq {

struct Config {
    int    core_start = 16, core_end = 32;
    int    lora_rank = 16;
    double lora_alpha = 32.0;
    int    mixer_rank = 128, entry_rank = 128;
    int    coda_layers = 8;
    bool   per_pass = true;
    std::string mode = "gated_workspace";
    double cd_omega = 0.0;
    /* The slot cap, max_slot = t_max - 2; 0 is none (indices clamp to n_slots - 1 only). The two
     * references differ: vLLM's `_effective_max_slot` reads the sidecar's `t_max` (null here, so no
     * cap), Strata defaults t_max to 3 and the null does not override it (cap 1). They agree for
     * T <= 3, where no index reaches 1 + 1. The default here is vLLM's, which the phase 1
     * reference and its T = 4 goldens follow; RADIANCE_LOOP_TMAX=3 gives Strata's. */
    int    t_max = 0;
    int    max_slot() const { return t_max >= 2 ? t_max - 2 : -1; }
};

struct TensorView {
    const float* data = nullptr;       /* F32, little-endian, in the mapped file */
    std::vector<int64_t> shape;
    bool    ok() const { return data != nullptr; }
    int64_t numel() const { int64_t n = 1; for (int64_t s : shape) n *= s; return shape.empty() ? 0 : n; }
    int64_t dim(size_t i) const { return i < shape.size() ? shape[i] : 0; }
};

/* The mapped file. Shared by every rank and slot of a process (open() caches by path). */
class Adapter {
public:
    /* `st_path` is ckpt_final.safetensors; the config is the sibling `<stem>.json` when present
     * (defaults otherwise). Null with `*err` set on any failure. */
    static std::shared_ptr<const Adapter> open(const std::string& st_path, std::string* err);
    ~Adapter();

    bool       has(const std::string& name) const { return idx_.count(name) != 0; }
    TensorView get(const std::string& name) const;
    const Config& cfg() const { return cfg_; }
    const std::string& path() const { return path_; }
    size_t n_tensors() const { return idx_.size(); }
    /* The wide stream's width (hc * hidden), from workspace_entry.g_mix_base; 0 if absent. */
    int64_t wide() const;

private:
    struct Ent { std::vector<int64_t> shape; uint64_t lo = 0, hi = 0; };
    std::string path_;
    Config cfg_;
    std::map<std::string, Ent> idx_;
    void*  map_ = nullptr;
    size_t map_len_ = 0;
    const uint8_t* data0_ = nullptr;   /* first byte after the header */
};

/* The clamped (pass, remaining) slot indices of pass p of T. */
void slot_idx(const Config& c, int T, int p, int64_t n_slots, int* pi, int* ri);

/* One module's folded pair, f32: A [r, in], B_eff [out, r]. `p` <= 0 folds no pass terms (coda). */
struct LoraPair {
    std::vector<float> A, B;
    int64_t r = 0, in = 0, out = 0;
    bool ok() const { return r > 0; }
};
LoraPair fold_lora(const Adapter& ad, const std::string& prefix, int T, int p);

struct Span { int64_t lo = 0, hi = 0; int64_t n() const { return hi - lo; } };

/* The A rows of several modules stacked, each cut to columns `cols` of its input: [sum r, K] bf16.
 * A missing module (not ok()) contributes `r_each` zero rows, so the stacked rank and every
 * module's column offset in `t` stay fixed across layers. */
std::vector<uint16_t> stack_a(const std::vector<const LoraPair*>& mods, Span cols, int64_t r_each);

/* A zero-padded B over a stacked rank: the pieces' row spans one after another, each piece's r
 * columns at column `j0`: [sum rows, R] bf16. Exact: a zero column adds +0 to the f32 sum. */
struct BPiece { const LoraPair* p = nullptr; Span rows; int64_t j0 = 0; };
std::vector<uint16_t> stack_b(const std::vector<BPiece>& pieces, int64_t R);

/* The workspace entry. A' is entry_a with the two norm gains folded into its columns. */
struct EntryHost {
    std::vector<uint16_t> A;      /* [R, 2D] bf16 */
    std::vector<uint16_t> B;      /* [D, R] bf16 */
    std::vector<float>    w_s;    /* [D]: norm_s.weight, for the RMS-matched state */
    int64_t R = 0, D = 0;
    bool ok() const { return R > 0; }
};
EntryHost entry_static(const Adapter& ad);
/* gs = tanh(g_state...), gm = g_mix... of pass p of T. */
bool entry_pass(const Adapter& ad, int T, int p, std::vector<float>* gs, std::vector<float>* gm);

/* The cross-pass mixers of the core's n layers. A_all stacks every mixer's A' (gain folded). */
struct MixerHost {
    std::vector<uint16_t> A_all;                 /* [n * R, D] bf16 */
    std::vector<std::vector<uint16_t>> B;        /* n x [D, R] bf16 */
    int64_t R = 0, D = 0, n = 0;
    bool ok() const { return R > 0; }
};
MixerHost mixer_static(const Adapter& ad);
/* g and k1 = 1 + dk of mixer i in pass p of T. */
bool mixer_pass(const Adapter& ad, int i, int T, int p, std::vector<float>* g, std::vector<float>* k1);

/* The module key of a core step or a coda layer: "core_steps.3.layer.self_attn.q_proj". */
std::string core_key(int i, const char* module);
std::string coda_key(int j, const char* module);

}  /* namespace loopq */

#endif /* LOOPED_QFN_LOOP_ADAPTER_H */
