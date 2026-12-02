/* plugin/loopk/loopk.cpp -- schemas, rows, argument readers and the export block. Host code only. */
#include "loopk.h"
#include "rad_abi_layout.h"

#include <cmath>
#include <cstring>

namespace {

#define PI(k)  { (k), RAD_P_INT, RAD_REQUIRED, 0 }
#define PF(k)  { (k), RAD_P_F64, RAD_REQUIRED, 0 }
#define PS(k)  { (k), RAD_P_STR, RAD_REQUIRED, 0 }
const RadParamSpec kEntryParams[] = { PI("M"), PI("n"), PI("hc"), PF("eps"), PS("dtype") };
const RadParamSpec kScaleParams[] = { PI("M"), PI("n"), PS("dtype") };
#undef PI
#undef PF
#undef PS

const RadOperandSpec kEntryOperands[] = {
    { "anchor", RAD_OPD_IN,  0 },
    { "m",      RAD_OPD_IN,  0 },
    { "w_s",    RAD_OPD_IN,  0 },
    { "gs",     RAD_OPD_IN,  0 },
    { "cat",    RAD_OPD_OUT, 0 },
    { "h",      RAD_OPD_OUT, 0 },
};
const RadOperandSpec kScaleOperands[] = {
    { "x",     RAD_OPD_IN,  0 },
    { "scale", RAD_OPD_IN,  1 },
    { "y",     RAD_OPD_OUT, 0 },
};

const RadOpSchema kSchemas[LOOPK_N_OPS] = {
    { "loop_entry_pre", kEntryParams, 5, kEntryOperands, 6,
      "The looped adapter's workspace-entry norms and state mix over [M, hc*n] rows of hc streams "
      "of n: rms_x[s] = sqrt(mean(x[s]^2) + eps) per row and stream for x in {anchor, m}; cat = "
      "[bf16(m / rms_m) | bf16(anchor / rms_a)], [M, 2*hc*n]; h = bf16(anchor + gs * ((m / rms_m) "
      "* w_s * rms_a - anchor)). f32 throughout, one rounding a stored value; w_s and gs are "
      "[hc*n] f32; h may be m." },
    { "loop_scale_cols", kScaleParams, 3, kScaleOperands, 3,
      "y[m, k] = bf16(x[m, k] * scale[k]) over [M, n] bf16 rows, scale [n] f32; without scale, "
      "y = x. y may be x." },
};

const RadConstraint kEntryC[] = {
    RAD_CGE("M", 1), RAD_CGE("n", 1), RAD_CGE("hc", 1), RAD_CLE("hc", 8), RAD_CIN("dtype", "bf16"),
};
const RadConstraint kScaleC[] = {
    RAD_CGE("M", 1), RAD_CGE("n", 1), RAD_CIN("dtype", "bf16"),
};

/* A dense-enough [rows, cols] view: unit column stride, any row pitch >= cols. Rank 3 and up with
 * contiguous trailing dimensions is read as its flattened row. */
bool rows_of(const RadTensor* t, uint32_t dt, int64_t cols, int64_t* rows, int64_t* ld) {
    if (!t || !t->data || t->dtype != dt || t->rank < 1) return false;
    if (t->rank == 1) {
        if (t->shape[0] != cols || t->stride[0] != 1) return false;
        *rows = 1; *ld = cols;
        return true;
    }
    int64_t span = 1;
    uint32_t i = t->rank;
    while (span < cols && i > 0) {
        --i;
        if (i + 1 < t->rank && t->stride[i] != t->stride[i + 1] * t->shape[i + 1]) return false;
        span *= t->shape[i];
    }
    if (span != cols || t->stride[t->rank - 1] != 1) return false;
    int64_t n = 1;
    for (uint32_t d = 0; d < i; ++d) n *= t->shape[d];
    for (uint32_t d = 0; d + 1 < i; ++d)
        if (t->stride[d] != t->stride[d + 1] * t->shape[d + 1]) return false;
    *rows = n;
    *ld = i > 0 ? t->stride[i - 1] : cols;
    return *ld >= cols;
}

bool vec_of(const RadTensor* t, int64_t n) {
    return t && t->data && t->dtype == RAD_F32 && rad_tensor_numel(t) >= n &&
           (t->rank == 0 || t->stride[t->rank - 1] == 1);
}

const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL, "loopk", "0.1.0",
    "Looped Qwen4-Exp adapter: workspace-entry norms and state mix, column scale / copy", "gfx1201",
};

}  /* namespace */

int loopk_schema_count() { return LOOPK_N_OPS; }
const RadOpSchema* loopk_schema_at(int i) {
    return i >= 0 && i < LOOPK_N_OPS ? &kSchemas[i] : nullptr;
}

RadKernelInfo loopk_row(int op, RadLaunchFn launch, const char* name, int domain) {
    RadKernelInfo r{};
    r.name = name;
    r.op = kSchemas[op].op;
    r.family = "norm";
    if (op == 0) {
        r.computes = "the workspace entry's two grouped RMS norms, their gain-free bf16 rows and "
                     "the RMS-matched state mix: one block a row, the sums of squares in a fixed "
                     "order";
        r.shape = "any M, n and hc <= 8";
        r.constraints = kEntryC;
        r.n_constraints = (int)(sizeof kEntryC / sizeof kEntryC[0]);
    } else {
        r.computes = "bf16 rows times an f32 column vector, or a copy";
        r.shape = "any M and n";
        r.constraints = kScaleC;
        r.n_constraints = (int)(sizeof kScaleC / sizeof kScaleC[0]);
    }
    r.dtypes = "bf16 rows, f32 vectors, f32 arithmetic";
    r.domain = domain;
    r.priority = domain == RAD_DOMAIN_DEVICE ? 100 : 0;
    r.launch = launch;
    return r;
}

int loopk_entry_args(const RadArgs* a, LoopkEntryCall* out) {
    if (!a || !out || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor *A = rad_arg_in(a, 0), *Mt = rad_arg_in(a, 1), *WS = rad_arg_in(a, 2);
    const RadTensor *GS = rad_arg_in(a, 3), *CAT = rad_arg_in(a, 4), *H = rad_arg_in(a, 5);
    if (!A || !Mt || !WS || !GS || !CAT || !H) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", 0), hc = rad_args_geti_or(a, "hc", 0);
    const double eps = rad_args_getf_or(a, "eps", 1e-6);
    if (n <= 0 || hc <= 0 || hc > 8 || !std::isfinite(eps) || eps < 0) return RAD_E_SHAPE;
    const int64_t D = n * hc;
    LoopkEntryCall c{};
    int64_t ra = 0, rm = 0, rc = 0, rh = 0;
    if (!rows_of(A, RAD_BF16, D, &ra, &c.a_ld) || !rows_of(Mt, RAD_BF16, D, &rm, &c.m_ld) ||
        !rows_of(CAT, RAD_BF16, 2 * D, &rc, &c.cat_ld) || !rows_of(H, RAD_BF16, D, &rh, &c.h_ld))
        return RAD_E_SHAPE;
    if (!vec_of(WS, D) || !vec_of(GS, D)) return RAD_E_SHAPE;
    /* The step's rows are h's view; the others must cover them. */
    if (rh <= 0 || ra < rh || rm < rh || rc < rh || rh > 0x7fffffff) return RAD_E_SHAPE;
    c.anchor = (const uint16_t*)A->data;
    c.m = (const uint16_t*)Mt->data;
    c.w_s = (const float*)WS->data;
    c.gs = (const float*)GS->data;
    c.cat = (uint16_t*)CAT->data;
    c.h = (uint16_t*)H->data;
    c.M = rh; c.n = n; c.hc = hc;
    c.eps = (float)eps;
    *out = c;
    return RAD_OK;
}

int loopk_scale_args(const RadArgs* a, LoopkScaleCall* out) {
    if (!a || !out || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *X = rad_arg_in(a, 0), *S = rad_arg_in(a, 1), *Y = rad_arg_in(a, 2);
    if (!X || !Y) return RAD_E_INVAL;
    if (S && (S->dtype == RAD_DT_INVALID || !S->data)) S = nullptr;
    const int64_t n = rad_args_geti_or(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    LoopkScaleCall c{};
    int64_t rx = 0, ry = 0;
    if (!rows_of(X, RAD_BF16, n, &rx, &c.x_ld) || !rows_of(Y, RAD_BF16, n, &ry, &c.y_ld))
        return RAD_E_SHAPE;
    if (S && !vec_of(S, n)) return RAD_E_SHAPE;
    if (ry <= 0 || rx < ry || ry > 0x7fffffff) return RAD_E_SHAPE;
    c.x = (const uint16_t*)X->data;
    c.scale = S ? (const float*)S->data : nullptr;
    c.y = (uint16_t*)Y->data;
    c.M = ry; c.n = n;
    *out = c;
    return RAD_OK;
}

/* ---------------------------------------------------------------- exports */
extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
/* A mixed library: device rows first, their host references behind. A build without a gfx12
 * target (LOOPK_WITH_DEVICE unset, plugin/loopk/CMakeLists.txt) has the host rows alone. */
#ifdef LOOPK_WITH_DEVICE
enum { LOOPK_N_DEV = LOOPK_N_OPS };
#else
enum { LOOPK_N_DEV = 0 };
#endif
extern "C" int rad_plugin_reference(void) { return 0; }
extern "C" int rad_kernel_reference(int i) { return i >= LOOPK_N_DEV ? 1 : 0; }
extern "C" int rad_kernel_schema_count(void) { return loopk_schema_count(); }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) { return loopk_schema_at(i); }
extern "C" int rad_kernel_count(void) { return LOOPK_N_DEV + LOOPK_N_OPS; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    static const RadKernelInfo rows[LOOPK_N_DEV + LOOPK_N_OPS] = {
#ifdef LOOPK_WITH_DEVICE
        loopk_row(0, loopk_dev_entry_pre,  "loopk_entry_pre",      RAD_DOMAIN_DEVICE),
        loopk_row(1, loopk_dev_scale_cols, "loopk_scale_cols",     RAD_DOMAIN_DEVICE),
#endif
        loopk_row(0, loopk_ref_entry_pre,  "ref_loopk_entry_pre",  RAD_DOMAIN_HOST),
        loopk_row(1, loopk_ref_scale_cols, "ref_loopk_scale_cols", RAD_DOMAIN_HOST),
    };
    return i >= 0 && i < LOOPK_N_DEV + LOOPK_N_OPS ? &rows[i] : nullptr;
}
/* Both device kernels touch only their operands. */
extern "C" int rad_kernel_concurrent(int i) { return i >= 0 && i < LOOPK_N_DEV ? 1 : 0; }
