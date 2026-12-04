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
const RadParamSpec kNormParams[] = { PI("M"), PI("n") };
const RadParamSpec kSiteParams[] = { PI("M"), PI("K"), PI("R"), PS("dtype") };
const RadParamSpec kExpandParams[] = { PI("M"), PI("N"), PI("R"), PS("dtype") };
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
const RadOperandSpec kNormOperands[] = {
    { "h",      RAD_OPD_IN,  0 },
    { "anchor", RAD_OPD_IN,  0 },
    { "out",    RAD_OPD_OUT, 0 },
};
const RadOperandSpec kSiteOperands[] = {
    { "x",       RAD_OPD_IN,    0 },
    { "lora_a",  RAD_OPD_IN,    0 },
    { "lora_b0", RAD_OPD_IN,    0 },
    { "y0",      RAD_OPD_INOUT, 0 },
    { "lora_b1", RAD_OPD_IN,    1 },
    { "y1",      RAD_OPD_INOUT, 1 },
    { "lora_b2", RAD_OPD_IN,    1 },
    { "y2",      RAD_OPD_INOUT, 1 },
    { "scale",   RAD_OPD_IN,    1 },
    { "t",       RAD_OPD_OUT,   1 },
    { "seg0",    RAD_OPD_IN,    1 },
    { "seg1",    RAD_OPD_IN,    1 },
    { "seg2",    RAD_OPD_IN,    1 },
};
const RadOperandSpec kExpandOperands[] = {
    { "t",      RAD_OPD_IN,    0 },
    { "lora_b", RAD_OPD_IN,    0 },
    { "y",      RAD_OPD_INOUT, 0 },
    { "g",      RAD_OPD_IN,    1 },
    { "k1",     RAD_OPD_IN,    1 },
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
    { "loop_lora_site", kSiteParams, 4, kSiteOperands, 13,
      "A low-rank adapter site in one launch, for steps of few rows: t[m, j] = sum_k x[m, k] * "
      "lora_a[j, k] (f32, R <= 128), then y_i[m, n] = y_i[m, n] + s * sum_j t[m, j] * "
      "lora_b_i[n, j] for each given output i of up to three, s = scale[n] for output 0 where "
      "scale is given and 1 otherwise. x, lora_a [R, K] and lora_b_i [N_i, R] are bf16; y_i is "
      "`dtype` (bf16: f32 arithmetic, one rounding a value; or f32). Where t [M, R] f32 is "
      "given it is written too. With seg_i ([8] i32: four ascending column ends, four j0) "
      "lora_b_i is [N_i, r] and column n reads t[m, j0_q .. j0_q + r) for the first q with n < "
      "end_q. Each sum is taken in a fixed order (loopk.hip)." },
    { "loop_expand", kExpandParams, 4, kExpandOperands, 5,
      "y[m, n] = y[m, n] * k1[n] + g[n] * sum_j t[m, j] * lora_b[n, j] over [M, N] rows of "
      "`dtype` (bf16 or f32), t [M, R] f32 (R <= 128), lora_b [N, R] bf16, g and k1 [N] f32 and "
      "each 1 where absent; the sum over j in order, f32 arithmetic, one rounding a value." },
    { "loop_row_norm", kNormParams, 2, kNormOperands, 3,
      "out[m, 0] = sum_k (h[m, k] - anchor[m, k])^2 and out[m, 1] = sum_k anchor[m, k]^2 over "
      "[M, n] bf16 rows, f32 arithmetic, the sums in a fixed order (loopk.hip), so the host row "
      "gives the same bytes. The loop's exit gate reads the pair." },
};

const RadConstraint kEntryC[] = {
    RAD_CGE("M", 1), RAD_CGE("n", 1), RAD_CGE("hc", 1), RAD_CLE("hc", 8), RAD_CIN("dtype", "bf16"),
};
const RadConstraint kScaleC[] = {
    RAD_CGE("M", 1), RAD_CGE("n", 1), RAD_CIN("dtype", "bf16"),
};
const RadConstraint kNormC[] = {
    RAD_CGE("M", 1), RAD_CGE("n", 1),
};
const RadConstraint kSiteC[] = {
    RAD_CGE("M", 1), RAD_CGE("K", 1), RAD_CGE("R", 1), RAD_CLE("R", LOOPK_SITE_MAX_R),
    RAD_CIN("dtype", "bf16 f32"),
};
const RadConstraint kExpandC[] = {
    RAD_CGE("M", 1), RAD_CGE("N", 1), RAD_CGE("R", 1), RAD_CLE("R", LOOPK_SITE_MAX_R),
    RAD_CIN("dtype", "bf16 f32"),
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
    "Looped Qwen4-Exp adapter: workspace-entry norms and state mix, column scale / copy, one-launch "
    "LoRA site and expand", "gfx1201",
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
    r.family = (op == 2 || op == 3) ? "lora" : "norm";
    r.dtypes = "bf16 rows, f32 vectors, f32 arithmetic";
    if (op == 2) {
        r.computes = "a LoRA site in one launch: one block of 1,024 threads a row (or a few, each "
                     "repeating the shrink) takes t = A x into LDS as R x S ordered partials "
                     "combined pairwise, then every output's y += B t, one ordered sum a value";
        r.shape = "any M (meant for <= 64), any K, R <= 128, up to three outputs";
        r.dtypes = "bf16 x, A and B; f32 t and scale; bf16 or f32 y";
        r.constraints = kSiteC;
        r.n_constraints = (int)(sizeof kSiteC / sizeof kSiteC[0]);
    } else if (op == 3) {
        r.computes = "y = y * k1 + g * (B t) from a given t: one ordered sum a value, a block of "
                     "1,024 threads a 1,024 columns of a row";
        r.shape = "any M (meant for <= 64), any N, R <= 128";
        r.dtypes = "f32 t, g and k1; bf16 B; bf16 or f32 y";
        r.constraints = kExpandC;
        r.n_constraints = (int)(sizeof kExpandC / sizeof kExpandC[0]);
    } else if (op == 4) {
        r.computes = "the two per-row sums of squares the loop's exit gate reads: sum (h - anchor)^2 "
                     "and sum anchor^2, one block a row, the sums in a fixed order";
        r.shape = "any M and n";
        r.constraints = kNormC;
        r.n_constraints = (int)(sizeof kNormC / sizeof kNormC[0]);
    } else if (op == 0) {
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

int loopk_norm_args(const RadArgs* a, LoopkNormCall* out) {
    if (!a || !out || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *H = rad_arg_in(a, 0), *A = rad_arg_in(a, 1), *O = rad_arg_in(a, 2);
    if (!H || !A || !O) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    LoopkNormCall c{};
    int64_t rh = 0, ra = 0, ro = 0;
    if (!rows_of(H, RAD_BF16, n, &rh, &c.h_ld) || !rows_of(A, RAD_BF16, n, &ra, &c.a_ld) ||
        !rows_of(O, RAD_F32, 2, &ro, &c.o_ld))
        return RAD_E_SHAPE;
    /* The step's rows are h's view; anchor and out must cover them. */
    if (rh <= 0 || ra < rh || ro < rh || rh > 0x7fffffff) return RAD_E_SHAPE;
    c.h = (const uint16_t*)H->data;
    c.anchor = (const uint16_t*)A->data;
    c.out = (float*)O->data;
    c.M = rh; c.n = n;
    *out = c;
    return RAD_OK;
}

namespace {

/* A LoRA factor [rows, cols] bf16, dense. */
bool factor_of(const RadTensor* t, int64_t* rows, int64_t cols) {
    if (!t || !t->data || t->dtype != RAD_BF16 || t->rank != 2 || t->shape[1] != cols ||
        t->stride[1] != 1 || t->stride[0] != cols || t->shape[0] <= 0)
        return false;
    *rows = t->shape[0];
    return true;
}
const RadTensor* opt_arg(const RadArgs* a, int i) {
    if (i >= a->n_t) return nullptr;
    const RadTensor* t = rad_arg_in(a, i);
    return t && t->data && t->dtype != RAD_DT_INVALID ? t : nullptr;
}
/* The fixed split of the shrink: S, the largest power of two with R * S <= 1,024 threads. */
void site_split(LoopkSiteCall* c) {
    int64_t S = 1;
    while (S * 2 * c->R <= LOOPK_SITE_THREADS && S * 2 <= c->K) S *= 2;
    c->S = S;
    c->chunk = (c->K + S - 1) / S;
}
int site_y(const RadArgs* a, LoopkSiteCall* c, int o, const RadTensor* B, const RadTensor* Y,
           const RadTensor* seg) {
    const uint32_t ydt = c->y_f32 ? RAD_F32 : RAD_BF16;
    int64_t N = 0, rows = 0, ld = 0;
    (void)a;
    if (!B || B->rank != 2) return RAD_E_SHAPE;
    const int64_t r = seg ? B->shape[1] : c->R;
    if (r <= 0 || r > c->R || !factor_of(B, &N, r)) return RAD_E_SHAPE;
    if (seg && (seg->dtype != RAD_I32 || rad_tensor_numel(seg) < 8)) return RAD_E_SHAPE;
    c->out[o].r = r;
    c->out[o].seg = seg ? (const int32_t*)seg->data : nullptr;
    if (!rows_of(Y, ydt, N, &rows, &ld)) return RAD_E_SHAPE;
    if (o == 0) c->M = rows;
    else if (rows < c->M) return RAD_E_SHAPE;
    c->out[o].B = (const uint16_t*)B->data;
    c->out[o].y = Y->data;
    c->out[o].N = N;
    c->out[o].y_ld = ld;
    return RAD_OK;
}
int site_dtype(const RadArgs* a, LoopkSiteCall* c) {
    const char* dt = rad_args_gets_or(a, "dtype", "bf16");
    if (!std::strcmp(dt, "f32")) c->y_f32 = 1;
    else if (std::strcmp(dt, "bf16")) return RAD_E_SHAPE;
    return RAD_OK;
}

}  /* namespace */

int loopk_site_args(const RadArgs* a, LoopkSiteCall* out) {
    if (!a || !out || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *X = rad_arg_in(a, 0), *A = rad_arg_in(a, 1);
    if (!X || !A) return RAD_E_INVAL;
    LoopkSiteCall c{};
    int rc = site_dtype(a, &c);
    if (rc != RAD_OK) return rc;
    c.K = rad_args_geti_or(a, "K", 0);
    if (c.K <= 0 || !A->data || A->dtype != RAD_BF16 || A->rank != 2 || A->shape[1] != c.K ||
        A->stride[1] != 1 || A->stride[0] != c.K)
        return RAD_E_SHAPE;
    c.R = A->shape[0];
    if (c.R <= 0 || c.R > LOOPK_SITE_MAX_R) return RAD_E_SHAPE;
    for (int o = 0; o < LOOPK_SITE_OUTS; ++o) {
        const RadTensor *B = opt_arg(a, 2 + 2 * o), *Y = opt_arg(a, 3 + 2 * o);
        if (!B && !Y && o > 0) continue;
        if (!B || !Y || c.n_out != o) return RAD_E_SHAPE;      /* outputs are given in order */
        rc = site_y(a, &c, o, B, Y, opt_arg(a, 10 + o));
        if (rc != RAD_OK) return rc;
        c.n_out = o + 1;
    }
    int64_t rx = 0;
    if (!rows_of(X, RAD_BF16, c.K, &rx, &c.x_ld) || rx < c.M || c.M <= 0 || c.M > 0x7fffffff)
        return RAD_E_SHAPE;
    c.x = (const uint16_t*)X->data;
    c.A = (const uint16_t*)A->data;
    if (const RadTensor* S = opt_arg(a, 8)) {
        if (!vec_of(S, c.out[0].N)) return RAD_E_SHAPE;
        c.g = (const float*)S->data;
    }
    if (const RadTensor* T = opt_arg(a, 9)) {
        int64_t rt = 0;
        if (!rows_of(T, RAD_F32, c.R, &rt, &c.t_ld) || rt < c.M) return RAD_E_SHAPE;
        c.t = (float*)T->data;
    }
    site_split(&c);
    *out = c;
    return RAD_OK;
}

int loopk_expand_args(const RadArgs* a, LoopkSiteCall* out) {
    if (!a || !out || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *T = rad_arg_in(a, 0), *B = rad_arg_in(a, 1), *Y = rad_arg_in(a, 2);
    if (!T || !B || !Y || !B->data || B->rank != 2) return RAD_E_INVAL;
    LoopkSiteCall c{};
    int rc = site_dtype(a, &c);
    if (rc != RAD_OK) return rc;
    c.R = B->shape[1];
    if (c.R <= 0 || c.R > LOOPK_SITE_MAX_R) return RAD_E_SHAPE;
    rc = site_y(a, &c, 0, B, Y, nullptr);
    if (rc != RAD_OK) return rc;
    c.n_out = 1;
    int64_t rt = 0;
    if (!rows_of(T, RAD_F32, c.R, &rt, &c.t_ld) || rt < c.M || c.M <= 0 || c.M > 0x7fffffff)
        return RAD_E_SHAPE;
    c.t = (float*)T->data;
    if (const RadTensor* G = opt_arg(a, 3)) {
        if (!vec_of(G, c.out[0].N)) return RAD_E_SHAPE;
        c.g = (const float*)G->data;
    }
    if (const RadTensor* K1 = opt_arg(a, 4)) {
        if (!vec_of(K1, c.out[0].N)) return RAD_E_SHAPE;
        c.k1 = (const float*)K1->data;
    }
    c.S = 1; c.chunk = 0;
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
        loopk_row(2, loopk_dev_lora_site,  "loopk_lora_site",      RAD_DOMAIN_DEVICE),
        loopk_row(3, loopk_dev_expand,     "loopk_expand",         RAD_DOMAIN_DEVICE),
        loopk_row(4, loopk_dev_row_norm,   "loopk_row_norm",       RAD_DOMAIN_DEVICE),
#endif
        loopk_row(0, loopk_ref_entry_pre,  "ref_loopk_entry_pre",  RAD_DOMAIN_HOST),
        loopk_row(1, loopk_ref_scale_cols, "ref_loopk_scale_cols", RAD_DOMAIN_HOST),
        loopk_row(2, loopk_ref_lora_site,  "ref_loopk_lora_site",  RAD_DOMAIN_HOST),
        loopk_row(3, loopk_ref_expand,     "ref_loopk_expand",     RAD_DOMAIN_HOST),
        loopk_row(4, loopk_ref_row_norm,   "ref_loopk_row_norm",   RAD_DOMAIN_HOST),
    };
    return i >= 0 && i < LOOPK_N_DEV + LOOPK_N_OPS ? &rows[i] : nullptr;
}
/* Every device kernel touches only its operands. */
extern "C" int rad_kernel_concurrent(int i) { return i >= 0 && i < LOOPK_N_DEV ? 1 : 0; }
/* Every device row has a chained form (loopk.hip, r4dchain_*), and each waits in r4d_chain_wait,
 * which empties the scalar data cache behind its acquire: 2 (RadKernelChainFn). A library that
 * answered 1 would keep the packet processor's acquire on every chained packet of the engine. */
extern "C" int rad_kernel_chain(int i) { return i >= 0 && i < LOOPK_N_DEV ? 2 : 0; }
