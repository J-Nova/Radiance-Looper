/* loop_module_test.cpp -- the loop's modules on a card, against the phase 1 reference's golden
 * vectors (plan/looped-qfn/out/ref/golden, written by loop_ref.py from the real adapter).
 *
 * What runs is what the plugin issues, kernel for kernel: loopk's two device rows and the stock
 * libr4d's lora_shrink / lora_expand rows, over the arrays arch/qwen4exp_fp8/loop/loop_adapter.cpp folds (the
 * plugin's own loader and folds are compiled in). The launches are made directly through each
 * row's RadKernelInfo::launch, as the stock tree's device tests do (tests/glm_device_test.cpp); no
 * model is loaded and no server runs.
 *
 *   kernels   loopk's device rows against its host reference rows, byte for byte
 *   folds     gs / gm, g / dk, the LoRA gate and B_eff against the reference's
 *   entry     Entry_p(anchor, m) for (T, p) in (2,1) (3,1) (3,2) (4,1) (4,2) (4,3)
 *   mixer     Mix_{p,i}(x, m) for i in 0, 7, 15
 *   lora      every module of core steps 0 (delta net) and 3 (attention) and coda 0 and 3: the
 *             plain pair (rank 16) against delta_f32, and the plugin's stacked / zero-padded /
 *             rank-sliced form at two ranks against the same deltas
 *   glue      the whole extra-pass sequence with identity layers, T = 2 and 3
 *
 * Each line reports the largest absolute error, the largest error relative to the largest
 * magnitude of the truth, and the bound it is held to. Exit status 0 only if every bound holds;
 * 77 when there is no card, no adapter or no goldens.
 *
 * Run on a card with no server on it (ctest -R loop_module_test, label gpu), or by hand:
 *   LOOP_TEST_ADAPTER=<ckpt_final.safetensors> build/tests/loop_module_test [GOLDEN_DIR]
 */
#include "rad_abi.h"
#include "rad_device.h"
#include "rad_plugin.h"

#include "loop/loop_adapter.h"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

#ifndef LOOPK_LIB
#define LOOPK_LIB ""
#endif
#ifndef R4D_LIB
#define R4D_LIB ""
#endif
/* The adapter and the goldens: LOOP_TEST_ADAPTER / LOOP_TEST_GOLDEN in the environment, else the
 * CMake cache variables of the same names (loop_tests.cmake), else nothing (the test skips). */
#ifndef LOOP_TEST_ADAPTER_DEFAULT
#define LOOP_TEST_ADAPTER_DEFAULT ""
#endif
#ifndef LOOP_TEST_GOLDEN_DEFAULT
#define LOOP_TEST_GOLDEN_DEFAULT ""
#endif
std::string env_or(const char* name, const char* dflt) {
    const char* e = std::getenv(name);
    return e && *e ? e : dflt;
}

int g_fail = 0, g_checks = 0;
void bound(const char* what, double got, double limit) {
    ++g_checks;
    if (!(got <= limit)) {
        ++g_fail;
        printf("  FAIL %s: %.6g > %.6g\n", what, got, limit);
    }
}

/* ---------------------------------------------------------------- .npy (v1/v2, <f4, C order) */
struct Npy {
    std::vector<float> v;
    std::vector<int64_t> shape;
    bool ok = false;
    int64_t dim(size_t i) const { return i < shape.size() ? shape[i] : 0; }
};
Npy npy(const std::string& path) {
    Npy out;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return out;
    unsigned char h[12];
    if (std::fread(h, 1, 10, f) != 10 || std::memcmp(h, "\x93NUMPY", 6) != 0) { std::fclose(f); return out; }
    size_t hl = h[8] | (h[9] << 8);
    if (h[6] >= 2) {
        if (std::fread(h + 10, 1, 2, f) != 2) { std::fclose(f); return out; }
        hl |= ((size_t)h[10] << 16) | ((size_t)h[11] << 24);
    }
    std::string hdr(hl, '\0');
    if (std::fread(hdr.data(), 1, hl, f) != hl) { std::fclose(f); return out; }
    if (hdr.find("'<f4'") == std::string::npos || hdr.find("'fortran_order': False") == std::string::npos) {
        std::fclose(f);
        return out;
    }
    const size_t sp = hdr.find("'shape':");
    const size_t lp = hdr.find('(', sp), rp = hdr.find(')', sp);
    if (sp == std::string::npos || lp == std::string::npos || rp == std::string::npos) { std::fclose(f); return out; }
    int64_t n = 1;
    const char* p = hdr.c_str() + lp + 1;
    while (p < hdr.c_str() + rp) {
        char* e = nullptr;
        const long long d = std::strtoll(p, &e, 10);
        if (e == p) break;
        out.shape.push_back(d);
        n *= d;
        p = e;
        while (*p == ',' || *p == ' ') ++p;
    }
    out.v.resize((size_t)n);
    out.ok = std::fread(out.v.data(), 4, (size_t)n, f) == (size_t)n;
    std::fclose(f);
    return out;
}

/* ---------------------------------------------------------------- kernel libraries */
struct Plugin {
    void* handle = nullptr;
    int (*count)() = nullptr;
    const RadKernelInfo* (*at)(int) = nullptr;
    bool open(const char* path) {
        handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) { fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); return false; }
        count = (int (*)())dlsym(handle, "rad_kernel_count");
        at = (const RadKernelInfo* (*)(int))dlsym(handle, "rad_kernel_at");
        return count && at;
    }
    const RadKernelInfo* row(const char* name) const {
        for (int i = 0; i < count(); ++i) {
            const RadKernelInfo* r = at(i);
            if (r && r->name && !std::strcmp(r->name, name)) return r;
        }
        return nullptr;
    }
};

/* ---------------------------------------------------------------- device arrays */
RadStream g_s{};
void* g_scratch = nullptr;
const int64_t kScratch = (int64_t)256 << 20;

struct Dev {
    void* p = nullptr;
    int64_t bytes = 0;
    Dev() = default;
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() { if (p) rad_dev_free(p, RAD_MEM_DEVICE); }
    void alloc(int64_t n) {
        if (p) rad_dev_free(p, RAD_MEM_DEVICE);
        bytes = n;
        p = rad_dev_alloc(n > 0 ? n : 16, RAD_MEM_DEVICE);
        if (!p) { fprintf(stderr, "device allocation of %lld bytes failed\n", (long long)n); std::exit(1); }
    }
    template <class V> void up(const std::vector<V>& v) {
        alloc((int64_t)(v.size() * sizeof(V)));
        rad_memcpy_async(p, v.data(), bytes, g_s);
        rad_stream_sync(g_s);       /* `v` may be a temporary */
    }
    template <class V> std::vector<V> down() const {
        std::vector<V> v((size_t)bytes / sizeof(V));
        rad_memcpy_async(v.data(), p, bytes, g_s);
        rad_stream_sync(g_s);
        return v;
    }
    void zero() { rad_memset_async(p, 0, bytes, g_s); }
    void release() { if (p) rad_dev_free(p, RAD_MEM_DEVICE); p = nullptr; bytes = 0; }
};

/* [rows, cols] at `data`, row pitch `ld` elements. */
RadTensor mat(void* data, uint32_t dt, int64_t rows, int64_t cols, int64_t ld = 0) {
    RadTensor t{};
    t.data = data; t.dtype = dt; t.rank = 2;
    t.shape[0] = rows; t.shape[1] = cols;
    t.stride[0] = ld > 0 ? ld : cols; t.stride[1] = 1;
    return t;
}
RadTensor vec(void* data, uint32_t dt, int64_t n) {
    RadTensor t{};
    t.data = data; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = 1;
    return t;
}

int launch(const RadKernelInfo* k, std::vector<RadTensor> t, std::vector<RadParam> p) {
    RadArgs a{};
    a.t = t.data(); a.n_t = (int)t.size();
    a.p = p.data(); a.n_p = (int)p.size();
    a.world_size = 1;
    if (k->scratch) {
        const int64_t need = k->scratch(&a);
        if (need > kScratch) { fprintf(stderr, "%s needs %lld bytes of scratch\n", k->name, (long long)need); return RAD_E_SCRATCH; }
        a.scratch = g_scratch;
        a.scratch_bytes = kScratch;
    }
    const int rc = k->launch(&a, g_s);
    if (rc < 0) fprintf(stderr, "launch %s: %d\n", k->name, rc);
    return rc;
}

const RadKernelInfo *k_entry = nullptr, *k_scale = nullptr, *k_entry_ref = nullptr, *k_scale_ref = nullptr;
const RadKernelInfo *k_shrink = nullptr, *k_expand = nullptr, *k_shrink_s = nullptr, *k_expand_s = nullptr;
Dev g_slot0, g_ones;

/* t[M, R] (pitch t_ld) = x[M, K] (pitch x_ld) @ A[R, K]^T */
int shrink(const RadKernelInfo* k, void* x, int64_t x_ld, int64_t M, int64_t K, const Dev& A,
           int64_t R, void* t, int64_t t_ld) {
    RadTensor none{};
    return launch(k, { mat(x, RAD_BF16, M, K, x_ld), none, vec(g_slot0.p, RAD_I32, M),
                       mat(A.p, RAD_BF16, R, K), mat(t, RAD_F32, M, R, t_ld) },
                  { RAD_INT("M", M), RAD_INT("K", K), RAD_INT("R", R), RAD_INT("S", 1),
                    RAD_STR("dtype", "bf16") });
}
/* y[M, N] += scale[N] * (t[M, R] @ B[N, R]^T), y of dtype ydt */
int expand(const RadKernelInfo* k, void* t, int64_t t_ld, int64_t M, int64_t R, const Dev& B,
           int64_t N, void* scale, void* y, uint32_t ydt, int64_t y_ld = 0) {
    return launch(k, { mat(t, RAD_F32, M, R, t_ld), vec(g_slot0.p, RAD_I32, M),
                       mat(B.p, RAD_BF16, N, R), vec(scale, RAD_F32, N),
                       mat(y, ydt, M, N, y_ld) },
                  { RAD_INT("M", M), RAD_INT("N", N), RAD_INT("R", R), RAD_INT("S", 1),
                    RAD_STR("dtype", ydt == RAD_F32 ? "f32" : "bf16") });
}

std::vector<uint16_t> to_bf(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = rad_f32_to_bf16(v[i]);
    return o;
}
std::vector<float> from_bf(const std::vector<uint16_t>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = rad_bf16_to_f32(v[i]);
    return o;
}

struct Err { double abs = 0, rel = 0, ulp = 0; size_t n_diff = 0; };
/* `rows` > 0: the relative error is taken a row at a time (|d| / the row's largest |truth|). */
Err err(const std::vector<float>& got, const std::vector<float>& want, int64_t rows = 0) {
    Err e;
    if (got.size() != want.size()) { e.abs = e.rel = e.ulp = 1e30; return e; }
    const size_t n = want.size(), rn = rows > 0 ? n / (size_t)rows : n;
    for (size_t r0 = 0; r0 < n; r0 += rn) {
        double mx = 0;
        for (size_t i = r0; i < r0 + rn; ++i) mx = std::max(mx, (double)std::fabs(want[i]));
        for (size_t i = r0; i < r0 + rn; ++i) {
            const double d = std::fabs((double)got[i] - (double)want[i]);
            if (d != 0) ++e.n_diff;
            e.abs = std::max(e.abs, d);
            if (mx > 0) e.rel = std::max(e.rel, d / mx);
            /* in bf16 ulps of the truth (8 significant bits) */
            const double a = std::fabs((double)want[i]);
            if (d != 0 && a > 0) e.ulp = std::max(e.ulp, d / std::ldexp(1.0, std::ilogb(a) - 7));
        }
    }
    return e;
}

/* ---------------------------------------------------------------- the tests */

uint32_t g_seed = 20261202;
float rnd_normal(float sigma) {
    auto u = [&] { g_seed = g_seed * 1664525u + 1013904223u; return ((g_seed >> 8) + 1) / 16777217.0f; };
    return std::sqrt(-2.0f * std::log(u())) * std::cos(6.2831853f * u()) * sigma;
}

void test_kernels() {
    printf("== loopk device rows vs host reference rows\n");
    const int64_t n = 2560, hc = 4, D = n * hc;
    for (int64_t M : { (int64_t)1, (int64_t)5, (int64_t)64, (int64_t)300 }) {
        std::vector<uint16_t> a((size_t)(M * D)), m((size_t)(M * D));
        std::vector<float> ws((size_t)D), gs((size_t)D), sc((size_t)D);
        for (int64_t r = 0; r < M; ++r)
            for (int64_t k = 0; k < D; ++k) {
                const float st = (float)(1 << (k / n)) * 0.5f;
                a[(size_t)(r * D + k)] = rad_f32_to_bf16(rnd_normal(st));
                m[(size_t)(r * D + k)] = rad_f32_to_bf16(r % 7 == 3 ? 0.0f : rnd_normal(st * 1.5f));
            }
        for (int64_t k = 0; k < D; ++k) {
            ws[(size_t)k] = 1.0f + rnd_normal(0.1f);
            gs[(size_t)k] = std::tanh(rnd_normal(0.5f));
            sc[(size_t)k] = 1.0f + rnd_normal(0.05f);
        }
        Dev da, dm, dws, dgs, dsc, dcat, dh;
        da.up(a); dm.up(m); dws.up(ws); dgs.up(gs); dsc.up(sc);
        dcat.alloc(M * 2 * D * 2);
        const std::vector<RadParam> ep = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                                           RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16") };
        /* device, h in place over m */
        launch(k_entry, { mat(da.p, RAD_BF16, M, D), mat(dm.p, RAD_BF16, M, D), vec(dws.p, RAD_F32, D),
                          vec(dgs.p, RAD_F32, D), mat(dcat.p, RAD_BF16, M, 2 * D),
                          mat(dm.p, RAD_BF16, M, D) }, ep);
        const std::vector<uint16_t> cat_d = dcat.down<uint16_t>(), h_d = dm.down<uint16_t>();
        /* host reference, out of place */
        std::vector<uint16_t> cat_h((size_t)(M * 2 * D)), h_h((size_t)(M * D)), m2 = m, a2 = a;
        launch(k_entry_ref, { mat(a2.data(), RAD_BF16, M, D), mat(m2.data(), RAD_BF16, M, D),
                              vec(ws.data(), RAD_F32, D), vec(gs.data(), RAD_F32, D),
                              mat(cat_h.data(), RAD_BF16, M, 2 * D), mat(h_h.data(), RAD_BF16, M, D) }, ep);
        size_t dc = 0, dhh = 0;
        for (size_t i = 0; i < cat_h.size(); ++i) dc += cat_h[i] != cat_d[i];
        for (size_t i = 0; i < h_h.size(); ++i) dhh += h_h[i] != h_d[i];
        /* scale, in place, and the copy */
        Dev dx, dy;
        dx.up(a);
        dy.alloc(M * D * 2);
        const std::vector<RadParam> sp = { RAD_INT("M", M), RAD_INT("n", D), RAD_STR("dtype", "bf16") };
        RadTensor none{};
        launch(k_scale, { mat(dx.p, RAD_BF16, M, D), none, mat(dy.p, RAD_BF16, M, D) }, sp);
        launch(k_scale, { mat(dx.p, RAD_BF16, M, D), vec(dsc.p, RAD_F32, D), mat(dx.p, RAD_BF16, M, D) }, sp);
        const std::vector<uint16_t> cp = dy.down<uint16_t>(), sd = dx.down<uint16_t>();
        std::vector<uint16_t> sh((size_t)(M * D));
        launch(k_scale_ref, { mat(a2.data(), RAD_BF16, M, D), vec(sc.data(), RAD_F32, D),
                              mat(sh.data(), RAD_BF16, M, D) }, sp);
        size_t ds = 0, dcp = 0;
        for (size_t i = 0; i < sh.size(); ++i) { ds += sh[i] != sd[i]; dcp += cp[i] != a[i]; }
        printf("  M %-4lld entry_pre: cat %zu, h %zu differing; scale_cols: %zu; copy: %zu  (of %lld)\n",
               (long long)M, dc, dhh, ds, dcp, (long long)(M * D));
        bound("loop_entry_pre cat device == host", (double)dc, 0);
        bound("loop_entry_pre h device == host", (double)dhh, 0);
        bound("loop_scale_cols device == host", (double)ds, 0);
        bound("loop_scale_cols copy", (double)dcp, 0);
    }
}

struct Ctx {
    std::shared_ptr<const loopq::Adapter> ad;
    std::string gold;
    loopq::EntryHost eh;
    loopq::MixerHost mh;
    Dev ent_A, ent_B, ent_ws, mix_A;
    std::vector<std::unique_ptr<Dev>> mix_B;
    int64_t D = 0, M = 4;
    std::vector<uint16_t> anchor, m_prev, x;
};

/* The plugin's pass entry over device rows: leaves Entry_p in `h` (which holds m on entry), the
 * gain-free norms in `cat` and every mixer's t in `zmix`. */
void pass_enter(Ctx& c, int T, int p, Dev& anchor, Dev& h, Dev& cat, Dev& tent, Dev& zmix) {
    const int64_t D = c.D, M = c.M;
    std::vector<float> gs, gm;
    loopq::entry_pass(*c.ad, T, p, &gs, &gm);
    Dev dgs, dgm;
    dgs.up(gs); dgm.up(gm);
    launch(k_entry, { mat(anchor.p, RAD_BF16, M, D), mat(h.p, RAD_BF16, M, D), vec(c.ent_ws.p, RAD_F32, D),
                      vec(dgs.p, RAD_F32, D), mat(cat.p, RAD_BF16, M, 2 * D), mat(h.p, RAD_BF16, M, D) },
           { RAD_INT("M", M), RAD_INT("n", D / 4), RAD_INT("hc", 4), RAD_F64("eps", 1e-6),
             RAD_STR("dtype", "bf16") });
    shrink(k_shrink, cat.p, 2 * D, M, 2 * D, c.ent_A, c.eh.R, tent.p, c.eh.R);
    expand(k_expand, tent.p, c.eh.R, M, c.eh.R, c.ent_B, D, dgm.p, h.p, RAD_BF16);
    /* the mixers' shrink reads cat's first half as a column view (pitch 2D) */
    shrink(k_shrink, cat.p, 2 * D, M, D, c.mix_A, c.mh.n * c.mh.R, zmix.p, c.mh.n * c.mh.R);
    rad_stream_sync(g_s);       /* dgs / dgm are freed on return */
}
void mix(Ctx& c, int T, int p, int i, Dev& h, Dev& zmix) {
    const int64_t D = c.D, M = c.M, R = c.mh.R;
    std::vector<float> g, k1;
    loopq::mixer_pass(*c.ad, i, T, p, &g, &k1);
    Dev dg, dk;
    dg.up(g); dk.up(k1);
    launch(k_scale, { mat(h.p, RAD_BF16, M, D), vec(dk.p, RAD_F32, D), mat(h.p, RAD_BF16, M, D) },
           { RAD_INT("M", M), RAD_INT("n", D), RAD_STR("dtype", "bf16") });
    expand(k_expand, (float*)zmix.p + (int64_t)i * R, c.mh.n * R, M, R, *c.mix_B[(size_t)i], D,
           dg.p, h.p, RAD_BF16);
    rad_stream_sync(g_s);
}

void report(const char* tag, const std::vector<float>& got, const Npy& port, const Npy& truth,
            int64_t rows) {
    /* Relative to the row's largest magnitude: an output near zero is a difference of terms of
     * the row's scale, each rounded at that scale, so its own ulp is not the yardstick. */
    const Err ep = err(got, port.v, rows), et = err(got, truth.v, rows);
    printf("  %-18s vs port: max abs %.4g, max rel(row) %.3g, %zu of %zu differ | vs truth: max "
           "abs %.4g, max rel(row) %.3g (bound 2^-8 = 3.9e-3)\n", tag, ep.abs, ep.rel, ep.n_diff,
           got.size(), et.abs, et.rel);
    bound((std::string(tag) + " vs out_port, row-relative").c_str(), ep.rel, 1.0 / 256.0);
    bound((std::string(tag) + " vs out_bf16, row-relative").c_str(), et.rel, 1.0 / 256.0);
}

void test_entry(Ctx& c) {
    printf("== workspace entry (loop_entry_pre + lora_shrink/expand rank %lld)\n", (long long)c.eh.R);
    const int cases[][2] = { { 2, 1 }, { 3, 1 }, { 3, 2 }, { 4, 1 }, { 4, 2 }, { 4, 3 } };
    for (const auto& tp : cases) {
        const int T = tp[0], p = tp[1];
        const std::string dir = c.gold + "/entry_T" + std::to_string(T) + "_p" + std::to_string(p);
        const Npy ggs = npy(dir + "/gs.npy"), ggm = npy(dir + "/gm.npy");
        const Npy port = npy(dir + "/out_port.npy"), truth = npy(dir + "/out_bf16.npy");
        if (!ggs.ok || !ggm.ok || !port.ok || !truth.ok) { printf("  missing %s\n", dir.c_str()); ++g_fail; continue; }
        std::vector<float> gs, gm;
        loopq::entry_pass(*c.ad, T, p, &gs, &gm);
        const Err egs = err(gs, ggs.v), egm = err(gm, ggm.v);
        bound("entry gs fold", egs.abs, 2e-7);
        bound("entry gm fold", egm.abs, 0);
        Dev anchor, h, cat, tent, zmix;
        anchor.up(c.anchor); h.up(c.m_prev);
        cat.alloc(c.M * 2 * c.D * 2); tent.alloc(c.M * c.eh.R * 4); zmix.alloc(c.M * c.mh.n * c.mh.R * 4);
        pass_enter(c, T, p, anchor, h, cat, tent, zmix);
        char tag[64];
        std::snprintf(tag, sizeof tag, "entry T%d p%d", T, p);
        report(tag, from_bf(h.down<uint16_t>()), port, truth, c.M);
        printf("      folds: gs max abs %.3g, gm max abs %.3g\n", egs.abs, egm.abs);
    }
}

void test_mixer(Ctx& c) {
    printf("== cross-pass mixer (loop_scale_cols + lora_expand rank %lld, t from the stacked shrink "
           "rank %lld)\n", (long long)c.mh.R, (long long)(c.mh.n * c.mh.R));
    const int cases[][2] = { { 2, 1 }, { 3, 1 }, { 3, 2 }, { 4, 3 } };
    for (int i : { 0, 7, 15 })
        for (const auto& tp : cases) {
            const int T = tp[0], p = tp[1];
            const std::string dir = c.gold + "/mixer_i" + std::to_string(i) + "_T" + std::to_string(T) +
                                    "_p" + std::to_string(p);
            const Npy gg = npy(dir + "/g.npy"), gdk = npy(dir + "/dk.npy");
            const Npy port = npy(dir + "/out_port.npy"), truth = npy(dir + "/out_bf16.npy");
            if (!gg.ok || !gdk.ok || !port.ok || !truth.ok) { printf("  missing %s\n", dir.c_str()); ++g_fail; continue; }
            std::vector<float> g, k1;
            loopq::mixer_pass(*c.ad, i, T, p, &g, &k1);
            std::vector<float> dk1(gdk.v.size());
            for (size_t q = 0; q < dk1.size(); ++q) dk1[q] = 1.0f + gdk.v[q];
            bound("mixer g fold", err(g, gg.v).abs, 0);
            bound("mixer 1 + dk fold", err(k1, dk1).abs, 0);
            /* m in h for the pass entry (which makes cat and zmix), then x in h for the mixer */
            Dev anchor, h, cat, tent, zmix;
            anchor.up(c.anchor); h.up(c.m_prev);
            cat.alloc(c.M * 2 * c.D * 2); tent.alloc(c.M * c.eh.R * 4); zmix.alloc(c.M * c.mh.n * c.mh.R * 4);
            pass_enter(c, T, p, anchor, h, cat, tent, zmix);
            h.up(c.x);
            mix(c, T, p, i, h, zmix);
            char tag[64];
            std::snprintf(tag, sizeof tag, "mixer i%d T%d p%d", i, T, p);
            report(tag, from_bf(h.down<uint16_t>()), port, truth, c.M);
        }
}

void test_glue(Ctx& c) {
    printf("== the extra passes with identity layers (entry, then 16 mixers a pass)\n");
    for (int T : { 2, 3 }) {
        const std::string dir = c.gold + "/loop_glue_T" + std::to_string(T);
        const Npy port = npy(dir + "/out_port.npy"), truth = npy(dir + "/out_bf16.npy");
        if (!port.ok || !truth.ok) { printf("  missing %s\n", dir.c_str()); ++g_fail; continue; }
        Dev anchor, h, cat, tent, zmix;
        anchor.up(c.anchor); h.up(c.m_prev);
        cat.alloc(c.M * 2 * c.D * 2); tent.alloc(c.M * c.eh.R * 4); zmix.alloc(c.M * c.mh.n * c.mh.R * 4);
        for (int p = 1; p < T; ++p) {
            pass_enter(c, T, p, anchor, h, cat, tent, zmix);
            for (int i = 0; i < (int)c.mh.n; ++i) mix(c, T, p, i, h, zmix);
        }
        const std::vector<float> got = from_bf(h.down<uint16_t>());
        const Err ep = err(got, port.v), et = err(got, truth.v, c.M);
        printf("  glue T%d: vs port max abs %.4g (%.2f ulp, %zu of %zu differ) | vs truth max abs %.4g, "
               "max rel(row) %.3g\n", T, ep.abs, ep.ulp, ep.n_diff, got.size(), et.abs, et.rel);
        /* 16 mixers a pass each round twice: the reference's own port-vs-truth is 1.7e-3 of the
         * row max, and two engines' rounding walks apart by a few ulps over the chain. */
        bound("glue vs out_bf16, row-relative", et.rel, 2.0 / 256.0);
        bound("glue vs out_port, row-relative", err(got, port.v, c.M).rel, 2.0 / 256.0);
    }
}

/* One module's pair as the kernels read it, and its delta over x on the card (f32 y from zero). */
struct ModRun { loopq::LoraPair lp; std::vector<float> delta; };

std::vector<float> run_plain(const loopq::LoraPair& lp, const std::vector<uint16_t>& x, int64_t M,
                             const RadKernelInfo* ks, const RadKernelInfo* ke, uint32_t ydt) {
    Dev dx, dA, dB, dt, dy;
    dx.up(x);
    dA.up(loopq::stack_a({ &lp }, { 0, lp.in }, lp.r));
    dB.up(loopq::stack_b({ { &lp, { 0, lp.out }, 0 } }, lp.r));
    dt.alloc(M * lp.r * 4);
    dy.alloc(M * lp.out * (ydt == RAD_F32 ? 4 : 2));
    dy.zero();
    shrink(ks, dx.p, lp.in, M, lp.in, dA, lp.r, dt.p, lp.r);
    expand(ke, dt.p, lp.r, M, lp.r, dB, lp.out, g_ones.p, dy.p, ydt);
    if (ydt == RAD_F32) return dy.down<float>();
    return from_bf(dy.down<uint16_t>());
}

std::map<std::string, Npy> g_delta;      /* golden delta_f32 by case directory name */

struct LoraCase { const char* tag; bool core; int idx; int T, p; };

std::string case_dir(const LoraCase& lc, const char* module) {
    std::string m = module;
    std::replace(m.begin(), m.end(), '.', '_');
    std::string d = std::string("lora_") + (lc.core ? "core" : "coda") + std::to_string(lc.idx) + "_" + m;
    if (lc.core) d += "_T" + std::to_string(lc.T) + "_p" + std::to_string(lc.p);
    return d;
}

void test_lora(Ctx& c) {
    printf("== LoRA modules (lora_shrink + lora_expand over the folded pair, f32 y from zero)\n");
    const LoraCase cases[] = {
        { "core0 T2 p1", true, 0, 2, 1 }, { "core0 T3 p2", true, 0, 3, 2 },
        { "core3 T2 p1", true, 3, 2, 1 }, { "core3 T3 p2", true, 3, 3, 2 },
        { "coda0", false, 0, 2, 0 },      { "coda3", false, 3, 2, 0 },
    };
    const char* gdn_mods[] = { "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a",
                               "linear_attn.in_proj_b", "linear_attn.out_proj" };
    const char* att_mods[] = { "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj" };
    const char* ffn_mods[] = { "mlp.gate", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
                               "mlp.shared_expert.down_proj" };
    std::map<int64_t, std::vector<uint16_t>> xs;
    for (int64_t in : { (int64_t)2560, (int64_t)6144, (int64_t)640 }) {
        const Npy x = npy(c.gold + "/inputs/lora_x_" + std::to_string(in) + ".npy");
        if (!x.ok) { printf("  missing lora_x_%lld\n", (long long)in); ++g_fail; return; }
        xs[in] = to_bf(x.v);
    }
    double worst_rel = 0, worst_abs = 0, worst_rel_s = 0, worst_vllm = 0;
    int n_mod = 0;
    for (const LoraCase& lc : cases) {
        const bool full = lc.idx % 4 == 3;
        std::vector<const char*> mods;
        if (full) for (const char* m : att_mods) mods.push_back(m);
        else      for (const char* m : gdn_mods) mods.push_back(m);
        for (const char* m : ffn_mods) mods.push_back(m);
        double c_rel = 0, c_abs = 0;
        for (const char* mod : mods) {
            const std::string key = lc.core ? loopq::core_key(lc.idx, mod) : loopq::coda_key(lc.idx, mod);
            const std::string dir = c.gold + "/" + case_dir(lc, mod);
            const Npy gd = npy(dir + "/delta_f32.npy"), gate = npy(dir + "/gate.npy");
            const Npy gv = npy(dir + "/delta_vllm_bf16.npy");
            const loopq::LoraPair lp = loopq::fold_lora(*c.ad, key, lc.T, lc.p);
            if (!gd.ok || !lp.ok()) { printf("  missing %s\n", dir.c_str()); ++g_fail; continue; }
            g_delta[case_dir(lc, mod)] = gd;
            /* the fold: B_eff as bf16 against the reference's, where it wrote one */
            const Npy gb = npy(dir + "/b_eff.npy");
            if (gb.ok) {
                size_t nd = 0;
                for (size_t q = 0; q < gb.v.size(); ++q) nd += rad_f32_to_bf16(lp.B[q]) != rad_f32_to_bf16(gb.v[q]);
                bound((key + " B_eff bf16 == reference").c_str(), (double)nd, 0);
            }
            (void)gate;
            const std::vector<float> d = run_plain(lp, xs[lp.in], c.M, k_shrink, k_expand, RAD_F32);
            const std::vector<float> ds = run_plain(lp, xs[lp.in], c.M, k_shrink_s, k_expand_s, RAD_F32);
            const Err e = err(d, gd.v), es = err(ds, gd.v);
            c_rel = std::max(c_rel, e.rel); c_abs = std::max(c_abs, e.abs);
            worst_rel_s = std::max(worst_rel_s, es.rel);
            if (gv.ok) {
                const std::vector<float> db = run_plain(lp, xs[lp.in], c.M, k_shrink, k_expand, RAD_BF16);
                worst_vllm = std::max(worst_vllm, err(db, gv.v).rel);
            }
            bound((key + " delta vs delta_f32, relative").c_str(), e.rel, 1e-3);
            bound((key + " delta (scalar rows) vs delta_f32, relative").c_str(), es.rel, 1e-3);
            ++n_mod;
        }
        printf("  %-12s %zu modules: max abs %.3g, max rel %.3g (bound 1e-3)\n", lc.tag, mods.size(), c_abs, c_rel);
        worst_rel = std::max(worst_rel, c_rel); worst_abs = std::max(worst_abs, c_abs);
    }
    printf("  all %d modules: max abs %.3g, max rel %.3g (tiled rows), %.3g (scalar rows); bf16 y vs "
           "vLLM's bf16-t delta: max rel %.3g (informative: vLLM rounds t and the delta to bf16)\n",
           n_mod, worst_abs, worst_rel, worst_rel_s, worst_vllm);
}

/* The plugin's form of a site at two ranks: the modules' A stacked, each output buffer's B
 * zero-padded over the stacked rank and cut to the rank's rows, exactly as loop_layer_sites
 * builds them (the spans below are Flash-Next's TP2 split: 8 of 16 K heads and 24 of 48 V heads a
 * rank, 12 of 24 query heads, one KV head, the shared expert's 3 + 2 blocks of 128). Each rank's
 * columns of each output must be that module's delta_f32 rows; the row-parallel modules' two
 * partials must sum to the whole delta. */
void test_sites(Ctx& c) {
    printf("== the plugin's stacked sites at two ranks (stack_a / stack_b, zero-padded B)\n");
    const int64_t M = c.M, r = 16;
    const std::vector<uint16_t> x2560 = to_bf(npy(c.gold + "/inputs/lora_x_2560.npy").v);
    const std::vector<uint16_t> x6144 = to_bf(npy(c.gold + "/inputs/lora_x_6144.npy").v);
    const std::vector<uint16_t> x640 = to_bf(npy(c.gold + "/inputs/lora_x_640.npy").v);
    double worst = 0;
    auto gold = [&](const LoraCase& lc, const char* mod) -> const Npy& { return g_delta[case_dir(lc, mod)]; };
    /* y [M, N] f32 on the card for a stacked site; returns it. */
    auto run_site = [&](const std::vector<const loopq::LoraPair*>& mods, loopq::Span cols,
                        const std::vector<uint16_t>& x, int64_t x_ld,
                        const std::vector<loopq::BPiece>& pieces, Dev* y_acc) {
        const int64_t R = r * (int64_t)mods.size(), K = cols.n();
        int64_t N = 0;
        for (const auto& q : pieces) N += q.rows.n();
        Dev dx, dA, dB, dt, dy;
        dx.up(x);
        dA.up(loopq::stack_a(mods, cols, r));
        dB.up(loopq::stack_b(pieces, R));
        dt.alloc(M * 64 * 4);                                   /* the plugin's t: pitch 64 */
        Dev& y = y_acc ? *y_acc : dy;
        if (!y.p) { y.alloc(M * N * 4); y.zero(); }
        /* the rank's input columns as a view of the full-width x */
        shrink(k_shrink, (uint16_t*)dx.p + cols.lo, x_ld, M, K, dA, R, dt.p, 64);
        expand(k_expand, dt.p, 64, M, R, dB, N, g_ones.p, y.p, RAD_F32);
        return y.down<float>();
    };
    auto cmp_cols = [&](const char* what, const std::vector<float>& y, int64_t N, int64_t col0,
                        const Npy& g, int64_t row0, int64_t n) {
        double mx = 0, d = 0;
        const int64_t go = g.dim(1);
        for (float v : g.v) mx = std::max(mx, (double)std::fabs(v));
        for (int64_t m = 0; m < M; ++m)
            for (int64_t j = 0; j < n; ++j)
                d = std::max(d, std::fabs((double)y[(size_t)(m * N + col0 + j)] -
                                          (double)g.v[(size_t)(m * go + row0 + j)]));
        const double rel = mx > 0 ? d / mx : d;
        worst = std::max(worst, rel);
        bound(what, rel, 1e-3);
    };
    const LoraCase gdn[] = { { "core0 T2 p1", true, 0, 2, 1 }, { "coda0", false, 0, 2, 0 } };
    const LoraCase att[] = { { "core3 T3 p2", true, 3, 3, 2 }, { "coda3", false, 3, 2, 0 } };
    for (const LoraCase& lc : gdn) {
        auto key = [&](const char* m) { return lc.core ? loopq::core_key(lc.idx, m) : loopq::coda_key(lc.idx, m); };
        const loopq::LoraPair qkv = loopq::fold_lora(*c.ad, key("linear_attn.in_proj_qkv"), lc.T, lc.p);
        const loopq::LoraPair z = loopq::fold_lora(*c.ad, key("linear_attn.in_proj_z"), lc.T, lc.p);
        const loopq::LoraPair a = loopq::fold_lora(*c.ad, key("linear_attn.in_proj_a"), lc.T, lc.p);
        const loopq::LoraPair b = loopq::fold_lora(*c.ad, key("linear_attn.in_proj_b"), lc.T, lc.p);
        const loopq::LoraPair o = loopq::fold_lora(*c.ad, key("linear_attn.out_proj"), lc.T, lc.p);
        const int64_t ka = 2048, va = 6144, kd = 1024, vd = 3072, Hv = 24;
        Dev out_acc;
        for (int64_t rank = 0; rank < 2; ++rank) {
            const int64_t kl = rank * kd, vl = rank * vd, vf = rank * Hv;
            const std::vector<float> yin = run_site({ &qkv, &z, &a, &b }, { 0, 2560 }, x2560, 2560,
                { { &qkv, { kl, kl + kd }, 0 }, { &qkv, { ka + kl, ka + kl + kd }, 0 },
                  { &qkv, { 2 * ka + vl, 2 * ka + vl + vd }, 0 }, { &z, { vl, vl + vd }, r } }, nullptr);
            const int64_t N = 2 * kd + 2 * vd;
            cmp_cols("gdn in.x q", yin, N, 0, gold(lc, "linear_attn.in_proj_qkv"), kl, kd);
            cmp_cols("gdn in.x k", yin, N, kd, gold(lc, "linear_attn.in_proj_qkv"), ka + kl, kd);
            cmp_cols("gdn in.x v", yin, N, 2 * kd, gold(lc, "linear_attn.in_proj_qkv"), 2 * ka + vl, vd);
            cmp_cols("gdn in.x z", yin, N, 2 * kd + vd, gold(lc, "linear_attn.in_proj_z"), vl, vd);
            const std::vector<float> yab = run_site({ &qkv, &z, &a, &b }, { 0, 2560 }, x2560, 2560,
                { { &a, { vf, vf + Hv }, 2 * r }, { &b, { vf, vf + Hv }, 3 * r } }, nullptr);
            cmp_cols("gdn ab a", yab, 2 * Hv, 0, gold(lc, "linear_attn.in_proj_a"), vf, Hv);
            cmp_cols("gdn ab b", yab, 2 * Hv, Hv, gold(lc, "linear_attn.in_proj_b"), vf, Hv);
            const std::vector<float> yo = run_site({ &o }, { vl, vl + vd }, x6144, 6144,
                { { &o, { 0, 2560 }, 0 } }, &out_acc);
            if (rank == 1) cmp_cols("gdn out (two partials)", yo, 2560, 0, gold(lc, "linear_attn.out_proj"), 0, 2560);
        }
        (void)va;
    }
    for (const LoraCase& lc : att) {
        auto key = [&](const char* m) { return lc.core ? loopq::core_key(lc.idx, m) : loopq::coda_key(lc.idx, m); };
        const loopq::LoraPair q = loopq::fold_lora(*c.ad, key("self_attn.q_proj"), lc.T, lc.p);
        const loopq::LoraPair k = loopq::fold_lora(*c.ad, key("self_attn.k_proj"), lc.T, lc.p);
        const loopq::LoraPair v = loopq::fold_lora(*c.ad, key("self_attn.v_proj"), lc.T, lc.p);
        const loopq::LoraPair o = loopq::fold_lora(*c.ad, key("self_attn.o_proj"), lc.T, lc.p);
        const int64_t q_dim = 3072, kv_dim = 256;
        Dev out_acc;
        for (int64_t rank = 0; rank < 2; ++rank) {
            const int64_t qg_lo = rank * 2 * q_dim, kv_lo = rank * kv_dim, o_lo = rank * q_dim;
            const std::vector<float> yq = run_site({ &q, &k, &v }, { 0, 2560 }, x2560, 2560,
                { { &q, { qg_lo, qg_lo + 2 * q_dim }, 0 } }, nullptr);
            cmp_cols("attn q|gate", yq, 2 * q_dim, 0, gold(lc, "self_attn.q_proj"), qg_lo, 2 * q_dim);
            const std::vector<float> yk = run_site({ &q, &k, &v }, { 0, 2560 }, x2560, 2560,
                { { &k, { kv_lo, kv_lo + kv_dim }, r } }, nullptr);
            cmp_cols("attn k", yk, kv_dim, 0, gold(lc, "self_attn.k_proj"), kv_lo, kv_dim);
            const std::vector<float> yv = run_site({ &q, &k, &v }, { 0, 2560 }, x2560, 2560,
                { { &v, { kv_lo, kv_lo + kv_dim }, 2 * r } }, nullptr);
            cmp_cols("attn v", yv, kv_dim, 0, gold(lc, "self_attn.v_proj"), kv_lo, kv_dim);
            const std::vector<float> yo = run_site({ &o }, { o_lo, o_lo + q_dim }, x6144, 6144,
                { { &o, { 0, 2560 }, 0 } }, &out_acc);
            if (rank == 1) cmp_cols("attn o (two partials)", yo, 2560, 0, gold(lc, "self_attn.o_proj"), 0, 2560);
        }
    }
    for (const LoraCase& lc : { gdn[0], gdn[1], att[0], att[1] }) {
        auto key = [&](const char* m) { return lc.core ? loopq::core_key(lc.idx, m) : loopq::coda_key(lc.idx, m); };
        const loopq::LoraPair rt = loopq::fold_lora(*c.ad, key("mlp.gate"), lc.T, lc.p);
        const loopq::LoraPair sg = loopq::fold_lora(*c.ad, key("mlp.shared_expert.gate_proj"), lc.T, lc.p);
        const loopq::LoraPair su = loopq::fold_lora(*c.ad, key("mlp.shared_expert.up_proj"), lc.T, lc.p);
        const loopq::LoraPair sd = loopq::fold_lora(*c.ad, key("mlp.shared_expert.down_proj"), lc.T, lc.p);
        Dev out_acc;
        for (int64_t rank = 0; rank < 2; ++rank) {
            const int64_t sl = rank == 0 ? 0 : 384, sn = rank == 0 ? 384 : 256;
            const std::vector<float> yr = run_site({ &rt, &sg, &su }, { 0, 2560 }, x2560, 2560,
                { { &rt, { 0, 512 }, 0 } }, nullptr);
            cmp_cols("ffn router", yr, 512, 0, gold(lc, "mlp.gate"), 0, 512);
            const std::vector<float> ys = run_site({ &rt, &sg, &su }, { 0, 2560 }, x2560, 2560,
                { { &sg, { sl, sl + sn }, r }, { &su, { sl, sl + sn }, 2 * r } }, nullptr);
            cmp_cols("ffn shared gate", ys, 2 * sn, 0, gold(lc, "mlp.shared_expert.gate_proj"), sl, sn);
            cmp_cols("ffn shared up", ys, 2 * sn, sn, gold(lc, "mlp.shared_expert.up_proj"), sl, sn);
            const std::vector<float> yd = run_site({ &sd }, { sl, sl + sn }, x640, 640,
                { { &sd, { 0, 2560 }, 0 } }, &out_acc);
            if (rank == 1) cmp_cols("ffn shared down (two partials)", yd, 2560, 0,
                                    gold(lc, "mlp.shared_expert.down_proj"), 0, 2560);
        }
    }
    printf("  delta net, attention and feed-forward sites, core and coda, ranks 0 and 1: max rel "
           "%.3g (bound 1e-3)\n", worst);
}

}  /* namespace */

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    Ctx c;
    c.gold = argc > 1 ? argv[1] : env_or("LOOP_TEST_GOLDEN", LOOP_TEST_GOLDEN_DEFAULT);
    const std::string adapter = env_or("LOOP_TEST_ADAPTER", LOOP_TEST_ADAPTER_DEFAULT);
    RadDeviceProps dp{};
    if (rad_dev_count() < 1 || rad_dev_props(0, &dp) != RAD_OK || dp.is_host_backend) {
        printf("SKIP: no card\n");
        return 77;
    }
    if (access(adapter.c_str(), R_OK) != 0 || access((c.gold + "/manifest.json").c_str(), R_OK) != 0) {
        printf("SKIP: no adapter at %s or no goldens at %s\n", adapter.c_str(), c.gold.c_str());
        return 77;
    }
    std::string e;
    c.ad = loopq::Adapter::open(adapter, &e);
    if (!c.ad) { printf("adapter: %s\n", e.c_str()); return 1; }
    printf("card: %s (%s); adapter: %zu tensors; goldens: %s\n", dp.name, dp.arch, c.ad->n_tensors(),
           c.gold.c_str());

    Plugin loopk, r4d;
    const char* pl = std::getenv("LOOPK_LIB_OVERRIDE");
    if (!loopk.open(pl && *pl ? pl : LOOPK_LIB) || !r4d.open(R4D_LIB)) return 1;
    k_entry = loopk.row("loopk_entry_pre");
    k_scale = loopk.row("loopk_scale_cols");
    k_entry_ref = loopk.row("ref_loopk_entry_pre");
    k_scale_ref = loopk.row("ref_loopk_scale_cols");
    k_shrink = r4d.row("lora_shrink_wmma");
    k_expand = r4d.row("lora_expand_tiled");
    k_shrink_s = r4d.row("lora_shrink_scalar");
    k_expand_s = r4d.row("lora_expand_scalar");
    if (!k_entry || !k_scale || !k_entry_ref || !k_scale_ref || !k_shrink || !k_expand || !k_shrink_s ||
        !k_expand_s) {
        printf("a kernel row is missing\n");
        return 1;
    }
    if (rad_dev_set(0) < 0 || rad_stream_create(&g_s, 0) != RAD_OK) { printf("no stream\n"); return 1; }
    g_scratch = rad_dev_alloc(kScratch, RAD_MEM_DEVICE);
    g_slot0.up(std::vector<int32_t>(4096, 0));
    g_ones.up(std::vector<float>(16384, 1.0f));

    test_kernels();

    c.D = c.ad->wide();
    c.eh = loopq::entry_static(*c.ad);
    c.mh = loopq::mixer_static(*c.ad);
    if (!c.eh.ok() || !c.mh.ok()) { printf("entry / mixer fold failed\n"); return 1; }
    c.ent_A.up(c.eh.A); c.ent_B.up(c.eh.B); c.ent_ws.up(c.eh.w_s); c.mix_A.up(c.mh.A_all);
    for (int64_t i = 0; i < c.mh.n; ++i) {
        c.mix_B.push_back(std::make_unique<Dev>());
        c.mix_B.back()->up(c.mh.B[(size_t)i]);
    }
    const Npy an = npy(c.gold + "/inputs/anchor.npy"), mp = npy(c.gold + "/inputs/m_prev.npy");
    const Npy xx = npy(c.gold + "/inputs/x.npy");
    if (!an.ok || !mp.ok || !xx.ok || an.dim(1) != c.D) { printf("golden inputs missing\n"); return 1; }
    c.M = an.dim(0);
    c.anchor = to_bf(an.v); c.m_prev = to_bf(mp.v); c.x = to_bf(xx.v);

    test_entry(c);
    test_mixer(c);
    test_glue(c);
    test_lora(c);
    test_sites(c);

    rad_stream_sync(g_s);
    printf("%d bound(s) checked, %d failed\n", g_checks, g_fail);
    /* Everything on the card goes before the device layer's own teardown: the two file-scope
     * arrays here, the context's when `c` leaves scope. */
    g_slot0.release();
    g_ones.release();
    g_delta.clear();
    fflush(stdout);
    return g_fail ? 1 : 0;
}
