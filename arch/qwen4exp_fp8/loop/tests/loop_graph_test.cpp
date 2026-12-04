/* tests/loop_graph_test.cpp -- the forked plugin's declared graph and issued steps, on the stock
 * tree's recording fakes (Radiance tests/arch_fakes.h): no GPU, no model file, no core.
 *
 * Built twice from this one source:
 *   loop_graph_test         over this project's fork (arch/qwen4exp_fp8/qwen4exp_fp8.cpp)
 *   loop_graph_test_stock   over the stock plugin (-DLOOP_GRAPH_STOCK), for the fingerprints only
 *
 * `--fingerprint` prints, for one, two and four ranks and for decode, prefill, mixed and
 * checkpoint-cut steps, a hash of everything declare recorded and a hash of every issue of the step
 * (op, row count, lane and every operand's kind, handle, offset, rows and columns).
 * tests/run_graph_tests.sh runs it on the stock build, on the fork with no adapter and on the fork
 * with the adapter at one pass, and requires the three outputs to be the same text: that is the
 * "T = 1 or no adapter is the stock program, op for op" gate, as far as it can be had without a
 * card.
 *
 * Without arguments (fork only) the cases declare with the real adapter at T = 2 and 3 and check
 * the looped step: the stock lint clean (no aliased transient, no operand past its buffer, no
 * buffer outside its planned life, every KV operand's layer bound), the number of adapter ops a
 * step issues, each pass's virtual layers in its KV operands, and the unfused router and shared
 * expert on exactly the looped passes and the coda.
 *
 * The model is Qwen3.8-Flash-Next's metadata at its full 48 layers and 512 experts (the adapter's
 * router LoRA is 512 rows) over encodings shaped like the IQR-V4 container's: trellis in
 * projections and experts' gate_up, rotated int8 for the rest of the trunk.
 */
#define RAD_ARCH_NO_EXPORTS 1

/* The fake hands out pinned host memory only; the fork uploads the adapter to "device" memory at
 * declare. Rename the fake's pair and wrap it. */
#define rad_dev_alloc rad_dev_alloc_fake_
#define rad_dev_free  rad_dev_free_fake_
#include "arch_fakes.h"
#undef rad_dev_alloc
#undef rad_dev_free

static long g_dev_live = 0;
extern "C" void* rad_dev_alloc(int64_t bytes, int kind) {
    if (kind == RAD_MEM_DEVICE) {
        ++g_dev_live;
        return bytes > 0 ? std::calloc(1, (size_t)bytes) : nullptr;
    }
    return rad_dev_alloc_fake_(bytes, kind);
}
extern "C" void rad_dev_free(void* p, int kind) {
    if (kind == RAD_MEM_DEVICE) { if (p) --g_dev_live; std::free(p); return; }
    rad_dev_free_fake_(p, kind);
}
extern "C" int  rad_stream_create(RadStream* out, int) { if (out) *out = nullptr; return RAD_OK; }
extern "C" void rad_stream_destroy(RadStream) {}
extern "C" const char* rad_dev_last_error(void) { return ""; }
/* The exit gate's completion check (RADIANCE_LOOP_EXIT): the fake stream runs nothing, so a
 * recorded copy is always complete. arch_fakes.h has the rest of the event pair. */
extern "C" int  rad_event_query(RadEvent e) { (void)e; return 1; }

#ifdef LOOP_GRAPH_STOCK
#include LOOP_GRAPH_STOCK_SRC                             /* the Radiance checkout's, by full path */
#else
#include "qwen4exp_fp8/qwen4exp_fp8.cpp"                  /* this project's fork */
#endif

#include <unistd.h>

namespace {

/* The adapter: LOOP_TEST_ADAPTER in the environment, else the CMake cache variable (loop_tests.cmake);
 * without one the looped cases skip. RADIANCE_LOOP_ADAPTER is what the cases themselves set. */
#ifndef LOOP_TEST_ADAPTER_DEFAULT
#define LOOP_TEST_ADAPTER_DEFAULT ""
#endif
const char* adapter_path() {
    const char* e = std::getenv("LOOP_TEST_ADAPTER");
    return e && *e ? e : LOOP_TEST_ADAPTER_DEFAULT;
}
#define kAdapter adapter_path()

std::string layer_types_48() {
    std::string s;
    for (int i = 0; i < 12; ++i)
        s += "linear_attention linear_attention linear_attention full_attention ";
    s.pop_back();
    return s;
}

struct Q4 {
    std::string lt = layer_types_48();
    std::unique_ptr<MetaKV> mk;
    Q4() {
        RadModelMeta m{};
        m.arch_id = "qwen4exp"; m.name = "test-q38-flashnext-48"; m.quant = "";
        m.n_layers = 48; m.n_embd = 2560; m.n_head = 24; m.n_head_kv = 2; m.head_dim = 256;
        m.n_ff = 640; m.n_vocab = 248320; m.n_ctx_train = 262144;
        m.rms_eps = 1e-6f; m.rope_theta = 1e7f; m.rope_scale = 1.0f;
        mk = std::make_unique<MetaKV>(m);
        const std::pair<const char*, const char*> kv[] = {
            { "full_attention_interval", "4" }, { "hc_count", "4" }, { "hc_lowrank", "320" },
            { "heads_per_ngram", "8" }, { "hidden_act", "silu" }, { "indexer_budget", "2048" },
            { "indexer_compress_ratio", "4" }, { "indexer_head_dim", "128" },
            { "indexer_n_heads", "4" }, { "layer_types", lt.c_str() },
            { "linear_conv_kernel_dim", "4" }, { "linear_key_head_dim", "128" },
            { "linear_num_key_heads", "16" }, { "linear_num_value_heads", "48" },
            { "linear_value_head_dim", "128" }, { "make_ngram_vocab_size_divisible_by", "128" },
            { "moe_intermediate_size", "640" }, { "mtp_num_hidden_layers", "1" },
            { "ngram_size", "3" }, { "ngram_vocab_size_base", "20000000" },
            { "num_experts", "512" }, { "num_experts_per_tok", "10" },
            { "output_gate_type", "sigmoid" }, { "partial_rotary_factor", "0.25" },
            { "ple_conv_kernel_size", "4" }, { "ple_embed_dim", "2560" }, { "ple_layer_ids", "2" },
            { "shared_expert_intermediate_size", "640" }, { "split_ngram_parts", "128" },
            { "rope_parameters.partial_rotary_factor", "0.25" }, { "eos_token_id", "248044" },
        };
        for (const auto& p : kv) mk->set(p.first, p.second);
    }
    const RadModelMeta* meta() { return mk->meta(); }
};

/* IQR-V4's trellis form (u4 codes of the computed trellis under an f32 scale a row and one a
 * 128-K block, /fwht128), and the rotated int8 form of the rest of the trunk. */
RadEncoding iqr_enc(int64_t run) {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << 16, 1);
    e.plane[t].block[0] = run;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}
void iqr_like(RadBuilder* b) {
    RadEncoding r8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(r8.transform, "fwht128");
    RadEncoding w4 = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
    rad_enc_copy_str(w4.transform, "fwht128");
    const RadEncoding iq = iqr_enc(128);
    b->encs = { { "ffn_gate_up_exps", iq }, { "ffn_down_exps", w4 },
                { "ffn_gate_up_shexp", iq }, { "ssm_inz.weight", iq }, { "attn_qg.weight", iq } };
    for (const char* t : { "qsa_qk.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                           "ssm_out.weight", "ffn_down_shexp" })
        b->encs.push_back({ t, r8 });
}

RadBuildCtx q4_ctx(int rank, int world) {
    RadBuildCtx c = build_ctx(rank, world);
    c.max_tok = 2048; c.max_seqs = 8; c.max_spec = 3; c.max_ctx = 200000;
    return c;
}

uint64_t issue_hash(const std::vector<std::unique_ptr<RadCtx>>& v) {
    Fnv f;
    for (const auto& c : v) {
        f.i((int64_t)c->issues.size());
        for (const RecIssue& is : c->issues) {
            f.i(is.op).i(is.n).i(is.lane).i((int64_t)is.opd.size());
            for (const RadOperand& o : is.opd)
                f.i(o.kind).i(o.dtype).i(o.handle).i(o.raw != nullptr).i(o.offset).i(o.rows).i(o.cols);
        }
        f.i((int64_t)c->snaps.size()).i((int64_t)c->joins.size()).i((int64_t)c->copies.size());
    }
    return f.h;
}

struct StepCase { const char* name; std::vector<int> dq, pq; int32_t ctx; int64_t cut; };
const StepCase kSteps[] = {
    { "decode4",   { 1, 1, 1, 1 }, {},         0,    0 },
    { "verify",    { 4, 4 },       {},         0,    0 },
    { "prefill",   {},             { 64, 64 }, 9000, 0 },
    { "prefill1",  {},             { 96 },     0,    0 },
    { "mixed",     { 1, 4 },       { 6 },      300,  0 },
};

size_t count_issues(const RadBuilder& b, const RadCtx& c, const char* name) {
    size_t n = 0;
    for (const auto& i : c.issues)
        if (const RecOp* o = b.op_of(i.op); o && o->op == name) ++n;
    return n;
}

int fingerprint_main() {
    Q4 q;
    for (int world : { 1, 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            iqr_like(&b);
            RadBuildCtx ctx = q4_ctx(rank, world);
            const int rc = qwen4exp_fp8::declare(&b, q.meta(), &ctx);
            if (rc != RAD_OK) { printf("declare world %d rank %d: %d\n", world, rank, rc); return 1; }
            printf("world %d rank %d graph %016llx ops %zu bufs %zu weights %zu binds %zu "
                   "fused_router %d sh_fold %d\n", world, rank,
                   (unsigned long long)graph_hash(b), b.ops.size(), b.bufs.size(),
                   b.weights.size(), b.binds.size(), count_op(b, "router_gemm_topk_scatter"),
                   count_op(b, "gemm_nt_q_gated"));
            for (const StepCase& s : kSteps) {
                const auto k = kit(b, s.dq, s.pq, s.ctx);
                const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, rank, world);
                const size_t lint = lint_step(b, view(v)).size();
                printf("world %d rank %d step %-9s issues %zu trace %016llx lint %zu fail %d\n",
                       world, rank, s.name, v[0]->issues.size(),
                       (unsigned long long)issue_hash(v), lint, v[0]->step_fail.empty() ? 0 : 1);
            }
        }
    return 0;
}

}  /* namespace */

#ifndef LOOP_GRAPH_STOCK

namespace {

bool have_adapter() { return *kAdapter && access(kAdapter, R_OK) == 0; }

struct Env {
    Env(const char* adapter, int passes) {
        if (adapter) setenv("RADIANCE_LOOP_ADAPTER", adapter, 1);
        else unsetenv("RADIANCE_LOOP_ADAPTER");
        setenv("RADIANCE_LOOP_PASSES", std::to_string(passes).c_str(), 1);
    }
    ~Env() { unsetenv("RADIANCE_LOOP_ADAPTER"); unsetenv("RADIANCE_LOOP_PASSES"); }
};

/* The adapter ops of one trunk step of one MoE pass (every kit here is narrower than a pass):
 *   shrinks  per extra pass: entry 1 + mixers 1 + 16 layers x (in, out, ffn, down)
 *            coda: 8 layers x 4
 *   expands  per extra pass: entry 1 + 16 mixers + 12 delta nets x (in.x, ab, out) +
 *            4 attentions x (q|gate, k, v, o) + 16 x (router, shared gate_up, shared down)
 *            coda: 6 x 3 + 2 x 4 + 8 x 3 */
size_t want_shrinks(int T) { return (size_t)(T - 1) * (2 + 16 * 4) + 8 * 4; }
size_t want_expands(int T) {
    return (size_t)(T - 1) * (1 + 16 + 12 * 3 + 4 * 4 + 16 * 3) + (6 * 3 + 2 * 4 + 8 * 3);
}
/* A step of more than kLoopWideRows rows: a stacked output is one lora_expand a run of columns
 * that read one module (the delta net's in.x: q|k|v and z; the shared gate_up: gate and up; every
 * other output is one run, and the delta net's narrow a|b keeps its padded expand), and a mixer is
 * one loop_expand:
 *   expands  per extra pass: entry 1 + 12 delta nets x (2 + 1 + 1) + 4 attentions x 4 +
 *            16 x (router 1 + shared gate_up 2 + shared down 1); coda: 6 x 4 + 2 x 4 + 8 x 4 */
size_t want_wide_expands(int T) {
    return (size_t)(T - 1) * (1 + 12 * 4 + 4 * 4 + 16 * 4) + (6 * 4 + 2 * 4 + 8 * 4);
}
/* The same step at up to Loop::fused_rows rows, in loopk's one-launch forms:
 *   loop_lora_site  per extra pass: 16 layers x (in, out, router, down); coda: 8 x 4
 *   loop_expand     per extra pass: 16 mixers + 16 shared gate_up; coda: 8 shared gate_up
 *   lora_shrink     the entry's and the mixers' one stacked shrink a pass
 *   lora_expand     the entry's
 * 141 adapter launches a T = 2 decode step with the entry's norms and the anchor's copy (283 as
 * pairs). */
size_t want_sites(int T) { return (size_t)(T - 1) * (16 * 4) + 8 * 4; }
size_t want_applies(int T) { return (size_t)(T - 1) * (16 + 16) + 8; }

}  /* namespace */

TEST(the_looped_step_lints_clean_and_issues_the_adapter_at_one_two_and_four_ranks) {
    if (!have_adapter()) SKIP("no adapter (LOOP_TEST_ADAPTER)");
    Q4 q;
    /* `pairs` 1: RADIANCE_LOOP_FUSED_ROWS=0, libr4d's shrink / expand pair at every height.
     * `pairs` 2: RADIANCE_LOOP_PREFILL=0, a wide step without its own forms. */
    for (int pairs : { 0, 1, 2 })
    for (int T : { 2, 3 })
        for (int world : { 1, 2, 4 })
            for (int rank = 0; rank < world; ++rank) {
                if (pairs && (T != 2 || world != 2)) continue;
                Env env(kAdapter, T);
                if (pairs == 1) setenv("RADIANCE_LOOP_FUSED_ROWS", "0", 1);
                else unsetenv("RADIANCE_LOOP_FUSED_ROWS");
                if (pairs == 2) setenv("RADIANCE_LOOP_PREFILL", "0", 1);
                else unsetenv("RADIANCE_LOOP_PREFILL");
                RadBuilder b;
                iqr_like(&b);
                RadBuildCtx ctx = q4_ctx(rank, world);
                REQUIRE_EQ(qwen4exp_fp8::declare(&b, q.meta(), &ctx), RAD_OK);
                const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
                REQUIRE(m.loop.on);
                CHECK_EQ(m.loop.T, T);
                CHECK(m.loop.dev != nullptr);
                CHECK(!m.pipe_on);
                /* Every extra pass binds the 16 core layers again: 12 delta nets in two groups,
                 * 4 attentions in three (K/V, the indexer's tail and its block keys). */
                size_t vbinds = 0;
                for (const auto& bd : b.binds) vbinds += bd.first >= qwen4exp_fp8::kLoopVlBase;
                CHECK_EQ(vbinds, (size_t)(T - 1) * (12 * 2 + 4 * 3));
                /* The loop's buffers are persistent, and nothing else was added to the arena. */
                for (const char* n : { "loop_anchor", "loop_cat", "loop_zmix", "loop_tent", "loop_t" }) {
                    const RecBuf* rb = find_b(b, n);
                    REQUIRE(rb != nullptr);
                    CHECK_EQ((int)rb->d.kind, (int)RAD_BUF_PERSIST);
                }
                for (const StepCase& s : kSteps) {
                    const auto k = kit(b, s.dq, s.pq, s.ctx);
                    const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, rank, world);
                    CHECK_PASSES(b, v);
                    const RadCtx& c = *v[0];
                    /* A rank with no attention head computes no attention LoRA. */
                    const bool azero = m.g.attn_zero;
                    const size_t az2 = azero ? (size_t)(T - 1) * 4 * 2 + 2 * 2 : 0;
                    int64_t rows = 0;
                    for (int n : s.dq) rows += n;
                    for (int n : s.pq) rows += n;
                    const bool few = pairs != 1 && rows <= m.loop.fused_rows;
                    const bool wide = pairs != 2 && rows > qwen4exp_fp8::kLoopWideRows;
                    CHECK_EQ(m.loop.fused_rows, pairs == 1 ? 0 : 64);
                    CHECK_EQ(m.loop.wide, pairs != 2);
                    CHECK_EQ(m.loop.wide_mix, pairs != 2);
                    if (few) {
                        CHECK_EQ(count_issues(b, c, "loop_lora_site"), want_sites(T) - az2);
                        CHECK_EQ(count_issues(b, c, "loop_expand"), want_applies(T));
                        CHECK_EQ(count_issues(b, c, "lora_shrink"), (size_t)(T - 1) * 2);
                        CHECK_EQ(count_issues(b, c, "lora_expand"), (size_t)(T - 1));
                        /* the anchor's copy alone */
                        CHECK_EQ(count_issues(b, c, "loop_scale_cols"), (size_t)1);
                        if (T == 2 && !azero) {
                            size_t all = 0;
                            for (const char* n : { "loop_lora_site", "loop_expand", "lora_shrink",
                                                   "lora_expand", "loop_entry_pre", "loop_scale_cols" })
                                all += count_issues(b, c, n);
                            CHECK_EQ(all, (size_t)141);
                        }
                    } else if (wide) {
                        const size_t azx = azero ? (size_t)(T - 1) * 4 * 4 + 2 * 4 : 0;
                        CHECK_EQ(count_issues(b, c, "lora_shrink"), want_shrinks(T) - az2);
                        CHECK_EQ(count_issues(b, c, "lora_expand"), want_wide_expands(T) - azx);
                        CHECK_EQ(count_issues(b, c, "loop_lora_site"), (size_t)0);
                        CHECK_EQ(count_issues(b, c, "loop_expand"), (size_t)(T - 1) * 16);
                        CHECK_EQ(count_issues(b, c, "loop_scale_cols"), (size_t)1);
                        /* Only the delta nets' a|b still reads a stacked rank: every other
                         * expand takes one module's 16 columns of t (the entry's reads its own
                         * buffer whole). */
                        size_t stacked = 0;
                        for (const RecIssue& is : c.issues)
                            if (const RecOp* o = b.op_of(is.op); o && o->op == "lora_expand") {
                                stacked += is.opd[0].cols != 0 && is.opd[0].cols != 16;
                                /* A run narrows its output's columns only where the buffer is
                                 * [rows, columns] (a column view keeps the last dimension's
                                 * stride); a run that is the whole row is a row slice. */
                                const RadOperand& y = is.opd[4];
                                if (y.kind == RAD_OPK_BUF && y.cols > 0) {
                                    const RadBufDecl& d = b.bufs[(size_t)y.handle - 1].d;
                                    CHECK_EQ((int)d.rank, 2);
                                    CHECK(y.cols < d.shape[1]);
                                }
                            }
                        CHECK_EQ(stacked, (size_t)(T - 1) * 12 + 6);
                    } else {
                        const size_t sh = want_shrinks(T) - az2;
                        const size_t ex = want_expands(T) - (azero ? (size_t)(T - 1) * 4 * 4 + 2 * 4 : 0);
                        CHECK_EQ(count_issues(b, c, "lora_shrink"), sh);
                        CHECK_EQ(count_issues(b, c, "lora_expand"), ex);
                        CHECK_EQ(count_issues(b, c, "loop_lora_site"), (size_t)0);
                        CHECK_EQ(count_issues(b, c, "loop_expand"), (size_t)0);
                        /* The anchor's copy and a scale in front of every looped layer-pass. */
                        CHECK_EQ(count_issues(b, c, "loop_scale_cols"), (size_t)1 + (size_t)(T - 1) * 16);
                    }
                    CHECK_EQ(count_issues(b, c, "loop_entry_pre"), (size_t)(T - 1));
                    /* Each pass's KV operands name its own virtual layers, each of them, and no
                     * real core layer is issued against more than once. */
                    std::map<int64_t, int> kv_layers;
                    for (const RecIssue& is : c.issues)
                        for (const RadOperand& o : is.opd)
                            if (o.kind == RAD_OPK_KV) ++kv_layers[o.offset];
                    for (int p = 1; p < T; ++p)
                        for (int l = 16; l < 32; ++l) {
                            const int vl = qwen4exp_fp8::loop_vl(p, l, 16, 16);
                            if (azero && (l % 4) == 3) {
                                /* the indexer still keeps its keys for the pass */
                                CHECK(kv_layers.count(vl) != 0);
                                continue;
                            }
                            CHECK(kv_layers.count(vl) != 0);
                            CHECK_EQ(kv_layers[vl], kv_layers[l]);
                        }
                    if (::radtest::failures() != 0) return;
                }
                unsetenv("RADIANCE_LOOP_FUSED_ROWS");
                unsetenv("RADIANCE_LOOP_PREFILL");
            }
    CHECK(true);
}

/* The exit gate (RADIANCE_LOOP_EXIT, docs/LOOP.md): what one step issues under each forcing mode.
 * RADIANCE_LOOP_EXIT_REL < 0 never exits, so the step must issue exactly the T-pass program (with
 * the gate's own loop_row_norm once); >= 1e8 always exits, so no pass may issue -- the coda's
 * LoRAs are all that is left, and the coda reads pass 0's h.
 *
 * This case pins the ANCHOR measure's shape (RADIANCE_LOOP_EXIT_MARGIN=0), whose metric reduce runs
 * at the end of pass 0 whatever the decision. The margin measure, which ships by default and whose
 * reduce runs only when the passes did, is pinned in the next case. */
TEST(the_exit_gate_skips_the_passes_only_when_it_says_so) {
    if (!have_adapter()) SKIP("no adapter (LOOP_TEST_ADAPTER)");
    Q4 q;
    const int T = 2;
    for (int forced : { 0, 1 }) {
        Env env(kAdapter, T);
        setenv("RADIANCE_LOOP_EXIT", "1", 1);
        setenv("RADIANCE_LOOP_EXIT_MARGIN", "0", 1);
        setenv("RADIANCE_LOOP_EXIT_REL", forced ? "1e9" : "-1", 1);
        RadBuilder b;
        iqr_like(&b);
        RadBuildCtx ctx = q4_ctx(0, 2);
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, q.meta(), &ctx), RAD_OK);
        const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[0];
        REQUIRE(m.loop.on);
        CHECK(m.loop.exit_on);
        CHECK(m.loop.op_norm != 0);
        const auto k = kit(b, { 1, 1, 1, 1 }, {});
        /* The stock kit fills every batch field but seq_ids (the engine always sets it): the gate
         * tracks one flag a sequence card, so give it one. */
        k->b.seq_ids = k->sidx.data();
        const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, 0, 2);
        CHECK_PASSES(b, v);
        const RadCtx& c = *v[0];
        CHECK_EQ(count_issues(b, c, "loop_row_norm"), (size_t)1);
        if (forced) {
            CHECK_EQ(count_issues(b, c, "loop_entry_pre"), (size_t)0);
            CHECK_EQ(count_issues(b, c, "loop_lora_site"), (size_t)8 * 4);   /* the coda's */
            CHECK_EQ(count_issues(b, c, "loop_expand"), (size_t)8);          /* its gate_up */
            CHECK_EQ(count_issues(b, c, "lora_shrink"), (size_t)0);
            CHECK_EQ(count_issues(b, c, "lora_expand"), (size_t)0);
        } else {
            CHECK_EQ(count_issues(b, c, "loop_entry_pre"), (size_t)(T - 1));
            CHECK_EQ(count_issues(b, c, "loop_lora_site"), want_sites(T));
            CHECK_EQ(count_issues(b, c, "loop_expand"), want_applies(T));
            CHECK_EQ(count_issues(b, c, "lora_shrink"), (size_t)(T - 1) * 2);
            CHECK_EQ(count_issues(b, c, "lora_expand"), (size_t)(T - 1));
        }
        unsetenv("RADIANCE_LOOP_EXIT");
        unsetenv("RADIANCE_LOOP_EXIT_MARGIN");
        unsetenv("RADIANCE_LOOP_EXIT_REL");
    }
}

/* RADIANCE_LOOP_EXIT_CTL: a tau the harness rewrites between steps is picked up without a rebuild
 * or a boot. The first step forces the skip through the file, the second forces the T-pass program
 * through the same file, so both directions of the live path are covered. */
TEST(the_exit_gate_reads_tau_from_a_control_file_between_steps) {
    if (!have_adapter()) SKIP("no adapter (LOOP_TEST_ADAPTER)");
    char path[] = "/tmp/loop_exit_ctl_XXXXXX";
    const int fd = ::mkstemp(path);
    REQUIRE(fd >= 0);
    ::close(fd);
    auto write_ctl = [&](const char* text) {
        FILE* f = std::fopen(path, "w");
        REQUIRE(f != nullptr);
        std::fputs(text, f);
        std::fclose(f);
    };
    Q4 q;
    const int T = 2;
    Env env(kAdapter, T);
    setenv("RADIANCE_LOOP_EXIT", "1", 1);
    setenv("RADIANCE_LOOP_EXIT_REL", "-1", 1);      /* the environment says never exit ... */
    setenv("RADIANCE_LOOP_EXIT_CTL", path, 1);
    write_ctl("tau 1e9\n");                         /* ... the file says always */
    RadBuilder b;
    iqr_like(&b);
    RadBuildCtx ctx = q4_ctx(0, 2);
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, q.meta(), &ctx), RAD_OK);
    const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[0];
    REQUIRE(m.loop.on);
    CHECK(m.loop.exit_on);
    CHECK(!std::strcmp(m.loop.exit_ctl, path));
    const auto k = kit(b, { 1, 1, 1, 1 }, {});
    k->b.seq_ids = k->sidx.data();
    const auto v1 = run_passes(b, qwen4exp_fp8::step, { k.get() }, 0, 2);
    CHECK_PASSES(b, v1);
    {
        const RadCtx& c = *v1[0];
        CHECK_EQ(count_issues(b, c, "loop_entry_pre"), (size_t)0);       /* the file's tau 1e9 */
        CHECK_EQ(count_issues(b, c, "loop_lora_site"), (size_t)8 * 4);   /* the coda's alone */
    }
    write_ctl("tau -1\n");                          /* the same file, the other direction */
    const auto v2 = run_passes(b, qwen4exp_fp8::step, { k.get() }, 0, 2);
    CHECK_PASSES(b, v2);
    {
        const RadCtx& c = *v2[0];
        CHECK_EQ(count_issues(b, c, "loop_entry_pre"), (size_t)(T - 1));
        CHECK_EQ(count_issues(b, c, "loop_lora_site"), want_sites(T));
    }
    unsetenv("RADIANCE_LOOP_EXIT");
    unsetenv("RADIANCE_LOOP_EXIT_REL");
    unsetenv("RADIANCE_LOOP_EXIT_CTL");
    ::unlink(path);
}

/* The gate's shipped default must be the measured operating point, not an inert one: with only
 * RADIANCE_LOOP_EXIT=1 the gate has to come up on the MARGIN measure at tau 0.253 (a 20-problem
 * LiveCodeBench sweep: 26.3 % of steps skipped, 17/20 answers byte-identical to the ungated run,
 * +7.3 % throughput over its own no-exit control). The anchor measure at the old 0.02 default was
 * inert on this model -- nothing exited while the gate still unkeys the pass tape, a pure loss --
 * so this pins the default that is not, and the buffer a later measure switch needs. */
TEST(the_exit_gate_defaults_to_the_measured_operating_point) {
    if (!have_adapter()) SKIP("no adapter (LOOP_TEST_ADAPTER)");
    Q4 q;
    Env env(kAdapter, 2);
    setenv("RADIANCE_LOOP_EXIT", "1", 1);
    RadBuilder b;
    iqr_like(&b);
    RadBuildCtx ctx = q4_ctx(0, 2);
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, q.meta(), &ctx), RAD_OK);
    const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[0];
    REQUIRE(m.loop.on);
    CHECK(m.loop.exit_on);
    CHECK_EQ(m.loop.exit_margin, 1);      /* the margin measure, not the anchor's */
    CHECK(m.loop.exit_tau == 0.253);      /* the measured shipping tau */
    CHECK(m.loop.b_prev != 0);            /* allocated, so the control file can switch measure */
    /* RADIANCE_LOOP_EXIT_REL overrides the tau and leaves the measure as the default set it, and
     * the margin path must actually produce its metric or the default would be inert: a step whose
     * passes run reduces h against pass 0's output once, at the end of the last pass; a step that
     * skips the passes never reaches that point, so no reduce is issued at all. */
    for (int forced : { 0, 1 }) {
        setenv("RADIANCE_LOOP_EXIT_REL", forced ? "1e9" : "-1", 1);
        RadBuilder bf;
        iqr_like(&bf);
        RadBuildCtx ctxf = q4_ctx(0, 2);
        REQUIRE_EQ(qwen4exp_fp8::declare(&bf, q.meta(), &ctxf), RAD_OK);
        const qwen4exp_fp8::Model& mf = qwen4exp_fp8::g_model[0];
        CHECK(mf.loop.exit_tau == (forced ? 1e9 : -1.0));
        CHECK_EQ(mf.loop.exit_margin, 1);
        const auto k = kit(bf, { 1, 1, 1, 1 }, {});
        k->b.seq_ids = k->sidx.data();
        const auto v = run_passes(bf, qwen4exp_fp8::step, { k.get() }, 0, 2);
        CHECK_PASSES(bf, v);
        CHECK_EQ(count_issues(bf, *v[0], "loop_row_norm"), forced ? (size_t)0 : (size_t)1);
    }
    unsetenv("RADIANCE_LOOP_EXIT");
    unsetenv("RADIANCE_LOOP_EXIT_REL");
}

/* The looped passes and the coda take the unfused router and the unfused shared gate_up (the
 * LoRA targets' outputs exist as buffers there); every other layer-pass keeps the fused forms. */
TEST(only_the_looped_passes_and_the_coda_unfuse_the_router_and_the_shared_expert) {
    if (!have_adapter()) SKIP("no adapter (LOOP_TEST_ADAPTER)");
    Q4 q;
    for (int T : { 1, 2, 3 }) {
        Env env(kAdapter, T);
        RadBuilder b;
        iqr_like(&b);
        RadBuildCtx ctx = q4_ctx(0, 2);
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, q.meta(), &ctx), RAD_OK);
        const auto k = kit(b, { 1, 1 }, {});
        const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, 0, 2);
        CHECK_PASSES(b, v);
        const RadCtx& c = *v[0];
        const size_t looped = T > 1 ? (size_t)(T - 1) * 16 + 8 : 0;
        const size_t fused_r = count_issues(b, c, "router_gemm_topk_scatter");
        const size_t fused_s = count_issues(b, c, "gemm_nt_q_gated");
        fprintf(stderr, "  T %d: fused routers %zu, shared folds %zu, issues %zu, adapter on the "
                        "card %.1f MiB\n", T, fused_r, fused_s, c.issues.size(),
                (double)qwen4exp_fp8::g_model[0].loop.dev_bytes / (1024.0 * 1024.0));
        if (count_op(b, "router_gemm_topk_scatter") > 0) CHECK_EQ(fused_r, (size_t)48 - (T > 1 ? 8 : 0));
        if (count_op(b, "gemm_nt_q_gated") > 0) CHECK_EQ(fused_s, (size_t)48 - (T > 1 ? 8 : 0));
        (void)looped;
        CHECK_EQ(qwen4exp_fp8::g_model[0].loop.on, T > 1);
    }
}

/* The control vector's projection follows every pass's feed-forward write by default (Strata),
 * and only pass 0's under RADIANCE_LOOP_CVEC=pass0. */
TEST(the_control_vector_follows_every_pass_unless_asked_for_pass_zero) {
    if (!have_adapter()) SKIP("no adapter (LOOP_TEST_ADAPTER)");
    Q4 q;
    static float dirs[48 * 2560];
    static float scales[48];
    for (int l = 4; l <= 44; ++l) scales[l] = 1.0f;
    RadControlVector cv{};
    cv.dir = dirs; cv.scales = scales; cv.n_embd = 2560; cv.n_layers = 48;
    for (int mode = 0; mode < 2; ++mode) {
        Env env(kAdapter, 3);
        if (mode == 1) setenv("RADIANCE_LOOP_CVEC", "pass0", 1);
        RadBuilder b;
        iqr_like(&b);
        RadBuildCtx ctx = q4_ctx(0, 2);
        ctx.cvec = &cv;
        const int rc = qwen4exp_fp8::declare(&b, q.meta(), &ctx);
        unsetenv("RADIANCE_LOOP_CVEC");
        REQUIRE_EQ(rc, RAD_OK);
        auto k = kit(b, { 1, 1 }, {});
        k->b.control_vector = 1;
        const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, 0, 2);
        CHECK(steps_ok(v));
        /* Layers 4..44 are steered: 41 once, and the 16 core layers again in each of 2 passes. */
        CHECK_EQ(count_issues(b, *v[0], "hc_project"), (size_t)41 + (mode == 0 ? 2 * 16 : 0));
    }
}

/* A re-declare frees the rank's upload; a sizing declare uploads nothing and declares the same
 * program. */
TEST(a_sizing_declare_matches_the_real_one_and_uploads_nothing) {
    if (!have_adapter()) SKIP("no adapter (LOOP_TEST_ADAPTER)");
    Q4 q;
    Env env(kAdapter, 2);
    RadBuilder b;
    iqr_like(&b);
    RadBuildCtx ctx = q4_ctx(0, 2);
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, q.meta(), &ctx), RAD_OK);
    /* The slot's upload, whatever an earlier case left in it having been freed. */
    const long live0 = g_dev_live - 1;
    RadBuilder bp;
    iqr_like(&bp);
    RadBuildCtx pc = q4_ctx(0, 2);
    pc.shape_probe = 1;
    REQUIRE_EQ(qwen4exp_fp8::declare(&bp, q.meta(), &pc), RAD_OK);
    CHECK_EQ(g_dev_live, live0 + 1);
    CHECK_EQ(graph_hash(bp), graph_hash(b));
    CHECK(qwen4exp_fp8::g_model[0].loop.dev != nullptr);     /* the real declare's, untouched */
    RadBuilder b2;
    iqr_like(&b2);
    REQUIRE_EQ(qwen4exp_fp8::declare(&b2, q.meta(), &ctx), RAD_OK);
    CHECK_EQ(g_dev_live, live0 + 1);
}

#endif  /* !LOOP_GRAPH_STOCK */

int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[1], "--fingerprint")) return fingerprint_main();
    return ::radtest::run_all(argc, argv);
}
