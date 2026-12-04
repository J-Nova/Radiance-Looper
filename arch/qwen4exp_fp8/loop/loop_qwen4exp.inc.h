/* loop_qwen4exp.inc.h -- the loop's declare and step, over the plugin's Model.
 *
 * Not a standalone header: qwen4exp_fp8.cpp includes it inside `namespace qwen4exp_fp8`, after
 * `Model` and `g_model`, so the loop's code is this module and the plugin's own source carries only
 * these call sites (each marked LOOP):
 *
 *   declare   loop_release (with the Model reset), loop_resolve (before the buffers), the routed
 *             layers' `want_sff_x`, no pipelined step when looping, loop_declare (after the MTP
 *             head, when every layer is final)
 *   step      the serial step's layer loop walks a LoopWalk (the layers, and each extra pass's)
 *
 * Types: loop_qwen4exp.h. Design: plan/looped-qfn/out/port/PORT.md. Usage: docs/LOOP.md.
 *
 * Settings (environment, as the in-tree RADIANCE_CALIB_* are; no YAML key reaches a plugin):
 *   RADIANCE_LOOP_ADAPTER   path of ckpt_final.safetensors (its .json beside it); unset, "off" or
 *                           "none" with no <home>/loop/ckpt_final.safetensors: the stock graph
 *   RADIANCE_LOOP_PASSES    T, 1..8, default 2; 1 is the stock graph (nothing is loaded)
 *   RADIANCE_LOOP_CVEC      "all" (default: the control vector's projection follows every pass's
 *                           FFN write, as Strata) or "pass0"
 *   RADIANCE_LOOP_TMAX      the slot cap's t_max (loop_adapter.h, Config::t_max); unset = none
 *   RADIANCE_LOOP_FUSED_ROWS  the tallest step whose LoRA sites and mixers take loopk's one-launch
 *                           forms (default 64; 0: libr4d's lora_shrink / lora_expand everywhere)
 *   RADIANCE_LOOP_PREFILL   "0" or "off": a step of more than 64 rows keeps the padded expands and
 *                           the mixer's loop_scale_cols + lora_expand (default: the wide forms,
 *                           loop_qwen4exp.h). "sites" / "mixer": only that one of the two forms.
 *   RADIANCE_LOOP_QSA_SELECT_ONCE  "1": a looped pass above the QSA exactness bound reads pass 0's
 *                           selection instead of scoring again (loop_qsa_once; APPROXIMATE).
 *   RADIANCE_LOOP_EXIT      "1": the exit gate ("the exit gate" below). A step whose pass 0 barely
 *                           moved the wide stream skips passes 1..T-1; the coda then reads pass
 *                           0's `h`. Default off: the stock T-pass program.
 *   RADIANCE_LOOP_EXIT_REL  the gate's tau, default 0.253 -- the measured shipping operating point
 *                           for the margin measure below (26.3 % of steps skipped, 17/20 answers
 *                           byte-identical to the ungated run, +7.3 % over its own no-exit control).
 *                           The window is narrow and workload-dependent, so a deployment
 *                           re-calibrates it. < 0 never exits (the T=2 identity check); >= 1e8
 *                           always does (with ABLATE=lora, a run that must match T=1).
 *   RADIANCE_LOOP_EXIT_CTL  a file holding "tau <value>" and "measure anchor|margin" lines, read
 *                           again whenever its stamp moves: a harness changes tau between arms of a
 *                           sweep without a boot each. Unset: tau and the measure are the
 *                           environment's for the run's life.
 *   RADIANCE_LOOP_EXIT_MARGIN  default "1": the measure is the passes' MARGINAL effect,
 *                           ||h_last - h_pass0|| / (||h_pass0|| + eps), instead of the anchor's
 *                           ||h_pass0 - anchor|| / (||anchor|| + eps). The anchor measure is the
 *                           core layers' total effect, O(1) at every step on this model, so a small
 *                           tau never fires -- measured 0 of 6408 steps at the old 0.02 default,
 *                           which made "the gate on, tau unset" a pure loss (nothing exited, and
 *                           the gate still unkeys the pass tape). "0" opts back into the anchor.
 *                           Costs one buffer of the wide stream (max_tok x D bf16).
 *   RADIANCE_LOOP_EXIT_DUMP a directory: one line a step (step, rows, sequences, the largest rel,
 *                           whether a live sequence has a hole, the decision, tau), so a harness
 *                           counts the exit fraction without a rebuild.
 *   RADIANCE_LOOP_ABLATE    debugging, timing only (THE OUTPUT IS WRONG): a comma list of
 *                           "lora" (the blocks' hooks issue nothing), "fuse" (with lora: the pass
 *                           and coda layers keep the fused router and shared gate_up), "mix" (no
 *                           mixers). What a step loses with each is that part's cost.
 */

/* ============================== options ============================== */

static int loop_env_int(const char* name, int dflt) {
    const char* e = std::getenv(name);
    if (!e || !*e) return dflt;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    return end && *end == '\0' ? (int)v : dflt;
}

/* RADIANCE_LOOP_ABLATE, read once. */
enum { kLoopAblLora = 1, kLoopAblFuse = 2, kLoopAblMix = 4 };
static int loop_ablate() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_LOOP_ABLATE");
        int r = 0;
        if (e && std::strstr(e, "lora")) r |= kLoopAblLora;
        if (e && std::strstr(e, "fuse")) r |= kLoopAblFuse;
        if (e && std::strstr(e, "mix"))  r |= kLoopAblMix;
        if ((r & kLoopAblFuse) && !(r & kLoopAblLora)) r &= ~kLoopAblFuse;   /* the hooks need the plain outputs */
        return r;
    }();
    return v;
}

/* RADIANCE_LOOP_QSA_SELECT_ONCE: a looped pass above the QSA exactness bound reads pass 0's
 * selection instead of scoring again. A step's first full-attention layer is in pass 0, and
 * QsaIndexer::step's kQsaOnce rule already reuses one selection within a pass; above the bound
 * every QSA layer issues its own query, score and select, so a T-pass step pays T x 4 of them (4
 * core layers). Forcing the pass layers to kQsaUnread leaves them reading the selection the last
 * scoring layer wrote -- pass 0's, and its LAST layer's at that. APPROXIMATE by construction: pass
 * 0's query chooses for pass p's, so a token-divergence rate and paired accuracy must be reported,
 * never identity. A streamed group's resolve rewrites the selection every step, so it keeps its
 * own scoring. Read once. */
static bool loop_qsa_once(const Layer& l, const RadBatch* batch) {
    static const bool on = loop_env_int("RADIANCE_LOOP_QSA_SELECT_ONCE", 0) != 0;
    if (!on) return false;
    const RadKVGroupBatch* kvb = kv_batch(batch, l.attn.kv);
    return kvb && !kvb->stream;
}

/* <home> of <home>/architectures/<this plugin>.so, or "" where the loader gives no path. */
static std::string loop_plugin_home() {
    Dl_info di{};
    if (!dladdr((const void*)&loop_env_int, &di) || !di.dli_fname) return "";
    std::string p = di.dli_fname;
    for (int i = 0; i < 2; ++i) {
        const size_t s = p.rfind('/');
        if (s == std::string::npos) return "";
        p.erase(s);
    }
    return p;
}

static std::string loop_adapter_path() {
    if (const char* e = std::getenv("RADIANCE_LOOP_ADAPTER"); e && *e) {
        if (!std::strcmp(e, "off") || !std::strcmp(e, "none")) return "";
        return e;
    }
    const std::string home = loop_plugin_home();
    if (home.empty()) return "";
    const std::string p = home + "/loop/ckpt_final.safetensors";
    return access(p.c_str(), R_OK) == 0 ? p : "";
}

static void loop_exit_close(Loop& L);      /* "the exit gate" below */

/* The rank's upload of the last declare, freed before declare resets the Model (declare runs on the
 * rank's thread with its device bound, and no step runs across a declare). */
static void loop_release(Model& m) {
    if (m.loop.dev) rad_dev_free(m.loop.dev, RAD_MEM_DEVICE);
    m.loop.dev = nullptr;
    loop_exit_close(m.loop);      /* the exit gate's pinned slots, events and log */
}

/* Reads the settings and the adapter's header and decides whether this build loops. Runs early in
 * declare (the layers' declares depend on it); loop_declare, after the layers, does the rest. */
static int loop_resolve(RadBuilder* b, const RadBuildCtx* ctx, Model& m) {
    Loop& L = m.loop;
    const Geom& g = m.g;
    const std::string path = loop_adapter_path();
    if (path.empty()) return RAD_OK;
    const int T = loop_env_int("RADIANCE_LOOP_PASSES", 2);
    if (T < 1 || T > 8) {
        fprintf(stderr, "radiance: qwen4exp loop: RADIANCE_LOOP_PASSES=%d; the passes are 1 to 8\n", T);
        return RAD_E_INVAL;
    }
    const bool say = !ctx->shape_probe && g.rank == 0;
    if (T == 1) {
        if (say) {
            rad_note(b, "looped adapter %s: 1 pass asked for, which is the stock graph; the "
                        "adapter is not loaded", path.c_str());
            fprintf(stderr, "radiance: qwen4exp loop: adapter %s, T=1: the stock graph, adapter "
                            "not loaded\n", path.c_str());
        }
        return RAD_OK;
    }
    std::string err;
    std::shared_ptr<const loopq::Adapter> ad = loopq::Adapter::open(path, &err);
    if (!ad) {
        fprintf(stderr, "radiance: qwen4exp loop: %s\n", err.c_str());
        return RAD_E_INVAL;
    }
    const loopq::Config& c = ad->cfg();
    auto refuse = [&](const char* why) {
        fprintf(stderr, "radiance: qwen4exp loop: %s: %s\n", path.c_str(), why);
        return RAD_E_UNSUPPORTED;
    };
    if (c.mode != "gated_workspace") return refuse("only the gated_workspace loop mode is served");
    if (c.cd_omega != 0.0) return refuse("LoopCD-Hidden (loop_cd_omega != 0) is not implemented");
    if (c.core_start < 1 || c.core_end <= c.core_start || c.coda_layers < 0 ||
        c.core_end + c.coda_layers > g.n_layer)
        return refuse("the core and coda layers do not fit this model's layers");
    if (ad->wide() != m.hccfg.hc * g.n_embd)
        return refuse("the adapter's wide stream is not this model's (hc_count x hidden)");
    if (g.act_dtype != RAD_BF16) return refuse("the activations are not bf16");
    if (m.moecfg.calib || (ctx->calib_dir && *ctx->calib_dir))
        return refuse("a calibration run does not loop");
    if (m.ple_layer >= c.core_start && m.ple_layer < c.core_end)
        return refuse("a per-layer embedding on a looped layer is not implemented");

    L.on = true;
    L.T = T;
    L.ad = ad;
    L.path = path;
    L.core_start = c.core_start;
    L.core_end = c.core_end;
    L.n_coda = c.coda_layers;
    L.D = ad->wide();
    L.fused_rows = loop_env_int("RADIANCE_LOOP_FUSED_ROWS", 64);
    if (L.fused_rows < 0) L.fused_rows = 0;
    if (L.fused_rows > g.max_tok) L.fused_rows = g.max_tok;
    if (const char* e = std::getenv("RADIANCE_LOOP_CVEC"); e && !std::strcmp(e, "pass0"))
        L.cvec_in_passes = false;
    if (const char* e = std::getenv("RADIANCE_LOOP_PREFILL"); e && *e) {
        const bool off = !std::strcmp(e, "0") || !std::strcmp(e, "off");
        L.wide = !off && std::strcmp(e, "mixer") != 0;
        L.wide_mix = !off && std::strcmp(e, "sites") != 0;
    }
    /* The exit gate (RADIANCE_LOOP_EXIT, "the exit gate" below). Off by default: the stock T-pass
     * program is what a container serves unless the operator asks for the gate. */
    L.exit_on = loop_env_int("RADIANCE_LOOP_EXIT", 0) != 0;
    L.exit_margin = loop_env_int("RADIANCE_LOOP_EXIT_MARGIN", 1) != 0;
    if (const char* e = std::getenv("RADIANCE_LOOP_EXIT_REL"); e && *e) {
        char* end = nullptr;
        const double v = std::strtod(e, &end);
        if (end && *end == '\0') L.exit_tau = v;
    }
    if (say && L.exit_on) {
        rad_note(b, "looped adapter: exit gate on: measure %s, tau %g",
                 L.exit_margin ? "margin" : "anchor", L.exit_tau);
        /* A configuration that can only lose: the anchor measure is the core layers' total effect,
         * O(1) at every step on this model (measured p50 2.45), so a small tau exits nothing --
         * while the gate still unkeys the pass tape and costs ~4.6 %. Say so instead of serving it
         * silently. */
        if (!L.exit_margin && L.exit_tau < 1.0)
            fprintf(stderr, "radiance: qwen4exp loop: WARNING: the anchor measure is O(1) on this "
                            "model, so tau %g exits nothing while the gate still costs its tape; "
                            "RADIANCE_LOOP_EXIT_MARGIN=1 (the default) with "
                            "RADIANCE_LOOP_EXIT_REL=0.253 is the measured operating point\n",
                    L.exit_tau);
    }
    if (const char* e = std::getenv("RADIANCE_LOOP_EXIT_CTL"); e && *e) {
        std::snprintf(L.exit_ctl, sizeof L.exit_ctl, "%s", e);
        if (say) rad_note(b, "looped adapter: exit gate controlled live by %s (tau %g to start)",
                          L.exit_ctl, L.exit_tau);
    }
    if (say && loop_ablate())
        fprintf(stderr, "radiance: qwen4exp loop: WARNING: RADIANCE_LOOP_ABLATE=%s leaves parts of "
                        "the loop out; the model's output is wrong (timing runs only)\n",
                std::getenv("RADIANCE_LOOP_ABLATE"));
    if (say) {
        rad_note(b, "looped adapter %s: %d passes over layers [%d, %d), coda LoRAs on [%d, %d), "
                    "%zu tensors; control vector %s", path.c_str(), T, L.core_start, L.core_end,
                 L.core_end, L.core_end + L.n_coda, ad->n_tensors(),
                 L.cvec_in_passes ? "after every pass's feed-forward write"
                                  : "after pass 0's feed-forward write only");
        if (T > 3)
            rad_note(b, "looped adapter: %d passes; only 1 to 3 are checked against the reference "
                        "(the slot cap follows vLLM, RADIANCE_LOOP_TMAX=3 follows Strata)", T);
    }
    return RAD_OK;
}

/* ============================== declare ============================== */

/* The arrays of a rank, gathered on the host and uploaded once; each pointer that must name a
 * device array is fixed up after the upload. A sizing declare (`dry`) gathers and uploads nothing:
 * its ops are never issued. */
struct LoopBlob {
    bool dry = false;
    std::vector<uint8_t> bytes;
    std::vector<std::pair<const void**, size_t>> fix;

    size_t put_raw(const void** field, const void* p, size_t n) {
        *field = nullptr;
        if (dry) return 0;
        const size_t off = (bytes.size() + 63) & ~(size_t)63;
        bytes.resize(off + n);
        std::memcpy(bytes.data() + off, p, n);
        fix.emplace_back(field, off);
        return off;
    }
    template <class V> size_t put(const V** field, const std::vector<V>& v) {
        return put_raw((const void**)field, v.data(), v.size() * sizeof(V));
    }
    /* A second pointer at an array already gathered. */
    template <class V> void alias(const V** field, size_t off) {
        *field = nullptr;
        if (!dry) fix.emplace_back((const void**)field, off);
    }
};

/* The lora ops of one kind of site, declared at the first layer that has it: every layer of a
 * kind has the same shapes and buffers. */
struct LoopKindOps {
    rad_op shrink = 0;
    rad_op expand[3] = { 0, 0, 0 };
    rad_op fused = 0, fused0 = 0, exp1 = 0;     /* the one-launch forms (LoopSite) */
    bool   fused_tried = false;
    rad_op wide[3][4] = {};                     /* the wide step's expand of each run (LoopExpand::run) */
};

struct LoopBuild {
    RadBuilder* b = nullptr;
    Model*      m = nullptr;
    LoopBlob    blob;
    LoopKindOps gdn_in, gdn_out, attn_in, attn_out, ffn, down;
    int64_t     max_n = 0;          /* the widest expand, for the ones vector */
    bool        fused = false;      /* the loaded loopk has the one-launch ops and they are wanted */
};

static rad_op loop_shrink_op(LoopBuild& B, int64_t K, int64_t R, rad_buf x, rad_buf t) {
    const Geom& g = B.m->g;
    return rw(B.b, RAD_OP(B.b, "lora_shrink",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("K", K), RAD_INT("R", R),
                                     RAD_INT("S", 1), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
              {x}, {t});
}
static rad_op loop_expand_op(LoopBuild& B, int64_t N, int64_t R, rad_buf t, rad_buf y) {
    const Geom& g = B.m->g;
    if (N > B.max_n) B.max_n = N;
    return rw(B.b, RAD_OP(B.b, "lora_expand",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", N), RAD_INT("R", R),
                                     RAD_INT("S", 1), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
              {t, y}, {y});
}

/* loopk's one-launch site: reads x and every y, writes every y and (`t`) the site's t. 0 where no
 * kernel takes it; the pair is then issued at every height. */
static rad_op loop_fused_op(LoopBuild& B, int64_t K, int64_t R, rad_buf x, const rad_buf* y, int n_y,
                            rad_buf t) {
    const Geom& g = B.m->g;
    const rad_op h = RAD_OP(B.b, "loop_lora_site",
                            RAD_PARAMS(RAD_RANGE("M", 1, B.m->loop.fused_rows), RAD_INT("K", K),
                                       RAD_INT("R", R), RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS);
    if (h == RAD_NULL_HANDLE) return h;
    rad_buf rd[4], wr[4];
    int n_rd = 0, n_wr = 0;
    rd[n_rd++] = x;
    for (int i = 0; i < n_y; ++i) { rd[n_rd++] = y[i]; wr[n_wr++] = y[i]; }
    if (t) wr[n_wr++] = t;
    rad_op_reads(B.b, h, rd, n_rd);
    rad_op_writes(B.b, h, wr, n_wr);
    return h;
}
/* loopk's y = y * k1 + g * (t @ B^T) from a t already made, for steps of up to `max_rows` rows. */
static rad_op loop_apply_op(LoopBuild& B, int64_t N, int64_t R, rad_buf t, rad_buf y,
                            int64_t max_rows) {
    const Geom& g = B.m->g;
    return rw(B.b, RAD_OP(B.b, "loop_expand",
                          RAD_PARAMS(RAD_RANGE("M", 1, max_rows), RAD_INT("N", N),
                                     RAD_INT("R", R), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
              {t, y}, {y});
}

/* One site: its shapes, its ops (declared once a kind) and its arrays. `share`, a site of the same
 * layer in another pass, lends its A (the pass terms are folded into B alone). */
struct LoopSiteSpec {
    rad_buf x = 0;
    int64_t x_pitch = 0, K = 0;
    std::vector<const loopq::LoraPair*> mods;       /* the stacked A, each r_each rows */
    loopq::Span a_cols;
    struct Out { rad_buf y = 0; int64_t pitch = 0; std::vector<loopq::BPiece> pieces; };
    std::vector<Out> outs;
};

/* `two_hooks` (the feed-forward): output 0 follows the shrink at one hook, output 1 comes at a
 * later one, so the one-launch form is a site over output 0 that writes t, then a loop_expand. */
static int loop_site(LoopBuild& B, LoopKindOps& ops, const LoopSiteSpec& s, int64_t r_each,
                     LoopSite* out, const LoopSite* share, size_t* a_off, bool two_hooks = false) {
    const Loop& L = B.m->loop;
    const int64_t R = r_each * (int64_t)s.mods.size();
    if (R <= 0 || R > L.t_pitch || s.outs.empty() || s.outs.size() > 3) return RAD_E_INVAL;
    LoopSite st;
    st.x = s.x; st.x_pitch = s.x_pitch; st.K = s.K; st.R = R;
    st.n_out = (int)s.outs.size();
    if (!ops.shrink) ops.shrink = loop_shrink_op(B, s.K, R, s.x, L.b_t);
    st.op_shrink = ops.shrink;
    for (size_t i = 0; i < s.outs.size(); ++i) {
        int64_t N = 0;
        for (const loopq::BPiece& q : s.outs[i].pieces) N += q.rows.n();
        /* An expand covers its buffer's whole row, so its y is a plain row slice. */
        if (N <= 0 || N != s.outs[i].pitch) return RAD_E_INVAL;
        if (!ops.expand[i]) ops.expand[i] = loop_expand_op(B, N, R, L.b_t, s.outs[i].y);
        st.out[i].op = ops.expand[i];
        st.out[i].y = s.outs[i].y;
        st.out[i].pitch = s.outs[i].pitch;
        st.out[i].col0 = 0;
        st.out[i].N = N;
    }
    if (!st.op_shrink) return RAD_E_INVAL;
    for (int i = 0; i < st.n_out; ++i) if (!st.out[i].op) return RAD_E_INVAL;
    if (B.fused && !ops.fused_tried) {
        ops.fused_tried = true;
        rad_buf ys[3] = { 0, 0, 0 };
        for (int i = 0; i < st.n_out; ++i) ys[i] = st.out[i].y;
        if (!two_hooks) {
            ops.fused = loop_fused_op(B, s.K, R, s.x, ys, st.n_out, 0);
        } else if (st.n_out <= 2) {
            ops.fused0 = loop_fused_op(B, s.K, R, s.x, ys, 1, st.n_out > 1 ? L.b_t : 0);
            if (st.n_out > 1) ops.exp1 = loop_apply_op(B, st.out[1].N, R, L.b_t, ys[1], L.fused_rows);
            if (st.n_out > 1 && !ops.exp1) ops.fused0 = 0;       /* both or neither */
        }
    }
    st.op_fused = ops.fused; st.op_fused0 = ops.fused0; st.op_exp1 = ops.exp1;
    /* The wide step's runs (LoopExpand::run) of a stacked site: adjacent pieces of one module are
     * one run, expanded over its own r_each columns of t. The ops are declared once a kind. A
     * narrow output (the delta net's a|b) keeps the padded expand: a launch costs it more than
     * the zeros do. */
    if (L.wide && R != r_each && B.m->g.max_tok > kLoopWideRows)
        for (size_t i = 0; i < s.outs.size(); ++i) {
            const auto& pc = s.outs[i].pieces;
            LoopExpand& e = st.out[i];
            int nr = 0;
            int64_t col = 0;
            bool fits = true;
            for (size_t q = 0; q < pc.size(); ++q) {
                if (nr > 0 && pc[q].p == pc[q - 1].p && pc[q].j0 == pc[q - 1].j0) {
                    e.run[nr - 1].N += pc[q].rows.n();
                } else if (nr == 4) {
                    fits = false;
                    break;
                } else {
                    e.run[nr].col0 = col; e.run[nr].N = pc[q].rows.n(); e.run[nr].j0 = pc[q].j0;
                    ++nr;
                }
                col += pc[q].rows.n();
            }
            if (col < kLoopWideMinCols) fits = false;
            for (int q = 0; fits && q < nr; ++q) {
                if (!ops.wide[i][q])
                    ops.wide[i][q] = loop_expand_op(B, e.run[q].N, r_each, L.b_t, s.outs[i].y);
                e.run[q].op = ops.wide[i][q];
                if (!e.run[q].op) fits = false;
            }
            e.n_run = fits ? nr : 0;
            e.rw = r_each;
        }
    *out = st;
    /* The arrays, at the final address of *out (the caller's LoopLayer never moves). */
    if (share) B.blob.alias(&out->A, *a_off);
    else if (!B.blob.dry) *a_off = B.blob.put(&out->A, loopq::stack_a(s.mods, s.a_cols, r_each));
    if (!B.blob.dry)
        for (size_t i = 0; i < s.outs.size(); ++i)
            B.blob.put(&out->out[i].B, loopq::stack_b(s.outs[i].pieces, R));
    /* The one-launch site's B: each piece's own r_each columns, and the table of which columns of
     * t its run of the output reads. A site of one module is its padded B as it is. The feed-
     * forward's second output goes through loop_expand, which takes the padded one. */
    size_t bc_off[3] = { 0, 0, 0 };
    bool   bc_put[3] = { false, false, false };
    if (!B.blob.dry && (out->op_fused || out->op_fused0) && R != r_each)
        for (size_t i = 0; i < s.outs.size() && !(two_hooks && i > 0); ++i) {
            const auto& pc = s.outs[i].pieces;
            if (pc.size() > 4) continue;
            std::vector<loopq::BPiece> flat = pc;
            std::vector<int32_t> seg(8, 0);
            int64_t end = 0;
            for (size_t q = 0; q < flat.size(); ++q) {
                flat[q].j0 = 0;
                end += pc[q].rows.n();
                seg[q] = (int32_t)end;
                seg[4 + q] = (int32_t)pc[q].j0;
            }
            for (size_t q = flat.size(); q < 4; ++q) { seg[q] = seg[q - 1]; seg[4 + q] = seg[4 + q - 1]; }
            bc_off[i] = B.blob.put(&out->out[i].Bc, loopq::stack_b(flat, r_each));
            bc_put[i] = true;
            B.blob.put(&out->out[i].seg, seg);
            out->out[i].rc = r_each;
        }
    /* The runs' B: rows of the same unpadded array (uploaded here where the one-launch form did
     * not), each run's from its first column on. */
    if (!B.blob.dry)
        for (size_t i = 0; i < s.outs.size(); ++i) {
            LoopExpand& e = out->out[i];
            if (e.n_run <= 0) continue;
            if (!bc_put[i]) {
                std::vector<loopq::BPiece> flat = s.outs[i].pieces;
                for (loopq::BPiece& q : flat) q.j0 = 0;
                const uint16_t* scratch = nullptr;
                bc_off[i] = B.blob.put(&scratch, loopq::stack_b(flat, r_each));
                B.blob.fix.pop_back();          /* placed for the runs' aliases only */
            }
            for (int q = 0; q < e.n_run; ++q)
                B.blob.alias(&e.run[q].B, bc_off[i] + (size_t)(e.run[q].col0 * r_each) * sizeof(uint16_t));
        }
    return RAD_OK;
}

/* Where a layer's A arrays went, so the same layer in a later pass points at them. */
struct LoopAOff { size_t in = 0, out = 0, ffn = 0, down = 0; };

/* The sites of one layer for pass `p` of T (p 0: the coda, no pass terms), with the rank's rows
 * and columns of every module read from the declared blocks (their Geom and Config), never
 * recomputed. `key(module)` names the module's tensors. */
template <class KeyFn>
static int loop_layer_sites(LoopBuild& B, const Layer& lay, LoopLayer& d, int T, int p, KeyFn key,
                            bool share_a, LoopAOff* aoff) {
    const Model& m = *B.m;
    const Geom& g = m.g;
    const loopq::Adapter& ad = *m.loop.ad;
    const int64_t r = ad.cfg().lora_rank;
    auto fold = [&](const char* mod) { return loopq::fold_lora(ad, key(mod), T, p); };
    auto bad = [&](const char* mod, const char* why) {
        fprintf(stderr, "radiance: qwen4exp loop: layer %d: %s: %s\n", d.layer, key(mod).c_str(), why);
        return RAD_E_SHAPE;
    };
    const loopq::Span all_in{ 0, g.n_embd };

    if (lay.full) {
        /* An attention-zero rank computes no head: its block is a fill and reaches no hook. */
        if (!g.attn_zero) {
            const loopq::LoraPair q = fold("self_attn.q_proj"), k = fold("self_attn.k_proj");
            const loopq::LoraPair v = fold("self_attn.v_proj"), o = fold("self_attn.o_proj");
            if (!q.ok() || !k.ok() || !v.ok() || !o.ok()) return bad("self_attn.q_proj", "missing");
            const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();
            const bool a_spanned = g.attn_world != g.world;
            const int64_t arank = a_spanned ? g.attn_rank : g.rank;
            const bool kv_spanned = g.world > g.n_head_kv_all || a_spanned;
            const int64_t qg_lo = arank * 2 * q_dim, o_lo = arank * q_dim;
            const int64_t kv_lo = kv_spanned ? g.kv_off : (int64_t)g.rank * kv_dim;
            if (q.r != r || k.r != r || v.r != r || o.r != r) return bad("self_attn.q_proj", "rank");
            if (q.in != g.n_embd || qg_lo + 2 * q_dim > q.out) return bad("self_attn.q_proj", "shape");
            if (k.in != g.n_embd || kv_lo + kv_dim > k.out || v.out != k.out)
                return bad("self_attn.k_proj", "shape");
            if (o.out != g.n_embd || o_lo + q_dim > o.in) return bad("self_attn.o_proj", "shape");
            LoopSiteSpec si;
            si.x = lay.attn.w.h.x; si.x_pitch = g.n_embd; si.K = g.n_embd;
            si.mods = { &q, &k, &v }; si.a_cols = all_in;
            si.outs.push_back({ lay.attn.w.qg, 2 * q_dim, { { &q, { qg_lo, qg_lo + 2 * q_dim }, 0 } } });
            si.outs.push_back({ lay.attn.w.k, kv_dim, { { &k, { kv_lo, kv_lo + kv_dim }, r } } });
            si.outs.push_back({ lay.attn.w.v, kv_dim, { { &v, { kv_lo, kv_lo + kv_dim }, 2 * r } } });
            RAD_ARCH_TRY(loop_site(B, B.attn_in, si, r, &d.in, share_a ? &d.in : nullptr, &aoff->in));
            LoopSiteSpec so;
            so.x = lay.attn.w.attn.x; so.x_pitch = q_dim; so.K = q_dim;
            so.mods = { &o }; so.a_cols = { o_lo, o_lo + q_dim };
            so.outs.push_back({ lay.attn.w.h.x, g.n_embd, { { &o, { 0, g.n_embd }, 0 } } });
            RAD_ARCH_TRY(loop_site(B, B.attn_out, so, r, &d.out, share_a ? &d.out : nullptr, &aoff->out));
        }
    } else {
        const GdnQ::Config& gc = lay.gdn.cfg;
        const loopq::LoraPair qkv = fold("linear_attn.in_proj_qkv"), z = fold("linear_attn.in_proj_z");
        const loopq::LoraPair a = fold("linear_attn.in_proj_a"), bb = fold("linear_attn.in_proj_b");
        const loopq::LoraPair o = fold("linear_attn.out_proj");
        if (!qkv.ok() || !z.ok() || !a.ok() || !bb.ok() || !o.ok())
            return bad("linear_attn.in_proj_qkv", "missing");
        const int64_t kd = gc.k_dim(), vd = gc.v_dim(), Hv = gc.n_head_v;
        const int64_t ka = gc.n_head_k_all * gc.head_k, va = gc.n_head_v_all * gc.head_v;
        const int64_t kf = gc.uneven() ? gc.k_first : (int64_t)g.rank * gc.n_head_k;
        const int64_t vf = gc.uneven() ? gc.v_first : (int64_t)g.rank * gc.n_head_v;
        const int64_t kl = kf * gc.head_k, vl = vf * gc.head_v;
        if (qkv.r != r || z.r != r || a.r != r || bb.r != r || o.r != r)
            return bad("linear_attn.in_proj_qkv", "rank");
        if (qkv.in != g.n_embd || qkv.out != 2 * ka + va || kl + kd > ka || vl + vd > va)
            return bad("linear_attn.in_proj_qkv", "shape");
        if (z.out != va || a.out != gc.n_head_v_all || bb.out != gc.n_head_v_all || vf + Hv > a.out)
            return bad("linear_attn.in_proj_z", "shape");
        if (o.out != g.n_embd || o.in != va) return bad("linear_attn.out_proj", "shape");
        /* in.x is this rank's [q | k | v | z]; ab its [a | b] (Radiance's order: a first). */
        LoopSiteSpec si;
        si.x = lay.gdn.w.h.x; si.x_pitch = g.n_embd; si.K = g.n_embd;
        si.mods = { &qkv, &z, &a, &bb }; si.a_cols = all_in;
        si.outs.push_back({ lay.gdn.w.in.x, 2 * kd + 2 * vd,
                            { { &qkv, { kl, kl + kd }, 0 },
                              { &qkv, { ka + kl, ka + kl + kd }, 0 },
                              { &qkv, { 2 * ka + vl, 2 * ka + vl + vd }, 0 },
                              { &z, { vl, vl + vd }, r } } });
        si.outs.push_back({ lay.gdn.w.ab, 2 * Hv,
                            { { &a, { vf, vf + Hv }, 2 * r }, { &bb, { vf, vf + Hv }, 3 * r } } });
        RAD_ARCH_TRY(loop_site(B, B.gdn_in, si, r, &d.in, share_a ? &d.in : nullptr, &aoff->in));
        LoopSiteSpec so;
        so.x = lay.gdn.w.o.x; so.x_pitch = vd; so.K = vd;
        so.mods = { &o }; so.a_cols = { vl, vl + vd };
        so.outs.push_back({ lay.gdn.w.h.x, g.n_embd, { { &o, { 0, g.n_embd }, 0 } } });
        RAD_ARCH_TRY(loop_site(B, B.gdn_out, so, r, &d.out, share_a ? &d.out : nullptr, &aoff->out));
    }

    /* The routed feed-forward: the router (replicated) and the shared expert's three. */
    {
        const MoeQ::Config& mc = lay.mlp.c;
        const loopq::LoraPair rt = fold("mlp.gate");
        const loopq::LoraPair sg = fold("mlp.shared_expert.gate_proj");
        const loopq::LoraPair su = fold("mlp.shared_expert.up_proj");
        const loopq::LoraPair sd = fold("mlp.shared_expert.down_proj");
        if (!rt.ok()) return bad("mlp.gate", "missing");
        if (rt.r != r || rt.in != g.n_embd || rt.out != mc.n_expert_all) return bad("mlp.gate", "shape");
        const bool shared = mc.n_ff_shared > 0 && lay.mlp.w.sgu && lay.mlp.w.sff.x && lay.mlp.w.sout;
        if ((sg.ok() || su.ok() || sd.ok()) && !shared)
            return bad("mlp.shared_expert.gate_proj", "the model has no shared expert");
        const int64_t sn = mc.n_ff_shared;
        const int64_t sl = mc.shared_hi > 0 ? mc.shared_lo : (int64_t)g.rank * sn;
        LoopSiteSpec si;
        si.x = lay.mlp.w.h.x; si.x_pitch = g.n_embd; si.K = g.n_embd;
        si.mods = { &rt, &sg, &su }; si.a_cols = all_in;
        si.outs.push_back({ lay.mlp.w.logits, mc.n_expert_all, { { &rt, { 0, mc.n_expert_all }, 0 } } });
        if (shared && sg.ok() && su.ok()) {
            if (sg.r != r || su.r != r || sg.in != g.n_embd || su.in != g.n_embd ||
                sl + sn > sg.out || su.out != sg.out)
                return bad("mlp.shared_expert.gate_proj", "shape");
            si.outs.push_back({ lay.mlp.w.sgu, 2 * sn,
                                { { &sg, { sl, sl + sn }, r }, { &su, { sl, sl + sn }, 2 * r } } });
        }
        RAD_ARCH_TRY(loop_site(B, B.ffn, si, r, &d.ffn, share_a ? &d.ffn : nullptr, &aoff->ffn, true));
        if (shared && sd.ok()) {
            if (sd.r != r || sd.out != g.n_embd || sl + sn > sd.in)
                return bad("mlp.shared_expert.down_proj", "shape");
            LoopSiteSpec so;
            so.x = lay.mlp.w.sff.x; so.x_pitch = sn; so.K = sn;
            so.mods = { &sd }; so.a_cols = { sl, sl + sn };
            so.outs.push_back({ lay.mlp.w.sout, g.n_embd, { { &sd, { 0, g.n_embd }, 0 } } });
            RAD_ARCH_TRY(loop_site(B, B.down, so, r, &d.down, share_a ? &d.down : nullptr, &aoff->down));
        }
    }
    return RAD_OK;
}

static void loop_hook_fn(const void* u, RadCtx* c, int site, int64_t T, int64_t r0, int64_t rows);

/* The layer a pass (vl >= 0, its virtual layer id) or the coda (vl < 0) issues: the real layer as
 * declared, its blocks' hooks pointing at `d`, the pass's id on the blocks that issue KV operands,
 * and the unfused router and shared gate_up (a fusion would hide a LoRA target's output: the
 * router GEMM inside router_gemm_topk_scatter, the shared gate_up inside the IQR SwiGLU fold).
 * Pass 0 and every other layer keep the fused forms. A pass's layer leaves the control vector's
 * projection out unless Loop::cvec_in_passes. */
static void loop_wire(LoopLayer& d, const Layer& lay, int vl, bool proj) {
    d.lay = lay;
    d.lay.gdn.loop.fn  = loop_hook_fn; d.lay.gdn.loop.u  = &d;
    d.lay.attn.loop.fn = loop_hook_fn; d.lay.attn.loop.u = &d;
    d.lay.mlp.loop.fn  = loop_hook_fn; d.lay.mlp.loop.u  = &d;
    if (!(loop_ablate() & kLoopAblFuse)) {
        d.lay.mlp.router_fused_rows = 0;
        d.lay.mlp.sh_gated_rows = 0;
    }
    if (vl >= 0) {
        d.lay.gdn.layer = vl;
        d.lay.attn.layer = vl;
        d.lay.qsa.layer = vl;
    }
    if (!proj) d.lay.proj.op = 0;
}

/* The rest of the loop's declare, after everything else of the text model (the layers' issue-order
 * fields and prefetch ops are final, so the copies carry them): the virtual layers' KV, the loop's
 * buffers and ops, every pass's and the coda's sites and layer copies, and the rank's upload. */
static int loop_declare(RadBuilder* b, const RadBuildCtx* ctx, Model& m) {
    Loop& L = m.loop;
    if (!L.on) return RAD_OK;
    const Geom& g = m.g;
    Names& nm = m.nm;
    const loopq::Adapter& ad = *L.ad;
    const int64_t Tm = g.max_tok, D = L.D;
    const int nc = L.n_core();

    if (!rad_op_declared(b, "loop_entry_pre") || !rad_op_declared(b, "loop_scale_cols") ||
        !rad_op_declared(b, "lora_shrink") || !rad_op_declared(b, "lora_expand")) {
        fprintf(stderr, "radiance: qwen4exp loop: the loaded kernel libraries do not declare "
                        "loop_entry_pre / loop_scale_cols (kernels/loopk.so of this plugin's home) "
                        "and lora_shrink / lora_expand (libr4d). Where server.kernels names the "
                        "libraries, add loopk to it.\n");
        return RAD_E_UNSUPPORTED;
    }

    /* ---- each pass's own state: the core layers bound again, under the pass's virtual ids, to
     * the groups their blocks issue against. A group sizes, pages, checkpoints and prefix-caches
     * every bound layer alike, so nothing else is declared for them. */
    for (int p = 1; p < L.T; ++p) {
        for (int l = L.core_start; l < L.core_end; ++l) {
            const Layer& lay = m.layers[(size_t)l];
            const int vl = loop_vl(p, l, L.core_start, nc);
            if (lay.full) {
                RAD_ARCH_TRY(rad_bind_layer_kv(b, vl, m.kv_full));
                if (lay.qsa.kv_bk) {
                    RAD_ARCH_TRY(rad_bind_layer_kv(b, vl, lay.qsa.c.kv_tail));
                    RAD_ARCH_TRY(rad_bind_layer_kv(b, vl, lay.qsa.kv_bk));
                }
            } else {
                RAD_ARCH_TRY(rad_bind_layer_kv(b, vl, m.kv_state));
                RAD_ARCH_TRY(rad_bind_layer_kv(b, vl, m.kv_conv));
            }
        }
    }

    /* ---- shapes of the entry and the mixers, from the header alone. */
    {
        const loopq::TensorView ea = ad.get("workspace_entry.entry_a");
        const loopq::TensorView ma = ad.get("core_steps.0.mixer.mix_a");
        if (!ea.ok() || !ma.ok() || ea.dim(1) != 2 * D || ma.dim(1) != D) {
            fprintf(stderr, "radiance: qwen4exp loop: the adapter has no workspace entry or mixers "
                            "of this width\n");
            return RAD_E_SHAPE;
        }
        L.R_ent = ea.dim(0);
        L.R_mix = ma.dim(0);
    }
    L.t_pitch = 4 * ad.cfg().lora_rank;         /* the widest stacked site: the delta net's four */
    L.b_h = m.b_h;

    /* ---- buffers. PERSIST: the passes issue their ops again after the trunk's declared position,
     * so nothing of the loop's may be packed by the planner's linear order. */
    L.b_anchor = decl_b(b, nm.f("loop_anchor"), g.act_dtype, {Tm, D}, RAD_BUF_PERSIST);
    L.b_cat    = decl_b(b, nm.f("loop_cat"),    g.act_dtype, {Tm, 2 * D}, RAD_BUF_PERSIST);
    L.b_zmix   = decl_b(b, nm.f("loop_zmix"),   RAD_F32, {Tm, nc * L.R_mix}, RAD_BUF_PERSIST);
    L.b_tent   = decl_b(b, nm.f("loop_tent"),   RAD_F32, {Tm, L.R_ent}, RAD_BUF_PERSIST);
    L.b_t      = decl_b(b, nm.f("loop_t"),      RAD_F32, {Tm, L.t_pitch}, RAD_BUF_PERSIST);
    if (!L.b_anchor || !L.b_cat || !L.b_zmix || !L.b_tent || !L.b_t) return RAD_E_INVAL;
    /* The exit gate's per-row sums (RADIANCE_LOOP_EXIT; "the exit gate" above), and — with the
     * margin measure — pass 0's output to compare the last pass against. */
    if (L.exit_on) {
        L.b_norm = decl_b(b, nm.f("loop_exit_norm"), RAD_F32, {Tm, 2}, RAD_BUF_PERSIST);
        if (!L.b_norm) return RAD_E_INVAL;
        if (L.exit_margin) {
            L.b_prev = decl_b(b, nm.f("loop_exit_prev"), g.act_dtype, {Tm, D}, RAD_BUF_PERSIST);
            if (!L.b_prev) return RAD_E_INVAL;
        }
    }

    /* ---- the loop's own ops. */
    L.op_entry_pre = rw(b, RAD_OP(b, "loop_entry_pre",
                              RAD_PARAMS(RAD_RANGE("M", 1, Tm), RAD_INT("n", g.n_embd),
                                         RAD_INT("hc", m.hccfg.hc), RAD_F64("eps", 1e-6),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                        {L.b_anchor, L.b_h}, {L.b_cat, L.b_h});
    L.op_scale = rw(b, RAD_OP(b, "loop_scale_cols",
                          RAD_PARAMS(RAD_RANGE("M", 1, Tm), RAD_INT("n", D), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
                    {L.b_h}, {L.b_h});
    L.op_copy = rw(b, RAD_OP(b, "loop_scale_cols",
                         RAD_PARAMS(RAD_RANGE("M", 1, Tm), RAD_INT("n", D), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                   {L.b_h}, {L.b_anchor});
    if (L.exit_on) {
        if (!rad_op_declared(b, "loop_row_norm")) {
            fprintf(stderr, "radiance: qwen4exp loop: RADIANCE_LOOP_EXIT is set, but the loaded "
                            "loopk library does not declare loop_row_norm\n");
            return RAD_E_UNSUPPORTED;
        }
        if (g.max_seqs > kLoopExitMaxSeqs) {
            fprintf(stderr, "radiance: qwen4exp loop: RADIANCE_LOOP_EXIT tracks one flag a sequence "
                            "and this deployment allows %lld (--max-num-seqs); the gate caps at "
                            "%d\n", (long long)g.max_seqs, (int)kLoopExitMaxSeqs);
            return RAD_E_UNSUPPORTED;
        }
        /* The second operand is whatever the measure compares `h` against: the anchor (the core's
         * input) or, with the margin measure, pass 0's output. */
        const rad_op norm = RAD_OP(b, "loop_row_norm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, Tm), RAD_INT("n", D)),
                                   RAD_NOWEIGHTS);
        if (L.exit_margin) {
            /* Pass 0's output, for the last pass to be measured against (the anchor's own copy). */
            L.op_snap = rw(b, RAD_OP(b, "loop_scale_cols",
                                 RAD_PARAMS(RAD_RANGE("M", 1, Tm), RAD_INT("n", D),
                                            RAD_STR("dtype", g.dtype)),
                                 RAD_NOWEIGHTS),
                           {L.b_h}, {L.b_prev});
            L.op_norm = rw(b, norm, {L.b_h, L.b_prev}, {L.b_norm});
            if (!L.op_snap || !L.op_norm) return RAD_E_UNSUPPORTED;
        } else {
            L.op_norm = rw(b, norm, {L.b_h, L.b_anchor}, {L.b_norm});
            if (!L.op_norm) return RAD_E_UNSUPPORTED;
        }
        L.exit_max_tok = Tm;
    }
    LoopBuild B;
    B.b = b; B.m = &m;
    B.blob.dry = ctx->shape_probe != 0;
    /* The one-launch forms, where the loaded loopk has them (an older library: the pair). */
    B.fused = L.fused_rows > 0 && rad_op_declared(b, "loop_lora_site") &&
              rad_op_declared(b, "loop_expand");
    L.op_ent_shrink = rw(b, RAD_OP(b, "lora_shrink",
                               RAD_PARAMS(RAD_RANGE("M", 1, Tm), RAD_INT("K", 2 * D),
                                          RAD_INT("R", L.R_ent), RAD_INT("S", 1),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_NOWEIGHTS),
                         {L.b_cat}, {L.b_tent});
    L.op_ent_expand = loop_expand_op(B, D, L.R_ent, L.b_tent, L.b_h);
    L.op_mix_shrink = rw(b, RAD_OP(b, "lora_shrink",
                               RAD_PARAMS(RAD_RANGE("M", 1, Tm), RAD_INT("K", D),
                                          RAD_INT("R", nc * L.R_mix), RAD_INT("S", 1),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_NOWEIGHTS),
                         {L.b_cat}, {L.b_zmix});
    L.op_mix_expand = loop_expand_op(B, D, L.R_mix, L.b_zmix, L.b_h);
    if (B.fused) L.op_mix_apply = loop_apply_op(B, D, L.R_mix, L.b_zmix, L.b_h, L.fused_rows);
    /* The mixer of a wide step: the same op at every height (it is tiled over rows). */
    if (L.wide_mix && Tm > kLoopWideRows && rad_op_declared(b, "loop_expand"))
        L.op_mix_wide = loop_apply_op(B, D, L.R_mix, L.b_zmix, L.b_h, Tm);
    if (!L.op_entry_pre || !L.op_scale || !L.op_copy || !L.op_ent_shrink || !L.op_ent_expand ||
        !L.op_mix_shrink || !L.op_mix_expand) {
        fprintf(stderr, "radiance: qwen4exp loop: an op of the entry or the mixers resolves to no "
                        "kernel on this rank\n");
        return RAD_E_UNSUPPORTED;
    }

    /* ---- every pass's layers and the coda's: sized first, so no LoopLayer moves once a block
     * copy points at its hook. */
    L.pass.assign((size_t)(L.T - 1), std::vector<LoopLayer>());
    for (auto& v : L.pass) v.resize((size_t)nc);
    L.coda.resize((size_t)L.n_coda);
    L.ent_gs.assign((size_t)(L.T - 1), nullptr);
    L.ent_gm.assign((size_t)(L.T - 1), nullptr);

    /* The entry and the mixers. */
    std::vector<size_t> mixb_off((size_t)nc, 0);
    if (!B.blob.dry) {
        const loopq::EntryHost eh = loopq::entry_static(ad);
        const loopq::MixerHost mh = loopq::mixer_static(ad);
        if (!eh.ok() || !mh.ok() || eh.D != D || mh.D != D || mh.n != nc) {
            fprintf(stderr, "radiance: qwen4exp loop: the workspace entry or the mixers do not have "
                            "the shapes the config states\n");
            return RAD_E_SHAPE;
        }
        B.blob.put(&L.ent_A, eh.A);
        B.blob.put(&L.ent_B, eh.B);
        B.blob.put(&L.ent_ws, eh.w_s);
        B.blob.put(&L.mix_A, mh.A_all);
        for (int i = 0; i < nc; ++i) {
            const uint16_t* scratch = nullptr;
            mixb_off[(size_t)i] = B.blob.put(&scratch, mh.B[(size_t)i]);
            B.blob.fix.pop_back();              /* placed for the passes' aliases only */
        }
        for (int p = 1; p < L.T; ++p) {
            std::vector<float> gs, gm;
            if (!loopq::entry_pass(ad, L.T, p, &gs, &gm)) return RAD_E_SHAPE;
            B.blob.put(&L.ent_gs[(size_t)(p - 1)], gs);
            B.blob.put(&L.ent_gm[(size_t)(p - 1)], gm);
        }
    }

    std::vector<LoopAOff> aoff((size_t)nc);
    for (int p = 1; p < L.T; ++p) {
        for (int i = 0; i < nc; ++i) {
            const int l = L.core_start + i;
            const Layer& lay = m.layers[(size_t)l];
            LoopLayer& d = L.pass[(size_t)(p - 1)][(size_t)i];
            d.L = &L; d.layer = l; d.pass = p; d.full = lay.full != 0;
            RAD_ARCH_TRY(loop_layer_sites(B, lay, d, L.T, p,
                                          [&](const char* mod) { return loopq::core_key(i, mod); },
                                          p > 1, &aoff[(size_t)i]));
            if (!B.blob.dry) {
                std::vector<float> gg, k1;
                if (!loopq::mixer_pass(ad, i, L.T, p, &gg, &k1)) return RAD_E_SHAPE;
                B.blob.put(&d.mix_g, gg);
                B.blob.put(&d.mix_k1, k1);
                B.blob.alias(&d.mix_B, mixb_off[(size_t)i]);
            }
            loop_wire(d, lay, loop_vl(p, l, L.core_start, nc), L.cvec_in_passes);
            /* The next routed layer this pass issues, for the expert prefetch's prediction. */
            d.lay.mlp.xp_next =
                i + 1 < nc    ? &m.layers[(size_t)(l + 1)].mlp
              : p + 1 < L.T   ? &m.layers[(size_t)L.core_start].mlp
              : (size_t)L.core_end < m.layers.size() ? &m.layers[(size_t)L.core_end].mlp
                                                     : nullptr;
        }
    }
    /* Pass 0's last core layer is followed by pass 1's first, not by the coda. */
    m.layers[(size_t)(L.core_end - 1)].mlp.xp_next = &m.layers[(size_t)L.core_start].mlp;

    for (int j = 0; j < L.n_coda; ++j) {
        const int l = L.core_end + j;
        const Layer& lay = m.layers[(size_t)l];
        LoopLayer& d = L.coda[(size_t)j];
        LoopAOff ao;
        d.L = &L; d.layer = l; d.full = lay.full != 0;
        RAD_ARCH_TRY(loop_layer_sites(B, lay, d, L.T, 0,
                                      [&](const char* mod) { return loopq::coda_key(j, mod); },
                                      false, &ao));
        loop_wire(d, lay, -1, true);
    }

    if (B.blob.dry) return RAD_OK;

    /* ---- the constants and the upload: one allocation a rank, outside the arena, as the core
     * uploads a control vector's directions (it is neither a weight nor an activation). declare
     * runs on the rank's thread with its device bound. */
    {
        const std::vector<int32_t> zeros((size_t)Tm, 0);
        const std::vector<float> ones((size_t)(B.max_n > D ? B.max_n : D), 1.0f);
        B.blob.put(&L.slot0, zeros);
        B.blob.put(&L.ones, ones);
    }
    L.dev_bytes = (int64_t)((B.blob.bytes.size() + 63) & ~(size_t)63);
    L.dev = rad_dev_alloc(L.dev_bytes, RAD_MEM_DEVICE);
    if (!L.dev) {
        fprintf(stderr, "radiance: qwen4exp loop: rank %d: could not allocate %.1f MiB on the card "
                        "for the adapter\n", g.rank, (double)L.dev_bytes / (1024.0 * 1024.0));
        return RAD_E_DEVICE;
    }
    RadStream s = nullptr;
    if (rad_stream_create(&s, 0) < 0) return RAD_E_DEVICE;
    const int rc = rad_memcpy_async(L.dev, B.blob.bytes.data(), (int64_t)B.blob.bytes.size(), s);
    rad_stream_sync(s);
    rad_stream_destroy(s);
    if (rc < 0) {
        fprintf(stderr, "radiance: qwen4exp loop: rank %d: uploading the adapter failed: %s\n",
                g.rank, rad_dev_last_error());
        return RAD_E_DEVICE;
    }
    for (const auto& f : B.blob.fix) *f.first = (const char*)L.dev + f.second;
    /* The exit gate's pinned slots and events (RADIANCE_LOOP_EXIT; "the exit gate" above). */
    if (L.exit_on) {
        L.exit_h = (LoopExitSlot*)rad_dev_alloc((int64_t)sizeof(LoopExitSlot) * kLoopExitSlots,
                                                RAD_MEM_HOST_PINNED);
        L.exit_sums = (float*)rad_dev_alloc((int64_t)sizeof(float) * 2 * Tm * kLoopExitSlots,
                                            RAD_MEM_HOST_PINNED);
        bool gate_ok = L.exit_h && L.exit_sums;
        for (int i = 0; i < kLoopExitSlots && gate_ok; ++i)
            gate_ok = rad_event_create(&L.exit_ev[i]) == RAD_OK &&
                      rad_event_create(&L.exit_ev_id[i]) == RAD_OK;
        if (!gate_ok) {
            fprintf(stderr, "radiance: qwen4exp loop: rank %d: could not set up the exit gate's "
                            "pinned slots and events\n", g.rank);
            loop_exit_close(L);
            return RAD_E_DEVICE;
        }
        std::memset(L.exit_h, 0, sizeof(LoopExitSlot) * kLoopExitSlots);
        std::memset(L.exit_sums, 0, sizeof(float) * 2 * (size_t)Tm * kLoopExitSlots);
        for (int i = 0; i < kLoopExitSlots; ++i) L.exit_h[i].step = -1;
        for (int i = 0; i < kLoopExitMaxSeqs; ++i) { L.exit_holed[i] = 0; L.exit_card_ctx[i] = -1; }
        if (const char* d = std::getenv("RADIANCE_LOOP_EXIT_DUMP"); d && *d) {
            char path[1024];
            std::snprintf(path, sizeof path, "%s/loop_exit_r%d.log", d, g.rank);
            L.exit_log = std::fopen(path, "w");
            if (L.exit_log)
                std::fprintf(L.exit_log, "# step n_tok n_seq max_rel any_holed skip tau\n");
        }
    }
    /* The one load line the server log shows (rad_note is printed only under --debug-graph). */
    fprintf(stderr, "radiance: qwen4exp loop: rank %d: adapter %s, T=%d, layers [%d, %d) + coda "
                    "[%d, %d), %.1f MiB on the card, control vector %s%s\n", g.rank,
            L.path.c_str(), L.T, L.core_start, L.core_end, L.core_end, L.core_end + L.n_coda,
            (double)L.dev_bytes / (1024.0 * 1024.0),
            L.cvec_in_passes ? "after every pass (RADIANCE_LOOP_CVEC=all)"
                             : "after pass 0 only (RADIANCE_LOOP_CVEC=pass0)",
            L.exit_on ? ", exit gate on" : "");
    rad_note(b, "looped adapter: rank %d holds %.1f MiB of it on the card; %d extra pass(es) bind "
                "%d layers again in the KV groups", g.rank,
             (double)L.dev_bytes / (1024.0 * 1024.0), L.T - 1, (L.T - 1) * nc);
    return RAD_OK;
}

/* ============================== the junction dump (debugging) ==============================
 *
 * RADIANCE_LOOP_DUMP=<dir> writes, for the first RADIANCE_LOOP_DUMP_STEPS (default 4) looped steps
 * of each rank, the wide stream at the loop's junctions and every LoRA site's input and output,
 * as raw bf16 rows, for a check against the Python reference (plan/looped-qfn/out/gpucheck):
 *
 *   r<rank>_s<step>.meta                      "rank world n_tok D phase T"
 *   r<rank>_s<step>_anchor.bf16               [n_tok, D]: the stream behind the last prelude layer
 *   r<rank>_s<step>_p<p>_l<layer>.bf16        the stream behind core layer l of pass p (0: stock)
 *   r<rank>_s<step>_p<p>_entry.bf16           behind pass p's workspace entry
 *   r<rank>_s<step>_p<p>_mix<i>.bf16          behind the mixer in front of core layer i of pass p
 *   r<rank>_s<step>_<p<p>|coda>_l<layer>_<site>_<x|y<i>pre|y<i>post>_<r0>.bf16
 *                                             a LoRA site's rows [rows, K] or [rows, N] of this rank
 *
 * Each dump synchronises the stream and copies to the host, so a dumped step is slow and its
 * launches are not chained as a served step's are; the values are the same. Off unless the
 * variable is set: nothing else of the step reads it. */
static const char* loop_dump_dir() {
    static const char* d = std::getenv("RADIANCE_LOOP_DUMP");
    return d && *d ? d : nullptr;
}
static void loop_dump_raw(RadCtx* c, const Loop& L, int rank, rad_buf b, int64_t off_elems,
                          int64_t rows, int64_t cols, int64_t pitch, const char* name) {
    void* p = rad_buf_ptr(c, b);
    if (!p || rows <= 0 || cols <= 0) return;
    std::vector<uint16_t> all((size_t)(rows * pitch));
    if (rad_memcpy_async(all.data(), (const char*)p + off_elems * 2, rows * pitch * 2,
                         rad_stream(c)) < 0) return;
    rad_stream_sync(rad_stream(c));
    char path[1024];
    std::snprintf(path, sizeof path, "%s/r%d_s%d_%s.bf16", loop_dump_dir(), rank, L.dump_cur, name);
    FILE* f = std::fopen(path, "wb");
    if (!f) return;
    for (int64_t r = 0; r < rows; ++r) std::fwrite(all.data() + r * pitch, 2, (size_t)cols, f);
    std::fclose(f);
}
/* The wide stream, all of the step's rows. */
static void loop_dump_h(RadCtx* c, const Loop& L, int rank, int64_t T, const char* fmt, int a = 0,
                        int b2 = 0) {
    if (L.dump_cur < 0) return;
    char name[128];
    std::snprintf(name, sizeof name, fmt, a, b2);
    loop_dump_raw(c, L, rank, L.b_h, 0, T, L.D, L.D, name);
}
/* A LoRA site's buffer rows [r0, r0 + rows). */
static void loop_dump_site(RadCtx* c, const LoopLayer& d, int rank, const char* site,
                           const char* what, int idx, rad_buf b, int64_t pitch, int64_t cols,
                           int64_t r0, int64_t rows) {
    const Loop& L = *d.L;
    if (L.dump_cur < 0) return;
    char name[160], pass[16];
    if (d.pass > 0) std::snprintf(pass, sizeof pass, "p%d", d.pass);
    else            std::snprintf(pass, sizeof pass, "coda");
    if (idx >= 0) std::snprintf(name, sizeof name, "%s_l%d_%s_y%d%s_%lld", pass, d.layer, site, idx,
                                what, (long long)r0);
    else          std::snprintf(name, sizeof name, "%s_l%d_%s_%s_%lld", pass, d.layer, site, what,
                                (long long)r0);
    loop_dump_raw(c, L, rank, b, r0 * pitch, rows, cols, pitch, name);
}
/* Whether this step is dumped; writes its meta line. */
static void loop_dump_begin(const Loop& L, const Geom& g, const RadBatch* batch) {
    L.dump_cur = -1;
    if (!L.on || !loop_dump_dir()) return;
    static const int limit = [] {
        const char* e = std::getenv("RADIANCE_LOOP_DUMP_STEPS");
        return e && *e ? std::atoi(e) : 4;
    }();
    if (L.dump_step >= limit) return;
    L.dump_cur = L.dump_step++;
    char path[1024];
    std::snprintf(path, sizeof path, "%s/r%d_s%d.meta", loop_dump_dir(), g.rank, L.dump_cur);
    if (FILE* f = std::fopen(path, "w")) {
        std::fprintf(f, "%d %d %lld %lld %d %d\n", g.rank, g.world, (long long)batch->n_tok,
                     (long long)L.D, (int)batch->phase, L.T);
        std::fclose(f);
    }
}

/* ============================== the exit gate ==============================
 *
 * RADIANCE_LOOP_EXIT=1 turns on the per-step exit gate: a step whose pass 0 barely moved the wide
 * stream -- rel = ||h - anchor|| / (||anchor|| + eps) below RADIANCE_LOOP_EXIT_REL (default 0.02)
 * -- skips passes 1 .. T-1 entirely, and the coda reads pass 0's `h`: the stock graph plus the
 * coda's LoRAs, at one pass's cost. RADIANCE_LOOP_EXIT_REL < 0 never exits (the T=2 identity
 * check), >= 1e8 always does (with RADIANCE_LOOP_ABLATE=lora, a run that must match T=1 token for
 * token). RADIANCE_LOOP_EXIT_DUMP=<dir> writes one line a step, so a harness can count the exit
 * fraction without a rebuild.
 *
 * The decision is the PREVIOUS step's, because this step's metrics are not on the host yet and
 * reading them would wait on the card: loop_exit_begin copies this step's sequence identity
 * (RadBatch::seq_ids, ctx_lens) to pinned host as the walk starts, and the gate at the end of
 * pass 0 issues loop_row_norm over `h` and the anchor, copies the pair to pinned host, and records
 * an event. A slot whose event has not completed is never read, so a step that cannot see its
 * predecessor's metrics simply runs every pass.
 *
 * An exit is STICKY for a sequence: passes p >= 1 write their own KV groups, so the positions of a
 * skipped step are unwritten for every p >= 1, and running a later pass for that sequence would
 * read them. The gate therefore remembers, per sequence card, that it has skipped, and drops that
 * memory only when the card's context length goes backwards (a new sequence on that card). Once
 * any live sequence has skipped, the step cannot run passes at all, so it skips too.
 *
 * What this is not: the spec's logit-margin term (the LM head runs after the coda), and a
 * per-row mask (the pass layers' block bodies write `h` themselves, so masking a row's LoRA and
 * mixer deltas cannot hold its `h`). docs/LOOP.md records both. */

static void loop_exit_close(Loop& L) {
    for (int i = 0; i < kLoopExitSlots; ++i) {
        if (L.exit_ev[i]) rad_event_destroy(L.exit_ev[i]);
        if (L.exit_ev_id[i]) rad_event_destroy(L.exit_ev_id[i]);
        L.exit_ev[i] = L.exit_ev_id[i] = nullptr;
    }
    if (L.exit_h) rad_dev_free(L.exit_h, RAD_MEM_HOST_PINNED);
    if (L.exit_sums) rad_dev_free(L.exit_sums, RAD_MEM_HOST_PINNED);
    L.exit_h = nullptr;
    L.exit_sums = nullptr;
    if (L.exit_log) std::fclose(L.exit_log);
    L.exit_log = nullptr;
    L.exit_on = 0;
    L.exit_last_step = -1;
    L.exit_last_slot = -1;
    L.exit_steps = L.exit_skips = 0;
    L.exit_sealed = 0;
    for (int i = 0; i < kLoopExitMaxSeqs; ++i) { L.exit_holed[i] = 0; L.exit_card_ctx[i] = -1; }
}

/* The walk's constructor: this step's sequence identity to pinned host. */
static void loop_exit_begin(RadCtx* c, const Loop& L, const RadBatch* batch) {
    if (!L.exit_on || !batch) return;
    const int64_t n_seq = batch->n_seq;
    if (n_seq <= 0 || n_seq > kLoopExitMaxSeqs || !batch->seq_ids) return;
    const int s = (int)(L.exit_seq++ % kLoopExitSlots);
    L.exit_cur_slot = s;
    LoopExitSlot& h = L.exit_h[s];
    /* A slot the copies did not reach keeps step = -1: the gate never reads it. */
    h.step = -1;
    h.n_tok = (int32_t)batch->n_tok;
    h.n_seq = (int32_t)n_seq;
    h.phase = (int32_t)batch->phase;
    RadStream st = rad_stream(c);
    if (rad_memcpy_async(h.ids, batch->seq_ids, (int64_t)n_seq * 4, st) < 0) return;
    if (batch->ctx_lens && rad_memcpy_async(h.ctx, batch->ctx_lens, (int64_t)n_seq * 4, st) < 0)
        return;
    if (rad_event_record(L.exit_ev_id[s], st) == 0) h.step = batch->step;
}

/* This step's metrics for the next step's gate: `loop_row_norm` over `h` and `other`, the pinned
 * copy and the event; the slot becomes the previous one. A slot whose copy did not land is
 * invalidated (an unrecorded event reads as complete, so the step number is what stops the next
 * gate from reading it). */
static void loop_exit_leave(RadCtx* c, const Loop& L, const RadBatch* batch, int64_t T,
                            rad_buf other) {
    const int cur = L.exit_cur_slot;
    if (cur < 0 || cur >= kLoopExitSlots) return;
    RadStream st = rad_stream(c);
    RAD_ISSUE_N(c, L.op_norm, T, brows(L.b_h, T), brows(other, T), brows(L.b_norm, T));
    float* dst = L.exit_sums + (size_t)cur * (size_t)L.exit_max_tok * 2;
    if (rad_memcpy_async(dst, rad_buf_ptr(c, L.b_norm), T * 2 * 4, st) != 0 ||
        rad_event_record(L.exit_ev[cur], st) != 0)
        L.exit_h[cur].step = -1;
    L.exit_last_step = batch->step;
    L.exit_last_slot = cur;
}

/* RADIANCE_LOOP_EXIT_CTL: pick up a tau (and measure) the harness changed between arms, so a sweep
 * needs one boot rather than one a tau. A step costs one `stat` -- microseconds against the step's
 * milliseconds -- and the file is read only when its stamp moves. The file is a harness's, not the
 * engine's: a line it cannot parse is ignored, and a missing file leaves the run as it was.
 *
 * A tau change needs no other state touched: the pending metric is a value, and the new tau is
 * simply what it is compared against. A measure change does: the pending value was computed from
 * the other measure's buffers and means something else under the new one, so it is dropped (the
 * next step runs its passes rather than deciding from a value it cannot interpret). */
static void loop_exit_ctl_poll(const Loop& L) {
    if (!L.exit_ctl[0]) return;
    struct stat st;
    if (::stat(L.exit_ctl, &st) != 0) return;
    /* Nanoseconds, not seconds: a harness that flips tau between two arms of a test does it inside
     * one second, and the size alone would miss an edit that keeps the length. */
    const long long stamp = (long long)st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
    if (stamp == L.exit_ctl_mtime && (long long)st.st_size == L.exit_ctl_size) return;
    L.exit_ctl_mtime = stamp;
    L.exit_ctl_size = (long long)st.st_size;
    FILE* f = std::fopen(L.exit_ctl, "r");
    if (!f) return;
    char key[64], word[64];
    double v = 0.0;
    while (std::fscanf(f, "%63s", key) == 1) {
        if (!std::strcmp(key, "tau")) {
            if (std::fscanf(f, "%lf", &v) == 1) L.exit_tau = v;
        } else if (!std::strcmp(key, "measure")) {
            if (std::fscanf(f, "%63s", word) == 1) {
                const int margin = !std::strcmp(word, "margin");
                /* The margin's buffers and op are declare-time (RADIANCE_LOOP_EXIT_MARGIN), so a
                 * run that did not ask for them there cannot be switched to it: the gate would
                 * issue a null op. Ignore the line rather than crash the engine. */
                if (margin && (!L.b_prev || !L.op_snap)) continue;
                if (margin != L.exit_margin) {
                    L.exit_margin = margin;
                    L.exit_last_slot = -1;   /* the pending value is the old measure's */
                }
            }
        }
    }
    std::fclose(f);
}

/* The gate: at the end of pass 0, decide this step (from the previous step's metrics) and leave
 * this step's own for the next. Returns true when every pass must be skipped. */
static bool loop_exit_gate(RadCtx* c, const Loop& L, const RadBatch* batch, int64_t T) {
    if (!L.exit_on || !batch || T <= 0 || T > L.exit_max_tok) return false;
    loop_exit_ctl_poll(L);
    const int64_t n_seq = batch->n_seq;
    const int cur = L.exit_cur_slot;
    if (cur < 0 || cur >= kLoopExitSlots) return false;   /* the walk's begin did not run */
    const bool cur_ok = n_seq > 0 && n_seq <= kLoopExitMaxSeqs &&
                        L.exit_h[cur].step == batch->step &&
                        rad_event_query(L.exit_ev_id[cur]) == 1;
    bool skip = false;
    double max_rel = 0.0;
    bool any_holed = false;

    /* The cards' memory of a skip, and the drop for a card whose context went backwards (a new
     * sequence was admitted into it). */
    if (cur_ok) {
        for (int64_t i = 0; i < n_seq; ++i) {
            const int card = L.exit_h[cur].ids[i];
            if (card < 0 || card >= kLoopExitMaxSeqs) continue;
            if (L.exit_card_ctx[card] >= 0 && L.exit_h[cur].ctx[i] < L.exit_card_ctx[card])
                L.exit_holed[card] = 0;
            L.exit_card_ctx[card] = L.exit_h[cur].ctx[i];
            if (L.exit_holed[card]) any_holed = true;
        }
    }
    if (L.exit_tau >= 1e8) {
        skip = true;                                   /* force-all: the skip path's check */
    } else if (L.exit_tau >= 0.0) {
        if (any_holed) {
            /* A live sequence's pass KV has a hole: no pass may run for this step. */
            skip = true;
        } else if (!cur_ok && L.exit_sealed) {
            /* The batch's cards are not on the host yet, and a hole may exist somewhere: a pass
             * could then read a sealed sequence's never-written pass KV. Skip -- too eager a skip
             * costs quality, running one costs correctness. Before the first skip no hole can
             * exist, so an unreadable identity is harmless then (this is the common case). */
            skip = true;
        } else if (L.exit_last_slot >= 0 && L.exit_last_step > 0 &&
                   L.exit_h[L.exit_last_slot].step == L.exit_last_step &&
                   rad_event_query(L.exit_ev[L.exit_last_slot]) == 1) {
            const LoopExitSlot& p = L.exit_h[L.exit_last_slot];
            /* The previous step's rows are this step's sequences only when the batch is the same
             * one: the same cards, the same shape, and no context that went backwards. */
            bool same = cur_ok && p.n_seq == L.exit_h[cur].n_seq && p.n_tok == L.exit_h[cur].n_tok &&
                        p.phase == L.exit_h[cur].phase;
            for (int64_t i = 0; same && i < p.n_seq; ++i)
                same = p.ids[i] == L.exit_h[cur].ids[i] &&
                       L.exit_h[cur].ctx[i] >= p.ctx[i];
            if (same) {
                const float* s = L.exit_sums + (size_t)L.exit_last_slot * (size_t)L.exit_max_tok * 2;
                const double eps = 1e-6;
                for (int64_t r = 0; r < p.n_tok; ++r) {
                    const double d = std::sqrt((double)s[r * 2]);
                    const double a = std::sqrt((double)s[r * 2 + 1]);
                    const double rel = d / (a + eps);
                    if (rel > max_rel) max_rel = rel;
                }
                if (max_rel < L.exit_tau) skip = true;
            }
        }
    }
    if (skip) {
        L.exit_sealed = 1;      /* a hole may exist from here on, wherever it is */
        if (cur_ok)
            for (int64_t i = 0; i < n_seq; ++i) {
                const int card = L.exit_h[cur].ids[i];
                if (card >= 0 && card < kLoopExitMaxSeqs) L.exit_holed[card] = 1;
            }
    }
    ++L.exit_steps;
    if (skip) ++L.exit_skips;
    if (L.exit_log)
        std::fprintf(L.exit_log, "%lld %lld %lld %.6f %d %d %g\n", (long long)batch->step,
                     (long long)batch->n_tok, (long long)n_seq, max_rel, any_holed ? 1 : 0,
                     skip ? 1 : 0, L.exit_tau);

    /* This step's metrics, for the next step's gate: the anchor measure here, the margin measure
     * at the end of the last pass (loop_exit_leave), which needs pass 0's output kept. */
    if (L.exit_margin)
        RAD_ISSUE_N(c, L.op_snap, T, brows(L.b_h, T), RAD_NONE, brows(L.b_prev, T));
    else
        loop_exit_leave(c, L, batch, T, L.b_anchor);
    return skip;
}

/* ============================== step ============================== */

static void loop_issue_shrink(RadCtx* c, const Loop& L, const LoopSite& s, int64_t r0, int64_t rows) {
    RAD_ISSUE_N(c, s.op_shrink, rows,
                brow_slice(s.x, r0, rows, s.x_pitch), RAD_NONE, praw(L.slot0, RAD_I32, rows),
                praw2(s.A, RAD_BF16, s.R, s.K),
                bcol_at(L.b_t, r0, L.t_pitch, 0, s.R, rows));
}
static void loop_issue_expand(RadCtx* c, const Loop& L, const LoopSite& s, const LoopExpand& e,
                              int64_t r0, int64_t rows) {
    /* A wide step: one expand a run of columns, each against its module's own rank block of t. */
    if (rows > kLoopWideRows && e.n_run > 0) {
        for (int q = 0; q < e.n_run; ++q) {
            const LoopExpand::Run& u = e.run[q];
            RAD_ISSUE_N(c, u.op, rows,
                        bcol_at(L.b_t, r0, L.t_pitch, u.j0, e.rw, rows), praw(L.slot0, RAD_I32, rows),
                        praw2(u.B, RAD_BF16, u.N, e.rw), praw(L.ones, RAD_F32, u.N),
                        /* a run that is the whole row: the row slice the padded expand takes
                         * (the attention's q|gate is declared [rows, heads, 2 x head]) */
                        u.N == e.pitch ? brow_slice(e.y, r0, rows, e.pitch)
                                       : bcol_at(e.y, r0, e.pitch, u.col0, u.N, rows));
        }
        return;
    }
    RAD_ISSUE_N(c, e.op, rows,
                bcol_at(L.b_t, r0, L.t_pitch, 0, s.R, rows), praw(L.slot0, RAD_I32, rows),
                praw2(e.B, RAD_BF16, e.N, s.R), praw(L.ones, RAD_F32, e.N),
                brow_slice(e.y, r0, rows, e.pitch));
}

/* A site's one launch: outputs [0, n_out) of it, t written to the site's rows of `loop_t` where
 * `t_out`. */
static void loop_issue_fused(RadCtx* c, const Loop& L, const LoopSite& s, rad_op op, int n_out,
                             bool t_out, int64_t r0, int64_t rows) {
    RadOperand o[13];
    for (RadOperand& q : o) q = RAD_NONE;
    o[0] = brow_slice(s.x, r0, rows, s.x_pitch);
    o[1] = praw2(s.A, RAD_BF16, s.R, s.K);
    int n = 2 + 2 * n_out;
    for (int i = 0; i < n_out; ++i) {
        const LoopExpand& e = s.out[i];
        o[2 + 2 * i] = e.seg ? praw2(e.Bc, RAD_BF16, e.N, e.rc) : praw2(e.B, RAD_BF16, e.N, s.R);
        o[3 + 2 * i] = brow_slice(e.y, r0, rows, e.pitch);
        if (e.seg) { o[10 + i] = praw(e.seg, RAD_I32, 8); n = 11 + i; }
    }
    if (t_out && n < 10) n = 10;
    if (t_out) o[9] = bcol_at(L.b_t, r0, L.t_pitch, 0, s.R, rows);
    rad_issue(c, op, o, n, rows);
}
/* y = y * k1 + g * (t @ B^T), g and k1 where given. */
static void loop_issue_apply(RadCtx* c, rad_op op, RadOperand t, const uint16_t* Bm, int64_t N,
                             int64_t R, RadOperand y, const float* g, const float* k1, int64_t rows) {
    RadOperand o[5] = { t, praw2(Bm, RAD_BF16, N, R), y, RAD_NONE, RAD_NONE };
    int n = 3;
    if (g)  { o[3] = praw(g, RAD_F32, N); n = 4; }
    if (k1) { o[4] = praw(k1, RAD_F32, N); n = 5; }
    rad_issue(c, op, o, n, rows);
}

/* The blocks' hook (loop_hook.h): the LoRAs of one site of one layer of one pass. */
static void loop_hook_fn(const void* u, RadCtx* c, int site, int64_t T, int64_t r0, int64_t rows) {
    const LoopLayer& d = *(const LoopLayer*)u;
    const Loop& L = *d.L;
    (void)T;
    if (loop_ablate() & kLoopAblLora) return;
    const bool dump = L.dump_cur >= 0;
    const int rank = dump ? rad_rank(c) : 0;
    /* One site's shrink, and one of its expands, with the dump around them. */
    auto shrink = [&](const LoopSite& s, const char* nm) {
        if (dump) loop_dump_site(c, d, rank, nm, "x", -1, s.x, s.x_pitch, s.K, r0, rows);
        loop_issue_shrink(c, L, s, r0, rows);
    };
    auto expand = [&](const LoopSite& s, int i, const char* nm) {
        const LoopExpand& e = s.out[i];
        if (dump) loop_dump_site(c, d, rank, nm, "pre", i, e.y, e.pitch, e.N, r0, rows);
        loop_issue_expand(c, L, s, e, r0, rows);
        if (dump) loop_dump_site(c, d, rank, nm, "post", i, e.y, e.pitch, e.N, r0, rows);
    };
    /* A step of few rows takes the one-launch forms. */
    const bool few = rows <= L.fused_rows;
    auto pre_post = [&](const LoopSite& s, int i0, int i1, const char* nm, const char* what) {
        if (!dump) return;
        for (int i = i0; i < i1; ++i)
            loop_dump_site(c, d, rank, nm, what, i, s.out[i].y, s.out[i].pitch, s.out[i].N, r0, rows);
    };
    /* A whole site at one hook. */
    auto whole = [&](const LoopSite& s, const char* nm) {
        if (!s.on()) return;
        if (few && s.op_fused) {
            if (dump) loop_dump_site(c, d, rank, nm, "x", -1, s.x, s.x_pitch, s.K, r0, rows);
            pre_post(s, 0, s.n_out, nm, "pre");
            loop_issue_fused(c, L, s, s.op_fused, s.n_out, false, r0, rows);
            pre_post(s, 0, s.n_out, nm, "post");
            return;
        }
        shrink(s, nm);
        for (int i = 0; i < s.n_out; ++i) expand(s, i, nm);
    };
    switch (site) {
    case kLoopGdnIn:
    case kLoopAttnIn:
        whole(d.in, "in");
        break;
    case kLoopGdnOut:
    case kLoopAttnOut:
        whole(d.out, "out");
        break;
    case kLoopFfnRouter:
        /* The block input's shrink here rather than at the top of the pass: the router GEMM only
         * read `h.x`, so `t` is the same, and the shared arm's expand (kLoopFfnSgu) comes later. */
        if (!d.ffn.on()) break;
        if (few && d.ffn.op_fused0) {
            if (dump) loop_dump_site(c, d, rank, "ffn", "x", -1, d.ffn.x, d.ffn.x_pitch, d.ffn.K, r0, rows);
            pre_post(d.ffn, 0, 1, "ffn", "pre");
            loop_issue_fused(c, L, d.ffn, d.ffn.op_fused0, 1, d.ffn.n_out > 1, r0, rows);
            pre_post(d.ffn, 0, 1, "ffn", "post");
            break;
        }
        shrink(d.ffn, "ffn");
        expand(d.ffn, 0, "ffn");
        break;
    case kLoopFfnSgu:
        if (!d.ffn.on() || d.ffn.n_out < 2) break;
        if (few && d.ffn.op_fused0) {
            const LoopExpand& e = d.ffn.out[1];
            pre_post(d.ffn, 1, 2, "ffn", "pre");
            loop_issue_apply(c, d.ffn.op_exp1, bcol_at(L.b_t, r0, L.t_pitch, 0, d.ffn.R, rows), e.B,
                             e.N, d.ffn.R, brow_slice(e.y, r0, rows, e.pitch), nullptr, nullptr, rows);
            pre_post(d.ffn, 1, 2, "ffn", "post");
            break;
        }
        expand(d.ffn, 1, "ffn");
        break;
    case kLoopFfnDown:
        whole(d.down, "down");
        break;
    default:
        break;
    }
}

/* anchor = h, behind the last prelude layer's feed-forward write (and its projection). */
static void loop_anchor(RadCtx* c, const Loop& L, int64_t T) {
    RAD_ISSUE_N(c, L.op_copy, T, brows(L.b_h, T), RAD_NONE, brows(L.b_anchor, T));
}

/* The start of pass p: `h` holds m, the previous pass's output. Leaves x = Entry_p(anchor, m) in
 * `h` and every mixer's t in `zmix`; m itself is not needed again (the mixers read it only through
 * its gain-free norm, cat's first half). */
static void loop_pass_enter(RadCtx* c, const Loop& L, int p, int64_t T) {
    const RadOperand slot = praw(L.slot0, RAD_I32, T);
    const int64_t D = L.D;
    RAD_ISSUE_N(c, L.op_entry_pre, T,
                brows(L.b_anchor, T), brows(L.b_h, T), praw(L.ent_ws, RAD_F32, D),
                praw(L.ent_gs[(size_t)(p - 1)], RAD_F32, D), brows(L.b_cat, T), brows(L.b_h, T));
    /* The entry's rank-128 LoRA over the 20,480-wide cat stays libr4d's pair at every height: its
     * shrink is a WMMA's work (one block a row takes 90 us for it, the pair 30). */
    RAD_ISSUE_N(c, L.op_ent_shrink, T,
                brows(L.b_cat, T), RAD_NONE, slot, praw2(L.ent_A, RAD_BF16, L.R_ent, 2 * D),
                brows(L.b_tent, T));
    RAD_ISSUE_N(c, L.op_ent_expand, T,
                brows(L.b_tent, T), slot, praw2(L.ent_B, RAD_BF16, D, L.R_ent),
                praw(L.ent_gm[(size_t)(p - 1)], RAD_F32, D), brows(L.b_h, T));
    if (loop_ablate() & kLoopAblMix) return;
    RAD_ISSUE_N(c, L.op_mix_shrink, T,
                bcol(L.b_cat, 0, D, T), RAD_NONE, slot,
                praw2(L.mix_A, RAD_BF16, (int64_t)L.n_core() * L.R_mix, D), brows(L.b_zmix, T));
}

/* Mix_{p,i}: h = h * (1 + dk) + g * (t_i @ B_i^T), in front of core layer i of pass p. */
static void loop_mix(RadCtx* c, const Loop& L, const LoopLayer& d, int i, int64_t T) {
    const int64_t D = L.D;
    if (loop_ablate() & kLoopAblMix) return;
    if (T <= L.fused_rows && L.op_mix_apply) {
        loop_issue_apply(c, L.op_mix_apply, bcol(L.b_zmix, (int64_t)i * L.R_mix, L.R_mix, T),
                         d.mix_B, D, L.R_mix, brows(L.b_h, T), d.mix_g, d.mix_k1, T);
        return;
    }
    /* A wide step: the tiled one-launch form, without the scale's own pass over the stream. */
    if (T > kLoopWideRows && L.op_mix_wide) {
        loop_issue_apply(c, L.op_mix_wide, bcol(L.b_zmix, (int64_t)i * L.R_mix, L.R_mix, T),
                         d.mix_B, D, L.R_mix, brows(L.b_h, T), d.mix_g, d.mix_k1, T);
        return;
    }
    RAD_ISSUE_N(c, L.op_scale, T, brows(L.b_h, T), praw(d.mix_k1, RAD_F32, D), brows(L.b_h, T));
    RAD_ISSUE_N(c, L.op_mix_expand, T,
                bcol(L.b_zmix, (int64_t)i * L.R_mix, L.R_mix, T), praw(L.slot0, RAD_I32, T),
                praw2(d.mix_B, RAD_BF16, D, L.R_mix), praw(d.mix_g, RAD_F32, D), brows(L.b_h, T));
}

/* ============================== the step's layer walk ==============================
 *
 * The serial step's layer loop walks this instead of 0 .. n_layer-1 (its one change):
 *
 *   for (LoopWalk lw(c, batch, m); lw.next();) { li = lw.li; const Layer& l = lw.layer(); <body> }
 *
 * With the loop off it is exactly 0 .. n_layer-1 over m.layers and issues nothing of its own. With
 * it on, next() issues the loop's launches between the layers the body issues:
 *
 *   layers 0 .. core_start-1             the real layers
 *     behind core_start-1                anchor = h
 *   layers core_start .. core_end-1      the real layers (pass 0)
 *   for p in 1 .. T-1:                   entry of pass p, then for each core layer i:
 *                                        mixer i, then L.pass[p-1][i].lay (li = its real id)
 *   layers core_end .. +n_coda-1         L.coda[j].lay
 *   the rest                             the real layers
 *
 * and the junction dump (RADIANCE_LOOP_DUMP) around them. A pass layer's `li` is its real layer's
 * (the body's PLE check never matches one: loop_resolve refuses a PLE on a core layer). The stream
 * is `h` throughout, so what the last pass leaves is what the coda reads. */
struct LoopWalk {
    RadCtx*         c;
    const RadBatch* batch;
    const Model&    m;
    const Loop&     L;
    int64_t         T;
    int64_t         li = -1;    /* the layer the body issues next (a pass layer: its real layer) */
    int             pass = 0;   /* 0: the trunk; p >= 1: extra pass p */
    int             i = 0;      /* within a pass: the core layer's index */
    const Layer*    cur = nullptr;

    LoopWalk(RadCtx* c_, const RadBatch* b_, const Model& m_)
        : c(c_), batch(b_), m(m_), L(m_.loop), T(b_->n_tok) {
        loop_dump_begin(L, m.g, batch);
        loop_exit_begin(c, L, batch);      /* the exit gate's identity for this step */
    }
    const Layer& layer() const { return *cur; }

    bool next() {
        if (pass > 0) {
            loop_dump_h(c, L, m.g.rank, T, "p%d_l%d", pass, (int)li);
            if (++i < L.n_core()) return mix();
            if (pass + 1 < L.T) return enter(pass + 1);
            /* The last pass is behind us: with the margin measure this step's metric is how far it
             * moved the stream from pass 0's output (see "the exit gate"). */
            if (L.exit_on && L.exit_margin) loop_exit_leave(c, L, batch, T, L.b_prev);
            pass = 0;                           /* behind the last pass: the coda */
            li = L.core_end - 1;
            return trunk();
        }
        if (L.on && li >= 0) {
            if (li == L.core_start - 1) {
                loop_anchor(c, L, T);
                loop_dump_h(c, L, m.g.rank, T, "anchor");
            }
            if (li >= L.core_start && li < L.core_end)
                loop_dump_h(c, L, m.g.rank, T, "p0_l%d", (int)li);
            /* The exit gate reads the previous step's metrics and leaves this step's (see "the
             * exit gate"). Every pass is skipped when it says so: the coda then reads pass 0's
             * `h`, which is the stock graph plus the coda's LoRAs. */
            if (li == L.core_end - 1) {
                if (loop_exit_gate(c, L, batch, T)) return trunk();
                return enter(1);
            }
        }
        return trunk();
    }

private:
    bool trunk() {
        if (++li >= (int64_t)m.layers.size()) return false;
        const LoopLayer* cd = L.coda_at(li);
        cur = cd ? &cd->lay : &m.layers[(size_t)li];
        return true;
    }
    bool enter(int p) {
        pass = p;
        i = 0;
        loop_pass_enter(c, L, p, T);
        loop_dump_h(c, L, m.g.rank, T, "p%d_entry", p);
        return mix();
    }
    bool mix() {
        const LoopLayer& d = L.pass[(size_t)(pass - 1)][(size_t)i];
        loop_mix(c, L, d, i, T);
        loop_dump_h(c, L, m.g.rank, T, "p%d_mix%d", pass, i);
        li = d.layer;
        cur = &d.lay;
        return true;
    }
};
