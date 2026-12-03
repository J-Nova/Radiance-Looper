/* loop_adapter.cpp -- see loop_adapter.h. */
#include "loop_adapter.h"

#include "rad_plugin.h"      /* rad_f32_to_bf16 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace loopq {

namespace {

/* ---------------------------------------------------------------- a small JSON reader
 * Enough for a safetensors header and the adapter's sidecar: objects, arrays, strings, numbers,
 * true / false / null. Values are kept as a tree; no escapes beyond the common ones are decoded
 * (tensor names are plain ASCII). */
struct JMember;
struct JVal {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool   b = false;
    double num = 0;
    std::string str;
    std::vector<JVal> arr;
    /* std::vector of a still-incomplete type is allowed (C++17); std::pair<std::string, JVal> is
     * not, and clang + libstdc++ reject it (GitHub issue #1). Members keep the file's key order. */
    std::vector<JMember> obj;
    const JVal* find(const char* key) const;
};
struct JMember { std::string first; JVal second; };
inline const JVal* JVal::find(const char* key) const {
    for (const auto& kv : obj) if (kv.first == key) return &kv.second;
    return nullptr;
}

struct JParser {
    const char* p; const char* e;
    bool ok = true;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) ++p; }
    bool lit(const char* s) {
        const size_t n = std::strlen(s);
        if ((size_t)(e - p) >= n && std::memcmp(p, s, n) == 0) { p += n; return true; }
        return false;
    }
    std::string str() {
        std::string out;
        if (p >= e || *p != '"') { ok = false; return out; }
        ++p;
        while (p < e && *p != '"') {
            if (*p == '\\' && p + 1 < e) {
                ++p;
                switch (*p) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'u': out += '?'; p += (e - p > 4 ? 4 : e - p - 1); break;
                    default:  out += *p; break;
                }
                ++p;
            } else {
                out += *p++;
            }
        }
        if (p >= e) { ok = false; return out; }
        ++p;
        return out;
    }
    JVal val(int depth = 0) {
        JVal v;
        ws();
        if (p >= e || depth > 64) { ok = false; return v; }
        if (*p == '{') {
            ++p; v.kind = JVal::Obj; ws();
            if (p < e && *p == '}') { ++p; return v; }
            while (ok) {
                ws();
                std::string k = str();
                ws();
                if (p >= e || *p != ':') { ok = false; break; }
                ++p;
                v.obj.push_back(JMember{std::move(k), val(depth + 1)});
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == '}') { ++p; break; }
                ok = false;
            }
        } else if (*p == '[') {
            ++p; v.kind = JVal::Arr; ws();
            if (p < e && *p == ']') { ++p; return v; }
            while (ok) {
                v.arr.push_back(val(depth + 1));
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == ']') { ++p; break; }
                ok = false;
            }
        } else if (*p == '"') {
            v.kind = JVal::Str; v.str = str();
        } else if (lit("true")) {
            v.kind = JVal::Bool; v.b = true;
        } else if (lit("false")) {
            v.kind = JVal::Bool; v.b = false;
        } else if (lit("null")) {
            v.kind = JVal::Null;
        } else {
            char* end = nullptr;
            std::string tmp(p, (size_t)((e - p) < 64 ? (e - p) : 64));
            v.num = std::strtod(tmp.c_str(), &end);
            if (end == tmp.c_str()) { ok = false; return v; }
            p += end - tmp.c_str();
            v.kind = JVal::Num;
        }
        return v;
    }
};

bool read_file(const std::string& path, std::string* out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char buf[65536];
    size_t n;
    out->clear();
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out->append(buf, n);
    std::fclose(f);
    return true;
}

void cfg_from_json(const JVal& root, Config* c) {
    const JVal* lc = root.find("loop_config");
    if (!lc || lc->kind != JVal::Obj) lc = &root;
    auto num = [&](const char* k, double d) {
        const JVal* v = lc->find(k);
        return v && v->kind == JVal::Num ? v->num : d;
    };
    c->core_start  = (int)num("core_start", c->core_start);
    c->core_end    = (int)num("core_end", c->core_end);
    c->lora_rank   = (int)num("lora_rank", c->lora_rank);
    c->lora_alpha  = num("lora_alpha", c->lora_alpha);
    c->mixer_rank  = (int)num("mixer_rank", c->mixer_rank);
    c->entry_rank  = (int)num("entry_rank", c->entry_rank);
    c->coda_layers = (int)num("coda_lora_layers", c->coda_layers);
    c->cd_omega    = num("loop_cd_omega", c->cd_omega);
    /* A null t_max keeps the default (no cap). */
    c->t_max       = (int)num("t_max", c->t_max);
    if (const JVal* v = lc->find("per_pass_conditioning"); v && v->kind == JVal::Bool)
        c->per_pass = v->b;
    if (const JVal* v = lc->find("mode"); v && v->kind == JVal::Str) c->mode = v->str;
}

std::mutex g_mu;
std::map<std::string, std::weak_ptr<const Adapter>> g_open;

inline uint16_t bf(float f) { return rad_f32_to_bf16(f); }

}  /* namespace */

Adapter::~Adapter() {
    if (map_) munmap(map_, map_len_);
}

std::shared_ptr<const Adapter> Adapter::open(const std::string& st_path, std::string* err) {
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        return std::shared_ptr<const Adapter>();
    };
    std::lock_guard<std::mutex> lk(g_mu);
    if (auto it = g_open.find(st_path); it != g_open.end())
        if (auto sp = it->second.lock()) return sp;

    const int fd = ::open(st_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return fail("cannot open " + st_path);
    struct stat sb{};
    if (fstat(fd, &sb) != 0 || sb.st_size < 16) { ::close(fd); return fail("cannot stat " + st_path); }
    void* mp = mmap(nullptr, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mp == MAP_FAILED) return fail("cannot map " + st_path);

    std::shared_ptr<Adapter> ad(new Adapter());
    ad->path_ = st_path;
    ad->map_ = mp;
    ad->map_len_ = (size_t)sb.st_size;
    const uint8_t* base = (const uint8_t*)mp;
    uint64_t hlen = 0;
    std::memcpy(&hlen, base, 8);
    if (hlen == 0 || hlen > ad->map_len_ - 8 || hlen > ((uint64_t)1 << 28))
        return fail(st_path + ": not a safetensors file (header length)");
    ad->data0_ = base + 8 + hlen;
    const uint64_t data_len = ad->map_len_ - 8 - hlen;

    JParser jp{ (const char*)base + 8, (const char*)base + 8 + hlen };
    const JVal root = jp.val();
    if (!jp.ok || root.kind != JVal::Obj) return fail(st_path + ": the header is not JSON");
    for (const auto& kv : root.obj) {
        if (kv.first == "__metadata__") continue;
        const JVal* dt = kv.second.find("dtype");
        const JVal* sh = kv.second.find("shape");
        const JVal* of = kv.second.find("data_offsets");
        if (!dt || !sh || !of || of->arr.size() != 2) return fail(st_path + ": bad entry " + kv.first);
        if (dt->str != "F32") continue;       /* the adapter is F32 throughout; anything else is not ours */
        Ent e;
        int64_t n = 1;
        for (const JVal& d : sh->arr) { e.shape.push_back((int64_t)d.num); n *= (int64_t)d.num; }
        e.lo = (uint64_t)of->arr[0].num;
        e.hi = (uint64_t)of->arr[1].num;
        if (e.hi < e.lo || e.hi > data_len || (e.hi - e.lo) != (uint64_t)n * 4 || (e.lo & 3))
            return fail(st_path + ": tensor " + kv.first + " has offsets that do not match its shape");
        ad->idx_.emplace(kv.first, std::move(e));
    }
    if (ad->idx_.empty()) return fail(st_path + ": no F32 tensors");

    /* The sidecar: <stem>.json beside the file. */
    std::string js = st_path;
    const size_t dot = js.rfind('.');
    if (dot != std::string::npos) js.erase(dot);
    js += ".json";
    std::string text;
    if (read_file(js, &text)) {
        JParser cp{ text.data(), text.data() + text.size() };
        const JVal croot = cp.val();
        if (!cp.ok || croot.kind != JVal::Obj) return fail(js + ": not JSON");
        cfg_from_json(croot, &ad->cfg_);
    }
    /* The slot cap's override (Config::t_max): 3 is Strata's rule. */
    if (const char* e = std::getenv("RADIANCE_LOOP_TMAX"); e && *e) ad->cfg_.t_max = std::atoi(e);
    g_open[st_path] = ad;
    return ad;
}

TensorView Adapter::get(const std::string& name) const {
    TensorView v;
    auto it = idx_.find(name);
    if (it == idx_.end()) return v;
    v.data = (const float*)(data0_ + it->second.lo);
    v.shape = it->second.shape;
    return v;
}

int64_t Adapter::wide() const {
    const TensorView v = get("workspace_entry.g_mix_base");
    return v.ok() ? v.dim(0) : 0;
}

void slot_idx(const Config& c, int T, int p, int64_t n_slots, int* pi, int* ri) {
    int64_t cap = n_slots - 1;
    const int ms = c.max_slot();
    if (ms >= 0 && ms < cap) cap = ms;
    if (cap < 0) cap = 0;
    auto clamp = [&](int64_t v) { return (int)(v < 0 ? 0 : (v > cap ? cap : v)); };
    *pi = clamp(p - 1);
    *ri = clamp((int64_t)T - 1 - p);
}

LoraPair fold_lora(const Adapter& ad, const std::string& prefix, int T, int p) {
    LoraPair out;
    const TensorView a = ad.get(prefix + ".lora_a"), b = ad.get(prefix + ".lora_b");
    if (!a.ok() || !b.ok() || a.shape.size() != 2 || b.shape.size() != 2 || b.dim(1) != a.dim(0))
        return out;
    const int64_t r = a.dim(0), in = a.dim(1), o = b.dim(0);
    const Config& c = ad.cfg();
    const float scale = (r > 0 && c.lora_alpha > 0.0) ? (float)(c.lora_alpha / (double)r)
                                                       : (r > 0 ? 1.0f : 0.0f);
    std::vector<float> gate((size_t)r, 1.0f);
    if (c.per_pass && p > 0) {
        const TensorView pd = ad.get(prefix + ".pass_delta"), rd = ad.get(prefix + ".rem_delta");
        if (pd.ok() && rd.ok() && pd.dim(1) == r && rd.dim(1) == r) {
            int pi = 0, ri = 0;
            slot_idx(c, T, p, pd.dim(0), &pi, &ri);
            for (int64_t j = 0; j < r; ++j)
                gate[(size_t)j] = gate[(size_t)j] + pd.data[pi * r + j] + rd.data[ri * r + j];
        }
    }
    out.r = r; out.in = in; out.out = o;
    out.A.assign(a.data, a.data + r * in);
    out.B.resize((size_t)(o * r));
    for (int64_t n = 0; n < o; ++n)
        for (int64_t j = 0; j < r; ++j)
            out.B[(size_t)(n * r + j)] = b.data[n * r + j] * (gate[(size_t)j] * scale);
    return out;
}

std::vector<uint16_t> stack_a(const std::vector<const LoraPair*>& mods, Span cols, int64_t r_each) {
    const int64_t K = cols.n();
    int64_t R = 0;
    for (const LoraPair* m : mods) R += (m && m->ok()) ? m->r : r_each;
    std::vector<uint16_t> out((size_t)(R * K), 0);
    int64_t j0 = 0;
    for (const LoraPair* m : mods) {
        if (!m || !m->ok()) { j0 += r_each; continue; }
        for (int64_t j = 0; j < m->r; ++j)
            for (int64_t k = 0; k < K; ++k)
                out[(size_t)((j0 + j) * K + k)] = bf(m->A[(size_t)(j * m->in + cols.lo + k)]);
        j0 += m->r;
    }
    return out;
}

std::vector<uint16_t> stack_b(const std::vector<BPiece>& pieces, int64_t R) {
    int64_t N = 0;
    for (const BPiece& q : pieces) N += q.rows.n();
    std::vector<uint16_t> out((size_t)(N * R), 0);
    int64_t n0 = 0;
    for (const BPiece& q : pieces) {
        if (q.p && q.p->ok())
            for (int64_t n = 0; n < q.rows.n(); ++n)
                for (int64_t j = 0; j < q.p->r; ++j)
                    out[(size_t)((n0 + n) * R + q.j0 + j)] =
                        bf(q.p->B[(size_t)((q.rows.lo + n) * q.p->r + j)]);
        n0 += q.rows.n();
    }
    return out;
}

EntryHost entry_static(const Adapter& ad) {
    EntryHost e;
    const TensorView a = ad.get("workspace_entry.entry_a"), b = ad.get("workspace_entry.entry_b");
    const TensorView ws = ad.get("workspace_entry.norm_s.weight");
    const TensorView wa = ad.get("workspace_entry.norm_a.weight");
    if (!a.ok() || !b.ok() || !ws.ok() || !wa.ok()) return e;
    const int64_t R = a.dim(0), D = b.dim(0);
    if (a.dim(1) != 2 * D || b.dim(1) != R || ws.dim(0) != D || wa.dim(0) != D) return e;
    e.A.resize((size_t)(R * 2 * D));
    for (int64_t j = 0; j < R; ++j) {
        for (int64_t k = 0; k < D; ++k) {
            e.A[(size_t)(j * 2 * D + k)]     = bf(a.data[j * 2 * D + k] * ws.data[k]);
            e.A[(size_t)(j * 2 * D + D + k)] = bf(a.data[j * 2 * D + D + k] * wa.data[k]);
        }
    }
    e.B.resize((size_t)(D * R));
    for (int64_t i = 0; i < D * R; ++i) e.B[(size_t)i] = bf(b.data[i]);
    e.w_s.assign(ws.data, ws.data + D);
    e.R = R; e.D = D;
    return e;
}

static bool slot_vec(const Adapter& ad, const char* base, const char* pass, const char* rem,
                     int T, int p, std::vector<float>* out) {
    const TensorView b = ad.get(base);
    if (!b.ok()) return false;
    const int64_t D = b.dim(0);
    out->assign(b.data, b.data + D);
    const TensorView ps = ad.get(pass), rs = ad.get(rem);
    if (ad.cfg().per_pass && ps.ok() && rs.ok() && ps.dim(1) == D && rs.dim(1) == D) {
        int pi = 0, ri = 0;
        slot_idx(ad.cfg(), T, p, ps.dim(0), &pi, &ri);
        for (int64_t k = 0; k < D; ++k)
            (*out)[(size_t)k] = (*out)[(size_t)k] + ps.data[pi * D + k] + rs.data[ri * D + k];
    }
    return true;
}

bool entry_pass(const Adapter& ad, int T, int p, std::vector<float>* gs, std::vector<float>* gm) {
    if (!slot_vec(ad, "workspace_entry.g_state_base", "workspace_entry.g_state_pass",
                  "workspace_entry.g_state_rem", T, p, gs))
        return false;
    for (float& v : *gs) v = std::tanh(v);
    return slot_vec(ad, "workspace_entry.g_mix_base", "workspace_entry.g_mix_pass",
                    "workspace_entry.g_mix_rem", T, p, gm);
}

MixerHost mixer_static(const Adapter& ad) {
    MixerHost m;
    const int n = ad.cfg().core_end - ad.cfg().core_start;
    if (n <= 0) return m;
    for (int i = 0; i < n; ++i) {
        const std::string pf = "core_steps." + std::to_string(i) + ".mixer.";
        const TensorView a = ad.get(pf + "mix_a"), b = ad.get(pf + "mix_b"), w = ad.get(pf + "norm.weight");
        if (!a.ok() || !b.ok() || !w.ok()) return MixerHost{};
        const int64_t R = a.dim(0), D = a.dim(1);
        if (b.dim(0) != D || b.dim(1) != R || w.dim(0) != D) return MixerHost{};
        if (i == 0) {
            m.R = R; m.D = D; m.n = n;
            m.A_all.resize((size_t)(n * R * D));
            m.B.resize((size_t)n);
        } else if (R != m.R || D != m.D) {
            return MixerHost{};
        }
        uint16_t* dst = m.A_all.data() + (size_t)i * (size_t)(R * D);
        for (int64_t j = 0; j < R; ++j)
            for (int64_t k = 0; k < D; ++k) dst[j * D + k] = bf(a.data[j * D + k] * w.data[k]);
        m.B[(size_t)i].resize((size_t)(D * R));
        for (int64_t q = 0; q < D * R; ++q) m.B[(size_t)i][(size_t)q] = bf(b.data[q]);
    }
    return m;
}

bool mixer_pass(const Adapter& ad, int i, int T, int p, std::vector<float>* g, std::vector<float>* k1) {
    const std::string pf = "core_steps." + std::to_string(i) + ".mixer.";
    if (!slot_vec(ad, (pf + "gamma").c_str(), (pf + "gamma_pass").c_str(),
                  (pf + "gamma_rem").c_str(), T, p, g))
        return false;
    if (!slot_vec(ad, (pf + "delta_kappa").c_str(), (pf + "dkappa_pass").c_str(),
                  (pf + "dkappa_rem").c_str(), T, p, k1))
        return false;
    for (float& v : *k1) v = 1.0f + v;
    return true;
}

std::string core_key(int i, const char* module) {
    return "core_steps." + std::to_string(i) + ".layer." + module;
}
std::string coda_key(int j, const char* module) {
    return "coda." + std::to_string(j) + "." + module;
}

}  /* namespace loopq */
