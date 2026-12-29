#pragma once

#include "basalt/core/routed_window.hpp"
#include "basalt/core/routed_session.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/adapter.hpp"

#include <array>
#include <stdexcept>

namespace basalt::models::minicpm5 {

namespace wg = kernels::wgemm;
using model::Result;
using model::Status;
using Sessions = std::vector<std::unique_ptr<model::ModelSession>>;
constexpr int Layers = 28, H = 2048, Vocab = 130560, Experts = 160, Used = 16, FF = 512;
constexpr int Heads = 32, KvHeads = 2, D = 128, Q = Heads * D, KV = KvHeads * D;
constexpr int Dense = 8192, MaxContext = 524288;
constexpr uint64_t Blob = 3ull * H * FF / 64 * 36 + 16;
constexpr float Eps = 1e-6f, Theta = 5000000.f, Scale = 3.66f;

std::unique_ptr<model::ModelAdapter> make_adapter();
model::ModelDesc description();
inline Result error(const std::string& msg) { return {Status::Error, "minicpm5: " + msg}; }

inline model::KvFormats cache_formats() { return {{"fp16"}, {"int8", true}}; }

constexpr size_t cache_data_bytes(size_t n, bool int8) { return n * KV * (int8 ? 1 : sizeof(uint16_t)); }
constexpr size_t cache_scale_bytes(size_t n, bool int8) { return int8 ? kernels::kv_scale_bytes(n * KV, false) : 0; }

struct Layer {
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *bias = nullptr;
    const uint16_t* router = nullptr;
    wg::Call qkv, output, gate_up, down;
    uint16_t *keys = nullptr, *values = nullptr;
    kernels::KvInt8 q8;
    void* key_data() const { return q8.k ? (void*) q8.k : (void*) keys; }
    void* value_data() const { return q8.v ? (void*) q8.v : (void*) values; }
};

constexpr int Block = 7, VerifyRows = Block + 1, Stages = 5, Rank = 256;
struct DraftLayer : Layer {
    wg::Call context;
    float *q_norm = nullptr, *k_norm = nullptr;
};

struct DSpark {
    DraftLayer layers[Stages];
    wg::Call fc, head, markov;
    uint16_t* taps = nullptr;
    core::MappedTable w1;
    float *hidden_norm = nullptr, *norm = nullptr, *confidence = nullptr, *bias = nullptr;
    float *base = nullptr, *features = nullptr;
    float projection[H + Rank], intercept;
    int pending = 0, anchor = 0;
};

using Routing = core::RoutedWindow<H, FF, Experts, Used, VerifyRows>;
using Staging = Routing::Staging;
constexpr int Window = Routing::Window, AttentionRows = 8, MaxPairs = Routing::MaxPairs;
static_assert(Blob == Routing::Blob);

struct Sizing;
struct StartPlan;

class Model final : public model::LoadedModel, public Routing {
    friend class Session;
    friend class core::RoutedSession<Model>;
    using MemorySizing = Sizing;
    static constexpr int VocabSize = Vocab, ExpertCount = Experts, TopK = Used, KeyHeads = KvHeads, HeadDim = D;
    static Result failure(const std::string& msg) { return error(msg); }
    void clear_draft() { if (draft) draft->pending = 0; }
public:
    ~Model() override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return capacity; }
    static StartPlan measure(const model::LoadRequest&, const core::ModelFile&);
    Result plan(const model::LoadRequest&, core::LoadPlan&, Sessions&) override;
    Result attach(const model::LoadRequest&, Sessions&) override;
    const Layer& layer(size_t i) const { return i < Layers ? layers[i] : draft->layers[i - Layers]; }
    int cache_layers() const { return Layers + (draft ? Stages : 0); }
    size_t cache_bytes(size_t n) const { return 2 * cache_layers() * (data_bytes(n) + scale_bytes(n)); }
    std::unique_ptr<DSpark> draft;
    void propose(int anchor, int pos, int n);
    void forward(const int32_t* tokens, int n, int pos, bool head);
    void* take(size_t bytes);
    template<class T> T* alloc(size_t n) { return static_cast<T*>(take(n * sizeof(T))); }

    int device = 0;
    bool int8_kv = false;
    int cache_format() const { return int8_kv ? 2 : 1; }
    size_t data_bytes(size_t n) const { return cache_data_bytes(n, int8_kv); }
    size_t scale_bytes(size_t n) const { return cache_scale_bytes(n, int8_kv); }
    int capacity = 0;
    int verify_rows = 1;
    float *logits = nullptr, *lp_scratch = nullptr, *lp_out = nullptr;
    int32_t *history = nullptr, *pick = nullptr;
private:
    void allocate_context(const Sizing&);
    Sizing layout(const model::LoadRequest&, const core::ModelFile&, core::LoadPlan*);
    model::ModelDesc desc_ = description();
    std::vector<void*> owned;
    uint64_t pack_identity = 0;
    int fd = -1;
    std::array<Layer, Layers> layers{};
    wg::Call head;
    core::MappedTable embedding;
    const float* final_norm = nullptr;
    int32_t *input = nullptr, *pos3 = nullptr;
    float *qgate = nullptr, *k = nullptr, *v = nullptr, *query = nullptr;
};

class Session final : public core::RoutedSession<Model> {
public:
    using RoutedSession::RoutedSession;
    bool copy_drafts() const override { return max_window() > 1; }
    Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    Result draft_end(int32_t*, float*, int, int&, const DraftNeed&) override;
};

}  // namespace basalt::models::minicpm5
