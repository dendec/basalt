#include "memory_plan.hpp"

#include <algorithm>

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "unicode_flags.hpp"
#include "basalt/program/options.hpp"

namespace basalt::models::hyv3 {

model::ModelDesc description() {
    model::ModelDesc d;
    d.arch = "hyv3";
    d.n_layers = Layers;
    d.n_embd = H;
    d.n_vocab = Vocab;
    d.n_expert = Experts;
    d.n_expert_used = Used;
    d.n_ff_exp = FF;
    d.n_expert_shared = 1;
    d.context_length = MaxContext;
    d.expert_gate_up_type.assign(Layers, 40);
    d.expert_gate_up_type[0] = 0;
    d.expert_down_type = d.expert_gate_up_type;
    return d;
}

namespace {
class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "hyv3"; }
    std::string validate(const GgufFile& g) const override {
        const std::pair<const char*, float> fields[] = {
            {"block_count", Layers}, {"embedding_length", H}, {"expert_count", Experts}, {"expert_used_count", Used},
            {"expert_shared_count", 1}, {"expert_feed_forward_length", FF}, {"feed_forward_length", Dense},
            {"leading_dense_block_count", 1}, {"expert_weights_scale", Scale}, {"expert_weights_norm", 1},
            {"attention.head_count", Heads}, {"attention.head_count_kv", KvHeads}, {"attention.key_length", D},
            {"attention.layer_norm_rms_epsilon", Eps}, {"rope.freq_base", Theta}, {"context_length", MaxContext},
            {"vocab_size", Vocab}
        };
        for (auto [key, value] : fields) {
            const auto* entry = g.get(std::string("hyv3.") + key);
            if (!entry || !entry->is_num() || (float) entry->num() != value) return std::string("invalid hyv3.") + key;
        }
        const auto* gate = g.get("hyv3.expert_gating_func");
        const auto* tokens = g.get("tokenizer.ggml.tokens");
        if (!gate || gate->s != "sigmoid") return "hyv3 requires sigmoid routing";
        if (!tokens || tokens->count != Vocab) return "invalid hyv3 vocabulary";
        return {};
    }
    model::ModelDesc describe(const GgufFile&) const override { return description(); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Model>(); }
    model::KvFormats kv_formats() const override { return cache_formats(); }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (auto code = model::check_kv(kv_formats(), o.kv, "basalt hyv3")) return code;
        if (o.kv.empty()) o.kv = model::kv_default(kv_formats());
        return std::nullopt;
    }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { hyv3::plan_memory(ask, out); }
    int max_slots() const override { return 1; }
    program::GpuModes gpu_modes() const override { return {1, 0, 0, false}; }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", arch()}; }
    PreTokenizer pretokenizer() const override {
        return {"hyv3", [](const char* text, size_t size, std::vector<size_t>& ends) {
            program::tokenizer::pretok_cjk_words(text, size, ends, program::tokenizer::CjkWordMode::Left3Resplit);
        }};
    }
    model::TokenNames token_names() const override {
        return {{"<eos:6124c78e>"}, "<｜hy_User｜>", "", "", "", ""};
    }
    program::grammar::ToolForm tool_form() const override { return {}; }
};
}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::hyv3
