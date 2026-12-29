#include "memory_plan.hpp"

#include <algorithm>

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/program/glm_forms.hpp"
#include "basalt/program/options.hpp"

namespace basalt::models::minicpm5 {

model::ModelDesc description() {
    model::ModelDesc d;
    d.arch = "minicpm5";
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
    const char* arch() const override { return "minicpm5"; }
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
            const auto* entry = g.get(std::string("minicpm5.") + key);
            if (!entry || !entry->is_num() || (float) entry->num() != value) return std::string("invalid minicpm5.") + key;
        }
        const auto* layout = g.get("minicpm5.attention.q_gate_layout");
        const auto* gate = g.get("minicpm5.expert_gating_func");
        const auto* tokens = g.get("tokenizer.ggml.tokens");
        if (!layout || layout->s != "per_head" || !gate || gate->s != "sigmoid")
            return "minicpm5 requires per-head gates and sigmoid routing";
        if (!tokens || tokens->count != Vocab) return "invalid minicpm5 vocabulary";
        return {};
    }
    model::ModelDesc describe(const GgufFile&) const override { return description(); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Model>(); }
    model::KvFormats kv_formats() const override { return cache_formats(); }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (auto code = model::check_kv(kv_formats(), o.kv, "basalt minicpm5")) return code;
        if (o.kv.empty()) o.kv = model::kv_default(kv_formats());
        return std::nullopt;
    }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { minicpm5::plan_memory(ask, out); }
    int max_slots() const override { return 1; }
    program::GpuModes gpu_modes() const override { return {1, 0, 0, false}; }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", arch()}; }
    PreTokenizer pretokenizer() const override { return {"minicpm5", program::tokenizer::pretok_isolated_numbers}; }
    model::TokenNames token_names() const override {
        return {{"</s>", "<|im_end|>"}, "<|im_start|>", "", "", "assistant", "system"};
    }
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<function name=\"";
        f.call_close = "</function>";
        f.fn_mid = "\">";
        f.param_open = "<param name=\"";
        f.param_mid_text = "\">";
        f.param_mid_value = "\">";
        f.param_close = "</param>";
        f.text_end = "]]>";
        f.text_reopen = "<![CDATA[";
        f.trigger = f.call_open;
        return f;
    }
};
}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::minicpm5
