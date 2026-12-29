#pragma once

#include "basalt/core/head_draws.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/model/adapter.hpp"

namespace basalt::core {

template<class Model> class RoutedSession : public model::ModelSession {
public:
    explicit RoutedSession(Model& model);
    int max_window() const override { return m.verify_rows; }
    model::Result decode_window(const model::DecodeRequest&) override;
    model::Result prefill_chunk(const model::PrefillRequest&) override;
    size_t running_bytes() const override;
    model::Result running_state(int64_t, bool, core::RunningState&) override;
    model::Result running_restored(int64_t, const uint8_t*) override;
    size_t cells_bytes(int64_t positions) const override {
        return m.cache_bytes(positions);
    }
    std::vector<CardKv> kv_by_card() const override { return {{m.device, cells_bytes(m.capacity)}}; }
    model::Result save_cells(std::vector<core::ConversationKv>&, int64_t) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>&, int64_t) override;
    model::Result set_logit_bias(const float*) override;
    model::Result copy_logits(int, float*) override;
    model::Result resample_row(int, const uint32_t*, const float*, int32_t&) override;
    model::Result row_logprobs(int, int, const int32_t*, int, float*) override;
    std::pair<int,int> routed_experts() const override { return {Experts, Used}; }
    ExpertCounts expert_counts() const override { return core::tier_counts(tiers); }
    std::vector<CardExperts> experts_by_card() const override { return core::tier_cards(tiers); }
    bool expert_map(int64_t& n, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        return core::tier_map(tiers, n, homes, routed);
    }
    std::string info_words() const override { return core::tier_info_words(tiers, m.int8_kv ? "kv=int8" : "kv=fp16"); }
protected:
    static constexpr int Vocab = Model::VocabSize, Window = Model::Window;
    static constexpr int Experts = Model::ExpertCount, Used = Model::TopK;
    static constexpr int KvHeads = Model::KeyHeads, D = Model::HeadDim;
    using Sizing = typename Model::MemorySizing;
    static model::Result error(const std::string& msg) { return Model::failure(msg); }
    static void check(cudaError_t rc) { Model::check(rc); }
    Model& m;
    core::ExpertTier* tiers[1];
    core::HeadDraws draws;
    core::HeadRows rows;
    kernels::SamplerParams sampling;
    int valid = 0, row_count = 0;
    int staged_cells = -1;  // A parked prefix awaits its running-state header.
    void reset_prefix(int pos) {
        m.clear_draft();
        valid = pos;
        staged_cells = -1;
        rows = {};
        row_count = 0;
    }
    model::Result validate(int64_t pos, const int32_t* tokens, int n) const;
};

}  // namespace basalt::core
