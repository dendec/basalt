#pragma once

#include "basalt/core/routed_session.hpp"
#include "basalt/kernels/logprobs.hpp"
#include <algorithm>
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"

#include <cstring>
#include <utility>

namespace basalt::core {

namespace routed_state {
constexpr uint64_t StateVersion = 2;
struct RoutedCheckpoint {
    uint64_t version;
    int64_t pos;
    int32_t format, layers;
    uint64_t pack_identity;
};
static_assert(sizeof(RoutedCheckpoint) == 32);
}  // namespace

template<class Model> RoutedSession<Model>::RoutedSession(Model& model) : m(model), tiers{model.tier.get()} {
    draws.init(Vocab, [this](size_t bytes) -> void* {
        try { return m.take(bytes); } catch (const std::exception&) { return nullptr; }
    });
}

template<class Model> model::Result RoutedSession<Model>::validate(int64_t pos, const int32_t* tokens, int n) const {
    if (pos < 0 || pos > valid) return error("position outside the cached prefix");
    if (n < 0 || n > m.capacity - pos) return {model::Status::Refused, m.desc().arch + ": context exceeded"};
    if (n && !tokens) return error("missing input tokens");
    for (int t = 0; t < n; ++t)
        if (tokens[t] < 0 || tokens[t] >= Vocab) return error("token outside vocabulary");
    return {};
}

template<class Model> model::Result RoutedSession<Model>::prefill_chunk(const model::PrefillRequest& r) try {
    if (r.n_images) return error("text only");
    if (auto result = validate(r.pos, r.tokens, r.n_tokens); !result.ok()) return result;
    reset_prefix((int) r.pos);
    for (int i = 0; i < r.n_tokens;) {
        if (r.stop && r.stop()) return {};
        const int n = std::min(Window, r.n_tokens - i);
        m.forward(r.tokens + i, n, (int) r.pos + i, false);
        i += n;
        valid = (int) r.pos + i;
        if (r.progress) r.progress(i);
    }
    return {};
} catch (const std::exception& e) { return error(e.what()); }

template<class Model> model::Result RoutedSession<Model>::decode_window(const model::DecodeRequest& r) try {
    const int n = r.n_tokens;
    if (n < 1 || n > max_window()) return error("invalid decode window");
    if (auto result = validate(r.pos, r.tokens, n); !result.ok()) return result;
    const int len = r.history ? r.history_len : 0;
    if (len < 0 || len > Sizing::history_width(m.capacity)) return error("invalid history length");
    reset_prefix((int) r.pos);
    m.forward(r.tokens, n, (int) r.pos, true);
    valid = (int) r.pos + n;
    row_count = n;
    if (len) check(cudaMemcpyAsync(m.history, r.history, sizeof(int32_t) * n * len, cudaMemcpyHostToDevice, m.stream));
    rows = {m.logits, m.stream, m.history, len};
    sampling = r.sampling ? *r.sampling : kernels::SamplerParams{};
    if (!r.sampling) sampling.greedy = true;
    if (r.row_tokens) {
        if (!sampling.greedy && sampling.temperature > 0.f &&
            kernels::sampler_list_len(sampling.top_k, Vocab) > kernels::kSamplerNarrowMax &&
            !kernels::sampler_wide_reserve(Vocab, m.stream)) return error("cannot reserve sampler workspace");
        sampling.logit_bias = draws.bias();
        kernels::sample_tokens(m.logits, n, Vocab, len ? m.history : nullptr, len, sampling, m.pick, m.stream);
        check(cudaMemcpyAsync(r.row_tokens, m.pick, n * sizeof(int32_t), cudaMemcpyDeviceToHost, m.stream));
        check(cudaStreamSynchronize(m.stream));
        if (r.next_token) *r.next_token = r.row_tokens[n - 1];
    } else if (r.next_token) {
        if (auto result = resample_row(n - 1, nullptr, nullptr, *r.next_token); !result.ok()) return result;
    }
    if (r.logits) return copy_logits(n - 1, r.logits);
    return {};
} catch (const std::exception& e) { return error(e.what()); }

template<class Model> model::Result RoutedSession<Model>::set_logit_bias(const float* bias) {
    std::string err;
    if (!draws.set_bias(bias, m.stream, err)) return error(err);
    return {};
}

template<class Model> model::Result RoutedSession<Model>::resample_row(int row, const uint32_t* mask, const float* bias, int32_t& token) {
    if (row < 0 || row >= row_count || !rows.logits) return error("no such logit row");
    std::string err;
    if (!draws.redraw(rows, row, sampling, mask, bias, true, m.pick, &token, err)) return error(err);
    return {};
}

template<class Model> model::Result RoutedSession<Model>::copy_logits(int row, float* out) try {
    if (row < 0 || row >= row_count || !rows.logits || !out) return error("no such logit row");
    check(cudaMemcpyAsync(out, m.logits + row * Vocab, Vocab * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
    check(cudaStreamSynchronize(m.stream));
    return {};
} catch (const std::exception& e) { return error(e.what()); }

template<class Model> model::Result RoutedSession<Model>::row_logprobs(int row, int n, const int32_t* picks, int top, float* out) {
    if (row < 0 || n <= 0 || row > row_count - n || !rows.logits || !picks || !out || top < 0 || top > kernels::kLogprobMaxTop)
        return error("invalid logprob request");
    if (draws.logprobs(rows, row, n, picks, top, m.lp_scratch, m.lp_out, m.pick, out) != core::HeadDraws::Logprobs::ok)
        return error("cannot read logprobs");
    return {};
}

template<class Model> size_t RoutedSession<Model>::running_bytes() const { return sizeof(routed_state::RoutedCheckpoint); }

template<class Model> model::Result RoutedSession<Model>::running_state(int64_t pos, bool save, core::RunningState& state) {
    if (pos < 0 || pos > m.capacity || (save && pos > valid)) return error("invalid checkpoint position");
    state = {};
    state.stream = m.stream;
    state.head.resize(running_bytes());
    if (save) {
        const routed_state::RoutedCheckpoint head{routed_state::StateVersion, pos, m.cache_format(), m.cache_layers(), m.pack_identity};
        std::memcpy(state.head.data(), &head, sizeof(head));
    }
    return {};
}

template<class Model> model::Result RoutedSession<Model>::running_restored(int64_t pos, const uint8_t* head) {
    const int staged = std::exchange(staged_cells, -1);
    if (!head) return error("missing checkpoint header");
    routed_state::RoutedCheckpoint saved;
    std::memcpy(&saved, head, sizeof(saved));
    if (saved.version != routed_state::StateVersion || saved.pos != pos || pos < 0 || pos > m.capacity)
        return error("invalid checkpoint");
    if (saved.pack_identity != m.pack_identity) return error("checkpoint belongs to another pack");
    if (saved.format != m.cache_format() || saved.layers != m.cache_layers()) return error("incompatible checkpoint KV layout");
    // A local checkpoint can only rewind. A parked checkpoint must match the cells just copied.
    if (staged >= 0 ? pos != staged : pos > valid) return error("checkpoint outside the cached prefix");
    reset_prefix((int) pos);
    return {};
}

template<class Model> model::Result RoutedSession<Model>::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) try {
    if (positions < 0 || positions > valid) return error("invalid cache prefix");
    check(cudaStreamSynchronize(m.stream));
    kv.clear();
    kv.resize(m.cache_layers());
    const size_t bytes = m.data_bytes(positions), scales = m.scale_bytes(positions);
    auto save = [&](core::ConversationBuffer& b, const void* src, size_t bytes) {
        b.resize_for_overwrite(bytes);
        return b.visit(0, bytes, [&](uint8_t* dst, size_t n, size_t off) {
            return core::device_copy(dst, (const uint8_t*) src + off, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        });
    };
    for (size_t i = 0; i < kv.size(); ++i) {
        auto& l = kv[i];
        l.format = m.cache_format();
        l.cells = positions;
        l.heads = KvHeads;
        l.head_dim = D;
        l.page_size = 1;
        const auto& src = m.layer(i);
        if (!save(l.k, src.key_data(), bytes) || !save(l.v, src.value_data(), bytes) ||
            (scales && (!save(l.k_scale, src.q8.ks, scales) || !save(l.v_scale, src.q8.vs, scales))))
            return error("saving KV failed");
    }
    return {};
} catch (const std::exception& e) { return error(e.what()); }

template<class Model> model::Result RoutedSession<Model>::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) try {
    staged_cells = -1;
    if (positions < 0 || positions > m.capacity || kv.size() != (size_t) m.cache_layers()) return error("invalid saved KV dimensions");
    const size_t bytes = m.data_bytes(positions), scales = m.scale_bytes(positions);
    for (const auto& l : kv)
        if (l.format != m.cache_format() || l.cells < positions || l.heads != KvHeads || l.head_dim != D || l.page_size != 1 ||
            l.k.size() < bytes || l.v.size() < bytes || l.k_scale.size() < scales || l.v_scale.size() < scales ||
            (!m.int8_kv && (l.k_scale.size() || l.v_scale.size())) || l.pooled.size())
            return error("incompatible saved KV layer");
    check(cudaStreamSynchronize(m.stream));
    reset_prefix(0);
    auto restore = [&](const core::ConversationBuffer& b, void* dst, size_t bytes) {
        return b.visit(0, bytes, [&](const uint8_t* src, size_t n, size_t off) {
            return core::device_copy((uint8_t*) dst + off, src, n, cudaMemcpyHostToDevice) == cudaSuccess;
        });
    };
    for (size_t i = 0; i < kv.size(); ++i) {
        const auto& dst = m.layer(i);
        const auto& l = kv[i];
        if (!restore(l.k, dst.key_data(), bytes) || !restore(l.v, dst.value_data(), bytes) ||
            (scales && (!restore(l.k_scale, dst.q8.ks, scales) || !restore(l.v_scale, dst.q8.vs, scales))))
            return error("restoring KV failed");
    }
    staged_cells = (int) positions;
    return {};
} catch (const std::exception& e) { return error(e.what()); }

}  // namespace basalt::core
