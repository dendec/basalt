#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/model/adapter.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace basalt::core {

inline uint64_t tensor_number(const core::Json& object, const char* name) {
    const auto* f = object.get(name);
    if (!f || f->type != core::Json::Type::Int || f->neg) throw std::runtime_error(std::string("invalid ") + name);
    return f->u;
}

// Uniform NVFP4 layers following the first dense block.
inline void read_routed_layout(const ModelFile& file, ExpertTierSpec& spec, uint64_t blob) {
    const int experts = spec.n_expert;
    spec.range = file.range("experts");
    std::vector<uint8_t> bytes;
    std::string err;
    if (spec.range.bytes != spec.n_layers * experts * blob || file.range("experts.layout").bytes > 65536)
        throw std::runtime_error("invalid expert section size");
    if (!file.read("experts.layout", bytes, err)) throw std::runtime_error(err);
    std::istringstream input(std::string(bytes.begin(), bytes.end()));
    std::string line;
    if (!std::getline(input, line) || !line.starts_with("# experts v6:")) throw std::runtime_error("expected experts.layout v6");
    spec.layers.resize(spec.n_layers);
    for (int i = 1; i <= spec.n_layers; ++i) {
        int layer, gu, down;
        uint64_t offset, size;
        if (!(input >> layer >> gu >> down >> offset >> size) || layer != i || gu != 40 || down != 40 ||
            offset != (i - 1) * experts * blob || size != blob)
            throw std::runtime_error("bad expert layout for layer " + std::to_string(i));
        spec.layers[i - 1] = {gu, down, offset, size};
    }
    if (input >> line) throw std::runtime_error("extra expert layout row");
}

template<class StartPlan>
void reserve_routed_tier(StartPlan& plan, const model::LoadRequest& r, const ModelFile& file, uint64_t blob) {
    auto& spec = plan.spec;
    read_routed_layout(file, spec, blob);
    spec.path = file.path();
    spec.gpus = r.gpus;
    spec.diag_tier_ram = r.diag_tier_ram;
    spec.diag_tier_vram = r.diag_tier_vram;
    spec.diag_tier_frozen = r.diag_tier_frozen;
    spec.vram_reserve_mib = r.vram_reserve_mib;
    spec.expert_cache = r.expert_cache;
    spec.resident_budget = r.resident_budget;
    spec.pool_workers = r.pool_workers;
    spec.pool_affinity = r.pool_affinity;
    spec.pool_affinity_given = r.pool_affinity_given;
    spec.expert_profile = r.expert_profile;
    spec.keep_homes = true;  // The full KV and prompt workspace are allocated before the tier opens.
    spec.claims_per_row = 128;
    spec.victim_half_life = 256;
    spec.admit_margin = 2;
    auto& reserve = plan.reserve;
    reserve.homes = reserve.copies = reserve.modules = 256ull << 20;
    // One home keeps the CPU path available for the other routes. An explicit cache must fit in full.
    auto minimum = spec;
    minimum.top_k = std::clamp(spec.expert_cache / spec.n_layers, 1, spec.n_expert);
    plan.minimum = core::ExpertTier::least_free(minimum, reserve);
    plan.unified = core::current_device_unified_memory();
}

struct RoutedTensors {
    const Json& tensors;
    uint64_t dense_bytes;
    std::vector<std::pair<uint64_t, uint64_t>> spans;

    std::pair<uint64_t, uint64_t> take(const std::string& name, int type, int cols, int rows) {
        const auto* t = tensors.get(name);
        if (!t || tensor_number(*t, "type_id") != (uint64_t) type) throw std::runtime_error("missing or mistyped " + name);
        const auto* shape = t->get("shape");
        const uint64_t count = (uint64_t) cols * std::max(rows, 1);
        const uint64_t bytes = type == 45 ? count * 9 / 16 : type == 44 ? count : count * (type == 30 ? 2 : 4);
        const uint64_t off = tensor_number(*t, "offset");
        if (!shape || !shape->is_array() || shape->count != (rows ? 2u : 1u) || shape->items[0].num() != cols ||
            (rows && shape->items[1].num() != rows) || tensor_number(*t, "bytes") != bytes || off % 4096 ||
            off > dense_bytes || bytes > dense_bytes - off) throw std::runtime_error("bad shape or range for " + name);
        spans.emplace_back(off, off + bytes);
        return {off, bytes};
    }

    void finish() {
        if (spans.size() != tensors.members.size()) throw std::runtime_error("unexpected dense tensor");
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i)
            if (spans[i].first < spans[i - 1].second) throw std::runtime_error("overlapping dense tensors");
    }
};

}  // namespace basalt::core
