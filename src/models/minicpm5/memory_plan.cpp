#include "memory_plan.hpp"
#include "../../program/serve/state.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/routed_memory.hpp"

#include <algorithm>

namespace basalt::models::minicpm5 {

int64_t Sizing::history_width(int64_t ctx) {
    // Each row is padded to the requested penalty window even for a short context.
    return std::max<int64_t>(program::serve::Runtime::kPenaltyWindowCap, ctx);
}

size_t Sizing::partial_floats(int64_t ctx) const {
    // Split-K, attention and routed outputs use the same storage at different points on one stream.
    return std::max({split_floats, size_t(MaxPairs) * H, kernels::gqa_decode_scratch_floats(ctx, AttentionRows, Heads, D)});
}

void Sizing::size_card(model::CardMemory& c, int64_t ctx, bool int8) const {
    using core::cuda_malloc_bytes;
    c.weights = weights;
    c.workspace = scratch + cuda_malloc_bytes(history_count(ctx) * sizeof(int32_t)) +
                  cuda_malloc_bytes(partial_floats(ctx) * sizeof(float));
    c.kv_per_token = 2 * layers * (cache_data_bytes(1, int8) + cache_scale_bytes(1, int8));
    c.kv = c.kv_full = 2 * layers * (cuda_malloc_bytes(cache_data_bytes(ctx, int8)) +
                                    cuda_malloc_bytes(cache_scale_bytes(ctx, int8)));
    c.runtime = core::pin_mapping_bytes(pinned);
}

std::string StartPlan::refusal(int64_t ctx, bool int8, uint64_t free) const {
    return core::routed_refusal(*this, MaxContext, ctx, int8, free);
}

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    core::plan_routed_memory<Model, StartPlan>("minicpm5", cache_formats(), MaxContext, ask, p);
}

}  // namespace basalt::models::minicpm5
