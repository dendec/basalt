#pragma once

#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>

namespace basalt::core {

template<class StartPlan>
std::string routed_refusal(const StartPlan& plan, int max_context, int64_t ctx, bool int8, uint64_t free) {
    const auto fits = [&](int64_t n) {
        model::CardMemory card;
        plan.size.size_card(card, n, int8);
        return card.used() + plan.minimum + (plan.unified ? plan.size.pinned : 0) <= free;
    };
    if (ctx > 0 && ctx <= max_context && fits(ctx)) return {};
    const auto limit = model::largest_context(1, max_context, 1, fits);
    return std::string(plan.spec.name) + ": --max-context " + std::to_string(ctx) +
           (limit ? " does not fit, maximum " + std::to_string(limit)
                  : " cannot fit even one token with the weights and minimum expert tier");
}

template<class Model, class StartPlan>
void plan_routed_memory(const std::string& arch, const model::KvFormats& formats, int max_context,
                        const model::MemoryAsk& ask, model::MemoryPlan& p) try {
    if (ask.cards.size() != 1 || !ask.file) {
        p.reason = arch + ": expected one card and one native pack";
        return;
    }
    const StartPlan& plan = ask.reads->get<StartPlan>([&](StartPlan& out) {
        const core::OnDevice on(ask.cards.front().device);
        out = Model::measure(ask.req, *ask.file);
    });
    const auto& spec = plan.spec;
    const auto& room = ask.cards.front();
    p.kv = ask.kv.empty() ? model::kv_default(formats) : ask.kv;
    if (!model::kv_accepts(formats, p.kv)) {
        p.reason = model::kv_refusal(formats, p.kv);
        return;
    }
    p.context = ask.context;
    p.longest = max_context;
    p.experts_total = spec.n_layers * spec.n_expert;
    p.experts_total_bytes = spec.range.bytes;
    p.host.pinned = plan.size.pinned;
    p.host.available = ask.host_available;
    model::CardMemory c;
    c.device = room.device;
    c.role = "main";
    c.free = room.free;
    c.total = room.total;
    c.reserve = uint64_t(spec.vram_reserve_mib) << 20;
    platform::HostMemory hm;
    const bool have_host = platform::host_available_memory(hm);
    const uint64_t reserve = platform::ram_reserve();
    if (plan.unified) c.reserve = std::max(c.reserve, have_host ? platform::effective_ram_reserve(hm, reserve) : reserve);
    const bool int8 = p.kv == "int8";
    plan.size.size_card(c, std::clamp<int64_t>(p.context, 1, max_context), int8);
    if (plan.unified) c.runtime += p.host.pinned;
    p.why = plan.refusal(p.context, int8, c.free);

    model::TierAsk t;
    for (const auto& layer : spec.layers) t.blob.push_back(layer.blob_bytes);
    t.n_expert = spec.n_expert;
    t.top_k = spec.top_k;
    t.copies = plan.reserve.copies;
    t.unified = plan.unified;
    t.keep_homes = spec.keep_homes;
    t.resident_budget = spec.resident_budget;
    t.diag_tier_ram = spec.diag_tier_ram;
    t.homes = plan.reserve.homes;
    t.modules = plan.reserve.modules;
    t.vram_floor = c.reserve;
    if (spec.expert_cache > 0) t.cap = spec.expert_cache / spec.n_layers;
    if (spec.diag_tier_vram >= 0 && (t.cap < 0 || spec.diag_tier_vram < t.cap)) t.cap = spec.diag_tier_vram;
    const uint64_t available = have_host ? hm.shared_room(true) : ask.host_available;
    t.host_total = hm.capacity(platform::total_physical_memory()).shared_room(true);
    t.cgroup_limit = hm.cgroup_limit;
    // On a shared pool the card runtime already includes the pinned allocation.
    t.host_buffers = (plan.unified ? 0 : p.host.pinned) + core::pin_tracking_bytes(p.host.pinned);
    t.host_available = available > t.host_buffers ? available - t.host_buffers : 0;
    if (have_host) {
        const auto physical = hm.physical().shared_room(true);
        t.host_physical = physical - std::min(physical, t.host_buffers);
    }
    if (hm.cgroup_available != ~uint64_t{0})
        t.cgroup_available = hm.cgroup_available - std::min(hm.cgroup_available, t.host_buffers);
    t.ram_reserve = reserve;
    model::plan_tier_card(c, t, spec.n_layers, arch + ": insufficient space for the expert tier", p);
} catch (const std::exception& e) {
    p.reason = arch + ": " + e.what();
}

}  // namespace basalt::core
