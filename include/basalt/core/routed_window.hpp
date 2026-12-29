#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <stdexcept>

namespace basalt::core {

// A sigmoid-routed NVFP4 bank plus one shared SwiGLU, with a dense first layer.
template<int H, int FF, int Experts, int Used, int VerifyRows>
struct RoutedWindow {
    static constexpr uint64_t Blob = 3ull * H * FF / 64 * 36 + 16;
    static constexpr int Window = kernels::wgemm::kRows;
    static_assert(Window <= core::ExpertTier::kMaxRows);
    static constexpr int MaxPairs = Window * Used;

    // Each expert appears once per bank. dst restores token and router slot order.
    template<int N> struct Groups {
        static constexpr int Limit = N < Experts ? N : Experts;
        unsigned long long ptr[Limit];
        int32_t start[Limit + 1], dst[N], tok[N], count;
    };

    struct Staging {
        int32_t ids[MaxPairs], cpu_dst[MaxPairs];
        float x[Window * H];
        alignas(16) float rows[MaxPairs * H];
        Groups<VerifyRows * Used> verify[2];
        Groups<Used> single[2];
        Groups<MaxPairs> batch[2];
    };

    cudaStream_t stream = nullptr;
    std::unique_ptr<ExpertTier> tier;
    kernels::wgemm::Workspace workspace;
    cudaEvent_t routes_ready = nullptr;
    Staging* host = nullptr;
    Staging* mapped = nullptr;
    Groups<MaxPairs>* groups = nullptr;
    int32_t *ids = nullptr;
    uint16_t *residual = nullptr, *xh = nullptr, *hidden = nullptr;
    void *act = nullptr, *intermediate = nullptr;
    float* x = nullptr;
    float *scores = nullptr, *weights = nullptr, *shared = nullptr, *gate = nullptr, *up = nullptr;

    static void check(cudaError_t rc) {
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }

    template<int N> void tiles(int bank, int n, const Groups<N>& plan) {
        if (!plan.count) return;
        auto* d = reinterpret_cast<Groups<N>*>(groups + bank);
        check(cudaMemcpyAsync(d, &plan, sizeof(plan), cudaMemcpyHostToDevice, stream));
        const kernels::moe::TilePlan tile{d->ptr, d->start, &d->count, d->dst, d->tok, plan.start[plan.count]};
        const kernels::moe::Experts experts{nullptr, Blob, Experts, H, FF};
        kernels::moe::gate_up_tile(experts, tile, x, n, xh, hidden, stream);
        kernels::moe::down_tile(experts, tile, hidden, workspace.partial, stream);
    }

    template<int N> void routed(const auto& l, int block, int n, float scale, Groups<N>* plans) {
        const int layer = block - 1;
        kernels::RouterArgs args;
        args.n_expert = Experts;
        args.n_embd = H;
        args.k = Used;
        args.weight_scale = scale;
        args.gate = kernels::RouterGate::Sigmoid;
        kernels::router_bf16(x, l.router, l.bias, n, args, scores, ids, weights, stream);
        check(cudaMemcpyAsync(host->ids, ids, n * Used * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(host->x, x, n * H * sizeof(float), cudaMemcpyDeviceToHost, stream));
        // The shared expert needs no routing decisions. Queue it while the host
        // waits for the selected IDs, then let it overlap the tier lookup.
        check(cudaEventRecord(routes_ready, stream));
        kernels::wgemm::gemm(l.gate_up, act, n, workspace, stream);
        if (l.gate_up.epi == kernels::wgemm::Epilogue::Store) kernels::swiglu_bf16(gate, up, intermediate, n, FF, FF, stream);
        kernels::wgemm::gemm(l.down, intermediate, n, workspace, stream);
        tier->pump(layer, 3);
        check(cudaEventSynchronize(routes_ready));

        // Bucket the token/slot pairs in first-use order, sharing a lookup and
        // one weight read across all tokens that selected the same expert.
        constexpr int Limit = Groups<N>::Limit;
        int32_t unique[Limit], start[Limit + 1] = {}, tok[N], dst[N], cpu_row[N];
        int count = 0;
        if constexpr (N == Used) {
            count = Used;
            for (int i = 0; i < Used; ++i) {
                unique[i] = host->ids[i];
                start[i + 1] = i + 1;
                tok[i] = 0;
                dst[i] = i;
            }
        } else {
            int slot[Experts] = {}, next[Limit];
            for (int i = 0; i < n * Used; ++i) {
                const int e = host->ids[i];
                if (!slot[e]) {
                    unique[count] = e;
                    slot[e] = ++count;
                }
                ++start[slot[e]];
            }
            for (int i = 0; i < count; ++i) {
                next[i] = start[i];
                start[i + 1] += start[i];
            }
            for (int i = 0; i < n * Used; ++i) {
                const int j = next[slot[host->ids[i]] - 1]++;
                tok[j] = i / Used;
                dst[j] = i;
            }
        }
        core::ExpertTier::Lookup lookup;
        std::string err;
        if (!tier->lookup(layer, unique, count, lookup, err)) throw std::runtime_error(err);
        const int fetched = n == 1 ? tier->fetch(layer, lookup) : tier->fetch_rows(layer, lookup, start);
        for (int b = 0; b < 2; ++b) plans[b].count = plans[b].start[0] = 0;
        bool cpu = false, reading = false;
        int misses = 0;
        for (int i = 0; i < count; ++i) {
            if (!lookup.dev[i]) {
                if (lookup.reading[i]) reading = true;
                else cpu = true;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    cpu_row[j] = misses;
                    host->cpu_dst[misses++] = dst[j];
                }
                continue;
            }
            auto& plan = plans[lookup.fetched[i] ? 1 : 0];
            const int g = plan.count++;
            plan.ptr[g] = reinterpret_cast<unsigned long long>(lookup.dev[i]);
            int at = plan.start[g];
            for (int j = start[i]; j < start[i + 1]; ++j) {
                plan.dst[at] = dst[j];
                plan.tok[at++] = tok[j];
            }
            plan.start[g + 1] = at;
        }
        auto start_cpu = [&](bool from_file) {
            tier->start_cpu_rows(layer, host->x, lookup, start, tok, cpu_row, host->rows, from_file);
        };
        if (cpu) start_cpu(false);
        try {
            tiles(0, n, plans[0]);
            if (fetched) {
                if (!tier->await_fetch(stream, err)) throw std::runtime_error(err);
                tiles(1, n, plans[1]);
                tier->release_fetch(stream);
            }
        } catch (...) {
            if (cpu) tier->finish_cpu();
            throw;
        }
        if (cpu) tier->finish_cpu();
        if (reading) {
            if (!tier->await_reads(err)) throw std::runtime_error(err);
            start_cpu(true);
            tier->finish_cpu();
        }
        // Read the pool's compact, mapped output once, leaving GPU slots intact.
        float* pairs = workspace.partial;
        if (misses) kernels::scatter_rows_f32(mapped->rows, pairs, mapped->cpu_dst, misses, H, stream);
        kernels::moe::combine(residual, pairs, weights, nullptr, 0, shared, n, Used, H, stream);
        if (cpu || reading) tier->promote(layer, lookup);
        tier->mark_gap(stream);
    }
};

}  // namespace basalt::core
