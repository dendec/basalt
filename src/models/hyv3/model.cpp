#include "memory_plan.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/routed_pack.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>

namespace basalt::models::hyv3 {
Model::~Model() {
    if (stream) cudaStreamSynchronize(stream);
    tier.reset();
    if (routes_ready) cudaEventDestroy(routes_ready);
    if (host) cudaFreeHost(host);
    if (embedding.host) cudaFreeHost(embedding.host);
    for (void* p : owned) cudaFree(p);
    if (stream) cudaStreamDestroy(stream);
    if (fd >= 0) platform::close_fd(fd);
}

void* Model::take(size_t bytes) {
    bool ok = true;
    void* p = core::device_take(owned, bytes, ok);
    if (!ok) throw std::runtime_error("out of VRAM allocating " + std::to_string(bytes) + " bytes");
    return p;
}

StartPlan Model::measure(const model::LoadRequest& r, const core::ModelFile& file) {
    if (file.part_paths().size() != 1 || r.sessions > 1 || r.vision || r.spec > VerifyRows)
        throw std::runtime_error("expected one native text pack, one session and at most eight verify rows");
    StartPlan plan;
    auto& spec = plan.spec;
    spec.area = "basalt hyv3";
    spec.name = "hyv3";
    spec.n_layers = Layers - 1;
    spec.n_expert = Experts;
    spec.top_k = Used;
    spec.n_embd = H;
    spec.n_ff = FF;
    core::reserve_routed_tier(plan, r, file, Blob);
    Model preview;
    plan.size = preview.layout(r, file, nullptr);
    return plan;
}

// With no read plan, validate the same tensors and size the same calls without taking any buffers.
Sizing Model::layout(const model::LoadRequest& r, const core::ModelFile& file, core::LoadPlan* reads) {
    Sizing size;
    std::string err;
    verify_rows = std::max(1, r.spec);
    const int source = reads ? reads->file_fd(fd) : -1;
    const auto dense = file.range("gguf");
    const auto* tensors = file.meta().get("tensors");
    const auto* arch = file.meta().get("arch");
    if (!arch || arch->s != "hyv3" || !tensors || !tensors->is_object()) throw std::runtime_error("invalid pack metadata");
    core::RoutedTensors dense_tensors{*tensors, dense.bytes, {}};
    auto load = [&](const std::string& name, int type, int cols, int rows = 0, bool widen = false,
                    core::MappedTable* lookup = nullptr) -> void* {
        const auto [off, bytes] = dense_tensors.take(name, type, cols, rows);
        const uint64_t device_bytes = widen ? bytes * 2 : bytes;
        if (lookup) size.pinned += bytes;
        else size.weights += core::cuda_malloc_bytes(device_bytes);
        if (!reads) return nullptr;
        core::LoadItem item;
        item.file = source;
        item.off = dense.offset + off;
        item.bytes = bytes;
        if (lookup) {
            auto alloc_vram = [&](uint64_t n) {
                bool ok = true;
                return core::device_take(owned, n, ok);
            };
            if (!core::alloc_mapped_or_vram(bytes, item, "basalt hyv3", name.c_str(), alloc_vram, *lookup, err))
                throw std::runtime_error(err);
            if (lookup->in_vram()) {
                size.pinned -= bytes;
                size.weights += core::cuda_malloc_bytes(bytes);
            }
            reads->add(item);
            return lookup->dev;
        }
        item.device = device;
        item.dev = take(device_bytes);
        item.conv = widen ? core::Conv::Bf16ToF32 : core::Conv::Copy;
        reads->add(item);
        return item.dev;
    };
    auto norm = [&](const std::string& name) { return (float*) load(name + ".weight", 30, H, 0, true); };
    auto product = [&](wg::Call& call, int cols, int type, wg::Epilogue epi) {
        call.K = cols;
        call.fmt = type == 44 ? wg::Format::F8 : wg::Format::Bf16;
        call.epi = epi;
        call.n = 0;
    };
    auto matrix = [&](wg::Call& call, const std::string& name, int rows, float* y) {
        const bool fp8 = call.fmt == wg::Format::F8;
        auto& w = call.m[call.n++];
        w.w = (uint8_t*) load(name + ".weight", fp8 ? 44 : 30, (int) call.K, rows);
        if (fp8) w.row_scales = (float*) load(name + ".scale", 0, rows);
        w.rows = w.ld_y = rows;
        w.y = y;
        if (call.epi == wg::Epilogue::AddBf16) w.y16 = residual;
    };
    auto budget = [&](const wg::Call& call) {
        size_t floats, tickets;
        wg::workspace_need(call, floats, tickets);
        workspace.partial_floats = std::max(workspace.partial_floats, floats);
        workspace.tickets_n = std::max(workspace.tickets_n, tickets);
    };

    auto scratch = [&](size_t bytes) -> void* {
        size.scratch += core::cuda_malloc_bytes(std::max<size_t>(16, bytes));
        return reads ? take(bytes) : nullptr;
    };
    auto buffer = [&]<class T>(T*& dst, size_t count) { dst = static_cast<T*>(scratch(count * sizeof(T))); };
    buffer(input, Window);
    buffer(pos3, 3 * Window);
    buffer(pick, verify_rows);
    buffer(logits, verify_rows * Vocab);
    buffer(lp_out, verify_rows * kernels::kLogprobStride);
    buffer(lp_scratch, kernels::row_logprobs_scratch_floats(verify_rows, Vocab));
    buffer(residual, Window * H);
    act = scratch(wg::act_bytes(H));
    intermediate = scratch(wg::act_bytes(Dense));
    buffer(x, Window * H);
    buffer(q, Window * Q);
    buffer(k, Window * KV);
    buffer(v, Window * KV);
    buffer(query, Window * Q);
    if (reads) check(cudaEventCreateWithFlags(&routes_ready, cudaEventDisableTiming));
    buffer(scores, Window * Experts);
    buffer(weights, Window * Used);
    buffer(ids, Window * Used);
    buffer(shared, Window * H);
    buffer(xh, Window * H);
    buffer(hidden, Window * Used * FF);
    buffer(groups, 2);
    if (reads) {
        check(cudaHostAlloc(&host, sizeof(Staging), cudaHostAllocMapped));
        check(cudaHostGetDevicePointer(&mapped, host, 0));
    }

    load("token_embd.weight", 30, H, Vocab, false, &embedding);
    final_norm = norm("output_norm");
    product(head, H, 30, wg::Epilogue::Store);
    matrix(head, "output", Vocab, logits);
    budget(head);
    buffer(gate, Window * Dense);
    buffer(up, Window * Dense);
    for (int i = 0; i < Layers; ++i) {
        auto& l = layers[i];
        const std::string b = "blk." + std::to_string(i) + ".";
        l.attn_norm = norm(b + "attn_norm");
        l.ffn_norm = norm(b + "ffn_norm");
        l.q_norm = (float*) load(b + "attn_q_norm.weight", 30, D, 0, true);
        l.k_norm = (float*) load(b + "attn_k_norm.weight", 30, D, 0, true);
        product(l.qkv, H, 44, wg::Epilogue::Store);
        matrix(l.qkv, b + "attn_q", Q, q);
        matrix(l.qkv, b + "attn_k", KV, k);
        matrix(l.qkv, b + "attn_v", KV, v);
        product(l.output, Q, 44, wg::Epilogue::AddBf16);
        matrix(l.output, b + "attn_output", H, nullptr);
        if (i) {
            l.router = (uint16_t*) load(b + "ffn_gate_inp.weight", 30, H, Experts);
            l.bias = (float*) load(b + "exp_probs_b.bias", 0, Experts);
        }
        const int width = i ? FF : Dense;
        const std::string suffix = i ? "_shexp" : "";
        product(l.gate_up, H, 44, wg::Epilogue::Store);
        matrix(l.gate_up, b + "ffn_gate" + suffix, width, gate);
        matrix(l.gate_up, b + "ffn_up" + suffix, width, up);
        product(l.down, width, 44, i ? wg::Epilogue::Store : wg::Epilogue::AddBf16);
        matrix(l.down, b + "ffn_down" + suffix, H, i ? shared : nullptr);
        for (auto* call : {&l.qkv, &l.output, &l.gate_up, &l.down}) budget(*call);
    }
    dense_tensors.finish();
    buffer(workspace.tickets, workspace.tickets_n);
    size.layers = cache_layers();
    size.rows = verify_rows;
    size.split_floats = workspace.partial_floats;
    return size;
}

void Model::allocate_context(const Sizing& size) {
    history = alloc<int32_t>(size.history_count(capacity));
    workspace.partial_floats = size.partial_floats(capacity);
    workspace.partial = alloc<float>(workspace.partial_floats);
    check(cudaMemsetAsync(workspace.tickets, 0, workspace.tickets_n * sizeof(int32_t), stream));
    for (int i = 0; i < size.layers; ++i) {
        Layer& l = layers[i];
        if (int8_kv) {
            const auto bytes = data_bytes(capacity), scales = scale_bytes(capacity) / sizeof(uint16_t);
            l.q8 = {alloc<int8_t>(bytes), alloc<int8_t>(bytes), alloc<uint16_t>(scales), alloc<uint16_t>(scales)};
        } else {
            const auto values = data_bytes(capacity) / sizeof(uint16_t);
            l.keys = alloc<uint16_t>(values);
            l.values = alloc<uint16_t>(values);
        }
    }
}

Result Model::plan(const model::LoadRequest& r, core::LoadPlan& reads, Sessions&) try {
    if (r.paths.size() != 1) return error("expected one native text pack");
    if (!r.kv.empty() && !model::kv_accepts(cache_formats(), r.kv)) return error(model::kv_refusal(cache_formats(), r.kv));
    int8_kv = r.kv == "int8";
    core::ModelFile file;
    std::string err;
    if (!file.open(r.paths.front(), err) || !file.load_meta(err)) return error(err);
    auto plan = measure(r, file);
    uint64_t free = 0, total = 0;
    if (!core::device_memory(-1, free, total, err)) return error(err);
    if (auto why = plan.refusal(r.max_context, int8_kv, free); !why.empty()) return {Status::Refused, why};
    capacity = (int) r.max_context;
    // Single-file packs have a zero pack_id. The store fingerprint includes the section hashes.
    pack_identity = core::conversation_store_hash_file(file.path(), 1);
    fd = platform::open_fd_utf8(file.path());
    if (fd < 0) return error("cannot open " + file.path());
    check(cudaGetDevice(&device));
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const auto pinned = plan.size.pinned;
    plan.size = layout(r, file, &reads);
    // A failed host pin moves a table to the card. Recheck before allocating the full context.
    if (plan.size.pinned != pinned) {
        if (auto why = plan.refusal(capacity, int8_kv, free); !why.empty()) return {Status::Refused, why};
    }
    allocate_context(plan.size);
    core::LoadProgress::kv(core::LoadProgress::cuda(device), cache_bytes(capacity), capacity);
    plan.spec.fd = fd;
    tier = std::make_unique<core::ExpertTier>(std::move(plan.spec));
    // The tier reads free memory after the mapped tables and any VRAM fallback are allocated.
    if (!tier->open(plan.reserve, host->rows, reads, err)) return error(err);
    return {};
} catch (const std::exception& e) { return error(e.what()); }

Result Model::attach(const model::LoadRequest&, Sessions& sessions) {
    std::string err;
    if (!tier->attach(err)) return error(err);
    sessions.push_back(std::make_unique<Session>(*this));
    return {};
}

}  // namespace basalt::models::hyv3
