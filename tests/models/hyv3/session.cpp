#include "models/hyv3/model.hpp"
#include "basalt/core/conversation_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace basalt;
using namespace basalt::models::hyv3;

namespace {
void require(bool ok, const char* why) {
    if (!ok) {
        std::fprintf(stderr, "hyv3 session: %s\n", why);
        std::exit(1);
    }
}

void check_result(model::Result result) { require(result.ok(), result.message.c_str()); }

void run(const char* path, bool int8) {
    model::LoadRequest req;
    req.paths = {path};
    req.max_context = 512;
    req.kv = int8 ? "int8" : "fp16";
    req.diag_tier_frozen = true;
    model::Started started;
    check_result(make_adapter()->start(req, started));
    auto& session = *started.sessions.at(0);

    // Rendered translation prompt, excluding the last token for the first decode.
    constexpr int32_t tokens[] = {120000, 120044, 70830, 277, 9002, 647, 497, 25, 5130, 25152, 1326, 120006,
                                  26403, 252, 1873, 11538, 1079, 12687, 11, 2553, 5682, 12509, 412, 16883,
                                  11, 2385, 0, 120007, 120029, 120030};
    constexpr int n = int(std::size(tokens)) - 1;
    model::PrefillRequest pre;
    pre.tokens = tokens;
    pre.n_tokens = n;
    check_result(session.prefill_chunk(pre));
    core::RunningState state;
    std::vector<core::ConversationKv> kv;
    check_result(session.running_state(n, true, state));
    check_result(session.save_cells(kv, n));
    require(kv.size() == Layers && session.cells_bytes(n) == size_t(n) * Layers * (int8 ? 1056 : 2048),
            "unexpected KV geometry");
    auto decode = [&](int pos) {
        model::DecodeRequest row;
        row.tokens = tokens + pos;
        row.n_tokens = 1;
        row.pos = pos;
        std::vector<float> logits(Vocab);
        row.logits = logits.data();
        check_result(session.decode_window(row));
        require(std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }), "nonfinite logits");
        return logits;
    };
    const auto expected = decode(n);
    for (int i = 0; i < n; ++i) decode(i);
    require(decode(n) == expected, "serial decode differs from prefill");
    check_result(session.restore_cells(kv, n));
    check_result(session.running_restored(n, state.head.data()));
    require(decode(n) == expected, "checkpoint changed logits");
    kv.back().heads = 1;
    require(!session.restore_cells(kv, n).ok(), "accepted invalid head count");
}
}  // namespace

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : std::getenv("BASALT_HYV3_PACK");
    int devices = 0;
    if (!path || !*path || cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    run(path, false);
    run(path, true);
}
