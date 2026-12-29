#include "model.hpp"

#include <algorithm>
#include <cmath>

#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/router.hpp"

namespace basalt::models::hyv3 {

void Model::forward(const int32_t* tokens, int n, int pos, bool with_head) {
    if (!pos) tier->forget_use();
    tier->begin_token(n);
    int32_t positions[Window * 3];
    for (int i = 0; i < n; ++i) {
        positions[3 * i] = positions[3 * i + 1] = positions[3 * i + 2] = pos + i;
    }
    check(cudaMemcpyAsync(input, tokens, n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(pos3, positions, n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    kernels::iq_embed_rows(30, embedding.dev, H * 2, input, n, H, x, stream);
    kernels::to_bf16(x, residual, n * H, stream);
    // Only live KV chunks need splits. Below the split limit each chunk
    // still gets its own block, so the merge order stays the same.
    const int cells = pos + n;
    const auto per_row = kernels::gqa_decode_scratch_floats(cells, 1, Heads, D);
    const int attention_rows = std::min<size_t>(n, workspace.partial_floats / per_row);
    kernels::RopeSpec rope;
    rope.rot = D;
    rope.theta = rope.scaling.freq_base = Theta;
    for (int i = 0; i < Layers; ++i) {
        const Layer& l = layers[i];
        wg::norm_pack(residual, l.attn_norm, Eps, H, n, act, nullptr, stream);
        wg::gemm(l.qkv, act, n, workspace, stream);
        kernels::attn_qk_prepare(q, k, v, l.q_norm, l.k_norm, Eps, rope, pos3, n, Heads, KvHeads, query,
                                 l.keys, l.values, pos, stream, D, false, capacity, nullptr, l.q8);
        // Bound attention scratch independently of the MoE window.
        for (int t = 0; t < n; t += attention_rows) {
            const int rows = std::min(attention_rows, n - t);
            kernels::GqaWindowSeg segment{l.keys, l.values, pos + t, rows, pos + t + rows, capacity, capacity, false, l.q8};
            segment.causal = true;
            kernels::gqa_window_attn_segs(query + t * Q, Heads, KvHeads, D, &segment, 1, workspace.partial, cells,
                                          nullptr, stream, false, (uint16_t*) intermediate + t * Q);
        }
        wg::gemm(l.output, intermediate, n, workspace, stream);
        wg::norm_pack(residual, l.ffn_norm, Eps, H, n, act, x, stream);
        if (i == 0) {
            wg::gemm(l.gate_up, act, n, workspace, stream);
            kernels::swiglu_bf16(gate, up, intermediate, n, Dense, Dense, stream);
            wg::gemm(l.down, intermediate, n, workspace, stream);
        } else {
            if (n == 1) routed(l, i, n, Scale, host->single);
            else if (n <= VerifyRows) routed(l, i, n, Scale, host->verify);
            else routed(l, i, n, Scale, host->batch);
        }
    }
    if (with_head) {
        wg::norm_pack(residual, final_norm, Eps, H, n, act, nullptr, stream);
        wg::gemm(head, act, n, workspace, stream);
    }
    tier->pump(-1, 3);
    check(cudaStreamSynchronize(stream));
}

}  // namespace basalt::models::hyv3
