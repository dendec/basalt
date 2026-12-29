"""Hy-MT3 mixed FP8 and NVFP4 checkpoint import."""
from __future__ import annotations

import numpy as np

import checkpoint as C
import model_sections as S
from checkpoint_compressed import CompressedPlan, FP4, build_pack, expert_layout, projections, require

ARCH = "hyv3"
MODEL = "Hy-MT3-30B-A3B"
LAYERS, EXPERTS, HIDDEN, FF = 48, 128, 2048, 768
BLOB = 3 * HIDDEN * FF // 64 * 36 + 16
CONFIG = dict(architectures=["HYV3ForCausalLM"], model_type="hy_v3", hidden_act="silu", hidden_size=HIDDEN,
              intermediate_size=6912, num_hidden_layers=LAYERS, num_attention_heads=32, num_key_value_heads=4,
              head_dim=128, rms_norm_eps=1e-5, rope_theta=11158840, max_position_embeddings=262144, vocab_size=120832,
              tie_word_embeddings=False, moe_intermediate_size=FF, num_experts=EXPERTS, num_shared_experts=1,
              num_experts_per_tok=8, first_k_dense_replace=1, router_scaling_factor=2.826, qk_norm=True,
              moe_router_enable_expert_bias=True, moe_router_use_sigmoid=True, route_norm=True,
              bos_token_id=120000, eos_token_id=120025, pad_token_id=120002)


def validate_config(cfg):
    require(cfg, CONFIG)
    q = cfg.get("quantization_config") or {}
    require(q, dict(quant_method="compressed-tensors", format="mixed-precision"))
    groups = q.get("config_groups") or {}
    formats = {g.get("format"): g for g in groups.values()}
    if len(groups) != 2 or set(formats) != {"nvfp4-pack-quantized", "float-quantized"}:
        raise S.ConvertError("expected NVFP4 and FP8 config_groups")
    fp4, fp8 = formats["nvfp4-pack-quantized"], formats["float-quantized"]
    require(fp4.get("weights") or {}, FP4, "NVFP4 weights.")
    require(fp4.get("input_activations") or {}, dict(FP4, dynamic="local"), "NVFP4 input_activations.")
    require(fp8.get("weights") or {}, dict(num_bits=8, type="float", strategy="channel", symmetric=True), "FP8 weights.")
    for group in groups.values():
        w = group["weights"]
        if w.get("dynamic") or w.get("actorder") or w.get("block_structure") or group.get("output_activations"):
            raise S.ConvertError("expected static unpermuted weights without output quantization")


class Plan(CompressedPlan):
    def __init__(self, ck):
        validate_config(ck.config)
        super().__init__(ck, True, HIDDEN, FF)
        vocab = ck.config["vocab_size"]
        q = ck.config["num_attention_heads"] * ck.config["head_dim"]
        kv = ck.config["num_key_value_heads"] * ck.config["head_dim"]
        self.raw("model.embed_tokens.weight", "token_embd.weight", [vocab, HIDDEN])
        self.raw("lm_head.weight", "output.weight", [vocab, HIDDEN])
        self.raw("model.norm.weight", "output_norm.weight", [HIDDEN])
        for layer in range(LAYERS):
            src, dst = f"model.layers.{layer}.", f"blk.{layer}."
            self.raw(src + "input_layernorm.weight", dst + "attn_norm.weight", [HIDDEN])
            self.raw(src + "post_attention_layernorm.weight", dst + "ffn_norm.weight", [HIDDEN])
            for proj, shape in (("q", [q, HIDDEN]), ("k", [kv, HIDDEN]), ("v", [kv, HIDDEN]),
                                ("o", [HIDDEN, q])):
                name = "output" if proj == "o" else proj
                self.fp8(src + f"self_attn.{proj}_proj", dst + f"attn_{name}", shape)
            for proj in ("q", "k"):
                self.raw(src + f"self_attn.{proj}_norm.weight", dst + f"attn_{proj}_norm.weight", [128])
            mlp = src + "mlp."
            if layer:
                self.raw(mlp + "router.gate.weight", dst + "ffn_gate_inp.weight", [EXPERTS, HIDDEN])
                self.raw(mlp + "expert_bias", dst + "exp_probs_b.bias", [EXPERTS], "F32")
                for e in range(EXPERTS):
                    self.experts.append(self.expert(mlp + f"experts.{e}."))
                mlp += "shared_mlp."
            for role, shape in projections(HIDDEN, FF if layer else ck.config["intermediate_size"]):
                key = mlp + role + "_proj"
                name = dst + "ffn_" + role + ("_shexp" if layer else "")
                self.fp8(key, name, shape)
        extra = ck.t.keys() - self.used
        if extra:
            raise S.ConvertError(f"unexpected tensor {min(extra)}")

    def fp8(self, key, name, shape):
        self.raw(key + ".weight", name + ".weight", shape, "F8_E4M3")
        scale = key + ".weight_scale"
        self.need(scale, "F32", [shape[0], 1])
        values = self.ck.raw(scale).view("<f4")
        if not np.isfinite(values).all() or (values <= 0).any():
            raise S.ConvertError(f"{scale}: expected positive finite row scales")
        self.add(name + ".scale", "F32", [shape[0]], values.nbytes, values.tobytes())


def layout():
    return expert_layout(LAYERS, EXPERTS, BLOB)


def model_kv(ck, name):
    import tokenizer
    patterns = [p.replace(r'\r', '\r').replace(r'\n', '\n').replace(r'\"', '"') for p in tokenizer.PRE_PATTERNS[ARCH]]
    kv = C.tokenizer_kv(ck, ARCH, patterns)
    tokens = kv["tokenizer.ggml.tokens"]
    require(kv, {"tokenizer.ggml.bos_token_id": 120000, "tokenizer.ggml.eos_token_id": 120025,
                 "tokenizer.ggml.padding_token_id": 120002, "tokenizer.ggml.add_bos_token": False})
    if not kv.get("tokenizer.chat_template") or tokens[120025] != "<eos:6124c78e>":
        raise S.ConvertError("expected Hy-MT3 vocabulary and chat template")
    kv.update({"general.architecture": ARCH, "general.name": name, "hyv3.block_count": LAYERS,
               "hyv3.embedding_length": HIDDEN, "hyv3.expert_count": EXPERTS,
               "hyv3.expert_used_count": 8, "hyv3.expert_shared_count": 1,
               "hyv3.expert_feed_forward_length": FF, "hyv3.feed_forward_length": 6912,
               "hyv3.leading_dense_block_count": 1, "hyv3.expert_weights_scale": 2.826,
               "hyv3.expert_weights_norm": True, "hyv3.expert_gating_func": "sigmoid",
               "hyv3.attention.head_count": 32, "hyv3.attention.head_count_kv": 4,
               "hyv3.attention.key_length": 128,
               "hyv3.attention.layer_norm_rms_epsilon": 1e-5, "hyv3.rope.freq_base": 11158840,
               "hyv3.context_length": 262144, "hyv3.vocab_size": len(tokens)})
    return kv


def build(a, Job, die):
    build_pack(a, Job, die, Plan, MODEL, model_kv, layout)
