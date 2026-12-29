"""HYV3 mixed precision checkpoint conversion."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint_hyv3 as M
from test_checkpoint import write_safetensors


def fixture(d, scale=1.0):
    groups = dict(experts=dict(format="nvfp4-pack-quantized", weights=M.FP4,
                               input_activations=dict(M.FP4, dynamic="local")),
                  other=dict(format="float-quantized", weights=dict(num_bits=8, type="float",
                                                                     symmetric=True, strategy="channel")))
    quant = dict(quant_method="compressed-tensors", format="mixed-precision", config_groups=groups)
    cfg = dict(M.CONFIG, quantization_config=quant)
    (d / "config.json").write_text(json.dumps(cfg))
    first, second = {}, {}

    def fp8(key, r, c):
        first[key + ".weight"] = "F8_E4M3", [r, c], bytes([42]) * r * c
        second[key + ".weight_scale"] = "F32", [r, 1], (np.arange(r, dtype="<f4") + scale).tobytes()

    def raw(key, *shape, dtype="BF16"):
        first[key] = dtype, shape, bytes((2 if dtype == "BF16" else 4) * np.prod(shape))

    def packed(key, r, c, divisor):
        first[key + ".weight_packed"] = "U8", [r, c // 2], bytes(range(256)) * (r * c // 512)
        scales = (np.arange(r * c // 16) % 127).astype("u1")
        second[key + ".weight_scale"] = "F8_E4M3", [r, c // 16], scales.tobytes()
        second[key + ".weight_global_scale"] = "F32", [1], struct.pack("<f", divisor)
        first[key + ".input_global_scale"] = "F32", [1], struct.pack("<f", 7.0)

    raw("model.embed_tokens.weight", 128, 256)
    raw("lm_head.weight", 128, 256)
    raw("model.norm.weight", 256)
    for i in range(2):
        prefix = f"model.layers.{i}."
        raw(prefix + "input_layernorm.weight", 256)
        raw(prefix + "post_attention_layernorm.weight", 256)
        for role, r, c in (("q", 256, 256), ("k", 128, 256), ("v", 128, 256), ("o", 256, 256)):
            fp8(prefix + f"self_attn.{role}_proj", r, c)
        for role in ("q", "k"):
            raw(prefix + f"self_attn.{role}_norm.weight", 128)
        mlp = prefix + "mlp."
        if i:
            raw(mlp + "router.gate.weight", 1, 256)
            raw(mlp + "expert_bias", 1, dtype="F32")
        for role, r, c, divisor in (("gate", 128, 256, 3), ("up", 128, 256, 5), ("down", 256, 128, 11)):
            tail = role + "_proj"
            if i:
                packed(mlp + "experts.0." + tail, r, c, divisor)
                tail = "shared_mlp." + tail
            fp8(mlp + tail, r, c)
    owners = {}
    for i, contents in enumerate((first, second), 1):
        name = f"model-{i:05}-of-00002.safetensors"
        write_safetensors(d / name, contents)
        owners.update(dict.fromkeys(contents, name))
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": owners}))
    return M.C.Checkpoint(d)


class Import(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        for ctx in (patch.multiple(M, LAYERS=2, EXPERTS=1, HIDDEN=256, FF=128),
                    patch.dict(M.CONFIG, vocab_size=128, hidden_size=256, intermediate_size=128,
                               num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                               num_experts=1, moe_intermediate_size=128, num_experts_per_tok=1)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_mixed_weights(self):
        ck = fixture(self.d)
        plan = M.Plan(ck)
        for name in ("blk.0.attn_q", "blk.0.ffn_gate", "blk.1.ffn_up_shexp"):
            i = list(plan.tensors).index(name + ".weight")
            weight = plan.tensors[name + ".weight"]
            self.assertEqual(weight["type_id"], 44)
            rows = weight["shape"][1]
            self.assertEqual(plan.tensors[name + ".scale"]["shape"], [rows])
            self.assertEqual(plan.parts[i + 1], np.arange(1, rows + 1, dtype="<f4").tobytes())
            path, off, size = plan.parts[i]
            self.assertEqual(path.read_bytes()[off:off + size], bytes([42]) * size)
        self.assertEqual(plan.tensors["blk.1.attn_k_norm.weight"]["type_id"], 30)
        self.assertEqual(plan.tensors["blk.1.exp_probs_b.bias"]["type_id"], 0)
        blob = M.C._expert_job((plan.experts, 1))
        self.assertEqual(len(blob), 3 * 256 * 128 // 64 * 36 + 16)
        np.testing.assert_allclose(struct.unpack("<4f", blob[-16:]), [1 / 3, 1 / 5, 1 / 11, 0])

    def test_invalid_scale(self):
        for scale in (0, -1, float("inf"), float("nan")):
            with self.assertRaisesRegex(M.S.ConvertError, "weight_scale"):
                M.Plan(fixture(self.d, scale))

    def test_reject_incompatible_models(self):
        ck = fixture(self.d)
        for key in ("qk_norm", "route_norm", "moe_router_use_sigmoid"):
            with patch.dict(ck.config, {key: False}), self.assertRaisesRegex(M.S.ConvertError, key):
                M.Plan(ck)
        ck.config["quantization_config"]["config_groups"]["other"]["weights"]["strategy"] = "tensor"
        with self.assertRaisesRegex(M.S.ConvertError, "strategy"):
            M.Plan(ck)
