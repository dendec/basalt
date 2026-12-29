"""Compare serial --diag-logits to a layer-streamed PyTorch forward of the Hy-MT3 checkpoint.

Run with --nvfp4 DIR --out ref.f32 to create the reference and print --tokens for Basalt.
Use --reference ref.f32 --engine-logits engine.f32 to compare. This is a diagnostic, not a quality suite.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


# Default template, "Translate the following text into Russian, output only the translation.\n\nHello, world!"
PROMPT = [120000, 120044, 70830, 277, 9002, 647, 497, 25, 5130, 25152, 1326, 120006, 26403, 252, 1873,
          2602, 1079, 12687, 11, 3602, 1370, 252, 14553, 412, 16883, 11, 2385, 0, 120007, 120029, 120030]
IDS = PROMPT + [18281, 7563, 46176, 11, 6498, 41202, 0, 120025]  # Привет, мир! + EOS
ANSWER = slice(len(PROMPT) - 1, -1)


@torch.inference_mode()
def reference(root, stack, rounded):
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {f: stack.enter_context(safe_open(root / f, framework="pt")) for f in set(index.values())}
    magnitudes = [0., .5, 1., 1.5, 2., 3., 4., 6.]
    lut = torch.tensor(magnitudes + [-v for v in magnitudes], device="cuda")

    def read(key):
        return shards[index[key]].get_tensor(key).cuda()

    def bf(x):
        return x.bfloat16().float() if rounded else x

    def half(x):
        return x.half().float() if rounded else x

    def norm(x, name):
        return F.rms_norm(x, (x.size(-1),), read(name + ".weight").float(), 1e-5)

    def linear(x, name):
        if name + ".weight_packed" in index:
            x = half(x)
            packed = read(name + ".weight_packed")
            codes = torch.stack((packed & 15, packed >> 4), -1).flatten(1)
            scale = read(name + ".weight_scale").float().repeat_interleave(16, 1)
            weight = lut[codes.long()] * scale / read(name + ".weight_global_scale")
        else:
            if not name.endswith(".router.gate"):
                x = bf(x)
            weight = read(name + ".weight").float()
            if name + ".weight_scale" in index:
                weight *= read(name + ".weight_scale")
        return F.linear(x, weight)

    def mlp(x, prefix):
        return linear(F.silu(linear(x, prefix + ".gate_proj")) * linear(x, prefix + ".up_proj"),
                      prefix + ".down_proj")

    t = len(IDS)
    x = read("model.embed_tokens.weight")[IDS].float()
    angles = torch.outer(torch.arange(t, device="cuda"), 11158840. ** (-torch.arange(64, device="cuda") / 64))
    c, s = angles.cos()[:, None], angles.sin()[:, None]

    def rope(y):
        a, b = y.chunk(2, -1)
        return torch.cat((a * c - b * s, b * c + a * s), -1)

    for layer in range(48):
        base = f"model.layers.{layer}."
        att = base + "self_attn."
        z = norm(x, base + "input_layernorm")
        q = rope(norm(linear(z, att + "q_proj").view(t, 32, 128), att + "q_norm"))
        k = rope(norm(linear(z, att + "k_proj").view(t, 4, 128), att + "k_norm"))
        v = linear(z, att + "v_proj").view(t, 4, 128)
        out = F.scaled_dot_product_attention(q.transpose(0, 1), half(k).transpose(0, 1), half(v).transpose(0, 1),
                                             is_causal=True, enable_gqa=True)
        x = bf(x + linear(out.transpose(0, 1).flatten(1), att + "o_proj"))
        z = norm(x, base + "post_attention_layernorm")
        ff = base + "mlp"
        if layer == 0:
            x = bf(x + mlp(z, ff))
            continue
        scores = linear(z, ff + ".router.gate").sigmoid()
        ids = (scores + read(ff + ".expert_bias")).topk(8, dim=1).indices
        weights = scores.gather(1, ids)
        weights = weights / (weights.sum(1, keepdim=True) + 1e-20) * 2.826
        rows = torch.empty(t, 8, 2048, device="cuda")
        routes = ids.cpu().numpy()
        for expert in np.unique(routes):
            i, j = np.where(routes == expert)
            rows[i, j] = mlp(z[i], f"{ff}.experts.{expert}")
        x = bf(x + (rows * weights[..., None]).sum(1) + mlp(z, ff + ".shared_mlp"))
    return linear(norm(x, "model.norm"), "lm_head").cpu()


def load(path):
    return torch.from_numpy(np.fromfile(path, dtype="<f4").reshape(len(IDS), 120832))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    parser.add_argument("--rounded", action="store_true", help="approximate GPU activation and FP16 cache rounding")
    source.add_argument("--nvfp4", type=Path)
    source.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--engine-logits", type=Path)
    args = parser.parse_args()
    if not args.out and not args.engine_logits:
        parser.error("specify --out or --engine-logits")
    print("--tokens", ",".join(map(str, IDS)), flush=True)
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    with ExitStack() as stack:
        ref = reference(args.nvfp4, stack, args.rounded) if args.nvfp4 else load(args.reference)
    if not torch.isfinite(ref).all():
        raise ValueError("nonfinite reference logits")
    print("answer top1", ref[ANSWER].argmax(1).tolist())
    if args.out:
        ref.numpy().tofile(args.out)
    if args.engine_logits:
        candidate = load(args.engine_logits)
        if not torch.isfinite(candidate).all():
            raise ValueError("nonfinite engine logits")
        p, q = (v.double().log_softmax(1) for v in (ref, candidate))
        kl = (p.exp() * (p - q)).sum(1)
        same = p.argmax(1) == q.argmax(1)
        delta = (p - q)[range(len(IDS) - 1), IDS[1:]]
        print(f"KL mean={kl.mean():.7g} max={kl.max():.7g} top1={same.sum()}/{len(IDS)} "
              f"PPL ratio={delta.mean().exp():.6f} answer KL={kl[ANSWER].mean():.7g} "
              f"top1={same[ANSWER].sum()}/{len(same[ANSWER])} mismatches={torch.where(~same)[0].tolist()}")


if __name__ == "__main__":
    main()
