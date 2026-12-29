# Hy-MT3-30B-A3B

The experimental `hyv3` adapter runs translation on one Blackwell GPU with one text session. It uses the [mixed-precision checkpoint](https://huggingface.co/alpha-x-ai/Hy-MT3-30B-A3B-NVFP4) of [Tencent Hy-MT3](https://huggingface.co/tencent/Hy-MT3-30B-A3B).

## Conversion

Point the converter at the complete checkpoint directory with the safetensors index, all 13 shards, configuration, tokenizer and chat template.

```sh
python3 tools/convert/convert.py --checkpoint Hy-MT3-30B-A3B-NVFP4 --out Hy-MT3.basalt
bin/basalt --model Hy-MT3.basalt --max-context 4096 --gpu-plan
```

The pack holds about 16.9 GiB. The GPU and host share 47 layers of routed experts. Each layer selects eight of 128 experts by biased sigmoid score, normalizes their unbiased scores and multiplies by 2.826. The shared expert runs for every token. Layer zero uses a dense SwiGLU.

## Translation

Start a local OpenAI-compatible server from the repository root.

```sh
python3 -m serve.server --model Hy-MT3.basalt --engine-bin bin/basalt --alias hyv3 --host 127.0.0.1 --port 18957 --max-context 1024
```

Use the chat template with one user message. The server defaults to thinking off. Specify the target language in the message, for example

```text
Translate the following text into Russian, output only the translation.

Hello, world!
```

For pretokenized CLI requests, pass `--stop-eos` to stop at the end of the translation.

## Precision

The converter retains FP8 E4M3 projections with FP32 row scales, BF16 embeddings, output head and router weights, and NVFP4 routed experts. GPU expert tiles use FP16 activations. The checkpoint's W4A4 activation scales are excluded from the pack.

Four KV heads per layer take 96 KiB per token in FP16 across 48 layers. Experimental `--kv int8` uses 49.5 KiB including scales. The loader allocates the requested context up front.

The [session test](../../tests/models/hyv3/session.cpp) compares prefill and serial decode and replays a saved prefix in both cache formats. Pass the pack path to `build/hyv3_session`. The [reference forward](../../tests/models/hyv3/forward_parity.py) compares teacher-forced logits against the dequantized checkpoint. BF16 quality validation is pending.
