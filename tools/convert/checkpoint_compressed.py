"""Shared compressed-tensors NVFP4 expert import and pack writer."""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import pathlib
import tempfile
import time

import checkpoint as C
import model_sections as S
from checkpoint_file import weight_scale

FP4 = dict(group_size=16, num_bits=4, strategy="tensor_group", symmetric=True, type="float")


def require(obj, fields, prefix=""):
    for k, v in fields.items():
        if k not in obj or obj[k] != v:
            raise S.ConvertError(f"{prefix}{k}: expected {v}, got {obj.get(k)}")


def check_index(ck):
    index = json.loads((ck.dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    owners = index.get("weight_map", {})
    for shard in sorted(set(owners.values())):
        if not (ck.dir / shard).is_file():
            raise S.ConvertError(f"missing checkpoint shard {shard}")
    for k, shard in owners.items():
        if k not in ck.t or ck.t[k][0].name != shard:
            raise S.ConvertError(f"{k}: expected in {shard}")
    ends = {}
    for k, (path, offset, _, _, size) in ck.t.items():
        if k not in owners:
            raise S.ConvertError(f"{k}: missing index entry")
        if offset < ends.get(path, 0):
            raise S.ConvertError(f"{k}: overlapping tensors in {path.name}")
        ends[path] = offset + size


class CompressedPlan:
    def __init__(self, ck, local, hidden, ff):
        self.ck, self.local = ck, local
        self.hidden, self.ff = hidden, ff
        self.blob_bytes = 3 * hidden * ff // 64 * 36 + 16
        check_index(ck)
        self.used = set()
        self.parts, self.tensors, self.experts = [], {}, []

    def need(self, key, dtype, shape):
        self.ck.need(key, dtype, shape)
        path, off, _, _, size = self.ck.t[key]
        if key in self.used:
            raise S.ConvertError(f"duplicate mapping for {key}")
        self.used.add(key)
        if size != math.prod(shape) * {"F32": 4, "BF16": 2, "U8": 1, "F8_E4M3": 1}[dtype]:
            raise S.ConvertError(f"{key}: invalid byte count {size}")
        return path, off, shape

    def add(self, name, dtype, shape, size, part):
        type_id = {**C.TYPE_ID, "NVFP4_PLANES": 45, "F8_E4M3": 44}[dtype]
        self.tensors[name] = dict(type=dtype, type_id=type_id, shape=shape[::-1], bytes=size)
        self.parts.append(part)

    def raw(self, key, name, shape, dtype="BF16"):
        path, off, _ = self.need(key, dtype, shape)
        size = self.ck.t[key][-1]
        self.add(name, dtype, shape, size, (path, off, size))

    def packed(self, key, shape):
        rows, cols = shape
        codes = self.need(key + ".weight_packed", "U8", [rows, cols // 2])
        scales = self.need(key + ".weight_scale", "F8_E4M3", [rows, cols // 16])
        if self.local:
            self.need(key + ".input_global_scale", "F32", [1])
            weight_scale(self.ck, key + ".input_global_scale", reciprocal=False)
        self.need(key + ".weight_global_scale", "F32", [1])
        return codes, scales, weight_scale(self.ck, key + ".weight_global_scale", reciprocal=True)[0]

    def expert(self, prefix):
        return [self.packed(prefix + role + "_proj", shape) for role, shape in projections(self.hidden, self.ff)]

    def chunks(self, pool, workers):
        jobs = (([expert], 1) for expert in self.experts)
        for blob in C.bounded_imap(pool, C._expert_job, jobs, 2 * workers):
            if isinstance(blob, str):
                raise S.ConvertError(blob)
            if len(blob) != self.blob_bytes:
                raise S.ConvertError(f"expert blob has {len(blob)} bytes, expected {self.blob_bytes}")
            yield blob


def projections(hidden, width):
    return (("gate", [width, hidden]), ("up", [width, hidden]), ("down", [hidden, width]))


def expert_layout(layers, experts, blob):
    rows = [(i, 40, 40, (i - 1) * experts * blob, blob) for i in range(1, layers)]
    return S.nvfp4_layout_text(experts, len(rows) * experts * blob, rows)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_pack(a, Job, die, plan_type, model, model_kv, layout, add_draft=None):
    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    if a.workers < 1:
        die("--workers must be positive")
    try:
        ck = C.Checkpoint(a.checkpoint)
        plan = plan_type(ck)
        name = a.name or model + " NVFP4"
        kv = model_kv(ck, name)
        draft = C.Checkpoint(a.drafter, single=True) if a.drafter else None
        if draft:
            add_draft(plan, draft, kv)
        partial, writer = S.stage_pack(out)
        try:
            job = Job(writer)
            with tempfile.TemporaryDirectory() as tmp:
                tokenizer.extract_metadata(kv, pathlib.Path(tmp))
                for p in sorted((pathlib.Path(tmp) / "tokenizer").iterdir()):
                    job.file("tokenizer/" + p.name, p)
            with multiprocessing.Pool(a.workers) as pool:
                job.chunks("experts", plan.chunks(pool, a.workers))
            job.bytes("experts.layout", layout())
            start = time.time()
            offsets = writer.add_parts("gguf", plan.parts)
            job._report("gguf", writer.entries[-1][2], time.time() - start)
            for t, off in zip(plan.tensors.values(), offsets):
                t["offset"] = off
            sources = []
            for p in ck.files + (draft.files if draft else []):
                source = dict(path=p.name, size=p.stat().st_size, sha256=sha256(p))
                metadata = p.parent / ".cache/huggingface/download" / (p.name + ".metadata")
                if metadata.is_file():
                    lines = metadata.read_text(encoding="utf-8").splitlines()
                    if len(lines) >= 2 and lines[1] == source["sha256"]:
                        source["revision"] = lines[0]
                sources.append(source)
            meta = dict(format="basalt", version=2, name=name, arch=kv["general.architecture"], gguf_kv=kv, tensors=plan.tensors,
                        hf_config=ck.config, sources=sources, converter=dict(tool="tools/convert/convert.py"),
                        checkpoint=dict(config_sha256=sha256(ck.dir / "config.json"),
                                        template_sha256=hashlib.sha256(kv["tokenizer.chat_template"].encode()).hexdigest(),
                                        input_scales="local" if plan.local else "none"))
            card = C.front_matter(ck.dir / "README.md")
            if card.get("license"):
                meta["license"] = {"name": card["license"]}
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
            writer.close()
            S.publish_pack(partial, out, a.force)
        finally:
            writer.f.close()
            partial.unlink(missing_ok=True)
    except (S.ConvertError, OSError, ValueError) as e:
        die(str(e))
    print(f"done: {out}")
