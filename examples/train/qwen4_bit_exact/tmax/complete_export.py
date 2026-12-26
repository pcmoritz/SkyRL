"""Build a reloadable HF view of a completed SkyRL Qwen4 language-model export on its original node."""

import json
import os
from pathlib import Path
import struct
import sys

from safetensors import safe_open
from safetensors.torch import save_file


def header(path):
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        if not (0 < size < 100_000_000):
            raise ValueError("invalid safetensors metadata length")
        data = json.loads(f.read(size))
    data.pop("__metadata__", None)
    if size + 8 + max((item["data_offsets"][1] for item in data.values()), default=0) != path.stat().st_size:
        raise ValueError(f"Truncated shard {path}")
    return data


def frozen(name):
    return name.startswith(("model.visual.", "mtp.")) or ".ple.ple_embedding." in name


def complete(base, exported, out):
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    base_shapes = {}
    for file in sorted(set(index.values())):
        for k, v in header(base / file).items():
            if index.get(k) == file:
                base_shapes[k] = v["shape"]
    expected = {k for k in index if not frozen(k)}
    found, policy = set(), []
    for f in sorted(exported.glob("*.safetensors")):
        data = header(f)
        for key, desc in data.items():
            if key in found or key not in expected or base_shapes[key] != desc["shape"]:
                raise ValueError(f"Unexpected or duplicate key, or incompatible shape: {key}")
            found.add(key)
        # Language-only exports can leave a header-only shard for frozen tensors.
        if data:
            policy.append((f, data))
    if not expected or expected != found:
        raise ValueError(f"Missing {len(expected-found)} policy tensors, examples {sorted(expected-found)[:4]}")
    out.mkdir(mode=0o700)
    mapping = {}
    # Keep one copy of the trained tensors on the original volume.
    for n, (file, data) in enumerate(policy):
        name = f"policy-{n:05d}.safetensors"
        os.link(file, out / name)
        mapping.update({k: name for k in data})
    # Keep immutable base-only shards in place. Mixed shards need only the frozen tensors.
    for n, name in enumerate(sorted(set(index.values()))):
        keys = [k for k, f in index.items() if f == name and frozen(k)]
        if not keys:
            continue
        source = base / name
        dest = out / f"frozen-{n:05d}.safetensors"
        if set(keys) == set(header(source)):
            dest.symlink_to(source.resolve())
        else:
            with safe_open(source, framework="pt", device="cpu") as sf:
                save_file({k: sf.get_tensor(k) for k in keys}, str(dest), metadata={"format": "pt"})
        mapping.update({k: dest.name for k in keys})
    for f in base.iterdir():
        if f.is_file() and f.name != "model.safetensors.index.json" and f.suffix in (".py", ".json", ".model", ".txt"):
            (out / f.name).symlink_to(f.resolve())
    size, verified = 0, set()
    for f in out.glob("*.safetensors"):
        for key, desc in header(f).items():
            if mapping[key] != f.name or key in verified or desc["shape"] != base_shapes[key]:
                raise ValueError(f"Invalid assembled tensor {key}")
            verified.add(key)
            a, b = desc["data_offsets"]
            size += b - a
    if verified != set(index):
        raise ValueError("Invalid final key set")
    result = {"metadata": {"total_size": size}, "weight_map": dict(sorted(mapping.items()))}
    (out / "model.safetensors.index.json").write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            dict(
                output=str(out),
                policy=len(expected),
                frozen=len(index) - len(expected),
                verified=len(verified),
                tensor_bytes=size,
            )
        )
    )


if __name__ == "__main__":
    complete(*(Path(s).resolve() for s in sys.argv[1:]))
