"""Keep the fork on one QSA path in the isolated vLLM install for both engines and Megatron."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile

expected = "0a15d569a9480d74657c3902e3522b367e32a6de"
original = "953a0a58d5907fe95910094daa8861adb514f4246b396af49046ed6e6b205bb1"
dist = importlib.metadata.distribution("vllm")
if json.loads(dist.read_text("direct_url.json"))["vcs_info"]["commit_id"] != expected:
    raise RuntimeError("unexpected vLLM revision")
src = Path(dist.locate_file("vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py"))
if not src.resolve().is_relative_to(Path(sys.prefix).resolve()) or "builds-v" not in str(src):
    raise RuntimeError("this launcher only operates in a temporary uv run --isolated environment")
data = src.read_bytes()
if hashlib.sha256(data).hexdigest() != original or os.environ["VLLM_BATCH_INVARIANT"] != "1":
    raise RuntimeError("QSA source or batch-invariance setting changed")
# In the fork, the group chosen for an identical query can change at a maximum
# active length of 16,384. Keep the long-context implementation at every length.
anchor = b"        if can_sb128:\n"
if data.count(anchor) != 1:
    raise RuntimeError("no unique QSA path selector")
out = data.replace(anchor, b"        can_sb128 = False  # identical long-context route at every length\n" + anchor)
# Bound the CUDA attention launch for long teacher-forced sequences.
# Positions, block IDs and the complete KV cache keep their original indices.
start = b"    _bi_scatter_out = None\n"
assert out.count(start) == 1
batch_queries = b"""    if envs.VLLM_BATCH_INVARIANT:
        force_single_query = True
    if envs.VLLM_BATCH_INVARIANT and q.shape[0] > 8192:
        for lo in range(0, q.shape[0], 8192):
            sl = slice(lo, lo+8192)
            qsa_nvfp4_primts_attention(
                q[sl], k, v, block_ids[sl], table, token_to_req[sl], positions[sl],
                metadata, compress_ratio, is_prefill, out[sl], gate[sl], force_single_query=True,
            )
        return
"""
out = out.replace(start, batch_queries + start)
compile(out, str(src), "exec")
# Never write through a hardlink to the shared uv cache.
with tempfile.NamedTemporaryFile(dir=src.parent, delete=False) as file:
    file.write(out)
os.replace(file.name, src)
print("TMAX isolated QSA", expected, original, hashlib.sha256(src.read_bytes()).hexdigest(), flush=True)
os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
