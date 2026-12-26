"""Capture a small, held-fixed sample of the real LM-head backward on every rank."""

import os, json, time, contextlib, math
from pathlib import Path
import torch, torch.distributed as dist
from unittest.mock import patch

root = Path(os.environ["RUN_DIR"])
tag = (root / "gradient_tag").read_text().strip()
assert tag.startswith("full")
approval = root / ("allow_update_" + tag)
state = {}


def capture_first():
    if approval.exists() or state.get("started"):
        return
    from examples.train.qwen4_bit_exact.kernels import qwen4_ops as op

    original = op.token_logprobs_op
    state.update(started=True, original=original)

    def tapped(h, w, t, **kw):
        y = original(h, w, t, **kw)
        if "sample" not in state and y.requires_grad and h.requires_grad:
            local = {}

            def take(g):
                if "sample" in state:
                    return
                idx = ((g != 0) & (y.detach() < -1.5) & (y.detach() > -10)).nonzero().flatten()
                if idx.numel() < 64:
                    return
                idx = idx[:512]
                local["idx"] = idx
                state["sample"] = [a.detach().index_select(0, idx) for a in (h, t, y, g)] + [w.detach(), kw]

            def take_h(g):
                if "idx" in local:
                    state["dh"] = g.detach().index_select(0, local["idx"])

            y.register_hook(take)
            h.register_hook(take_h)
        return y

    op.token_logprobs_op = tapped


def preflight(opt, found_inf):
    from examples.train.qwen4_bit_exact.kernels import qwen4_ops as op
    from tmax_live_fd import check_head

    op.token_logprobs_op = state["original"]
    norm = float(opt.get_grad_norm())
    groups = []
    for o in getattr(opt, "chained_optimizers", [opt]):
        gs = o.get_grads_for_grad_norm()
        if not gs:
            continue
        norms = torch.stack(torch._foreach_norm(gs, 2))
        groups.append(
            dict(
                arrays=len(gs),
                elements=sum(t.numel() for t in gs),
                zero_arrays=(norms == 0).sum().item(),
                finite=bool(torch.isfinite(norms).all()),
                max_abs=max(float(v) for v in torch._foreach_norm(gs, float("inf"))),
            )
        )
    result = dict(rank=dist.get_rank(), norm=norm, found_inf=bool(found_inf), groups=groups)
    if "sample" in state and "dh" in state:
        result["head"] = check_head(state.pop("sample"), state.pop("dh"), op.token_logprobs_op)
    state.clear()
    allr = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(allr, result)
    passed = len(allr) == 8 and all(
        not r["found_inf"]
        and math.isfinite(r["norm"])
        and r["norm"] > 0
        and r["groups"]
        and all(g["finite"] and g["max_abs"] > 0 for g in r["groups"])
        for r in allr
    )
    probes = [r["head"] for r in allr if "head" in r]
    report = dict(ranks=allr, gradient_ok=passed)
    from tmax_live_fd import summarize

    report.update(summarize(probes))
    if dist.get_rank() == 0:
        p = root / ("gradient_" + tag + ".json")
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2))
        tmp.replace(p)
        print("TMAX pre-update review", tag, norm, "rank probes", len(probes), flush=True)
    assert passed and report["head_ok"], "Failed pre-update gradient check"
    until = time.monotonic() + 720
    while not approval.exists() and time.monotonic() < until:
        time.sleep(2)
    assert approval.read_text().strip() == tag, "No approval for optimizer"
    dist.barrier()


@contextlib.contextmanager
def guard(opt):
    if approval.exists():
        assert approval.read_text().strip() == tag
        yield
        return
    prepare = opt.prepare_grads
    assert hasattr(opt, "get_grad_norm")
    called = []

    def checked(*a, **kw):
        flag = prepare(*a, **kw)
        preflight(opt, flag)
        called.append(True)
        return flag

    with patch.object(opt, "prepare_grads", checked):
        yield
        assert called
