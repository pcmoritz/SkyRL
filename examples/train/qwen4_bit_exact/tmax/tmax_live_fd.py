"""On-device preflight. The only perturbed tensors are copies of detached checkpoint tensors."""

import torch, math
from skyrl.train.config import AlgorithmConfig
from examples.train.qwen4_bit_exact.tmax_dppo import make_dppo_capped_loss


@torch.no_grad()
def check_head(sample, dh, op):
    x, t, mu, up, w, kw = sample
    assert x.dtype == w.dtype == torch.bfloat16 and mu.dtype == torch.float32
    assert kw["temperature"] == 1.0 and up.abs().min() > 0
    cfg = AlgorithmConfig()
    cfg.dppo.delta_low = cfg.dppo.delta_high = 0.1
    cfg.policy_loss_type = "dppo_capped"
    loss_fn = make_dppo_capped_loss(10.0)

    # At pi=mu, the true upstream derivative includes all advantage and reduction factors.
    # Reuse -dL/dlogp as the fixed normalized advantage for this sub-objective.
    def loss(y):
        return loss_fn(y[None], mu[None], -up[None], cfg, torch.ones_like(mu)[None], mu[None])

    def evaluate(z, b):
        return op(z, b, t, **kw)

    ids = t.unique()
    # Selected LM-head rows are checked against their VJP on the saved subset.
    with torch.enable_grad():
        ww = w.detach().requires_grad_(True)
        y = evaluate(x, ww)
        ne = int((mu.contiguous().view(torch.int32) != y.detach().contiguous().view(torch.int32)).sum())
        l, metrics = loss(y)
        gy, gw = torch.autograd.grad(l, (y, ww))
        gw = gw.index_select(0, ids)
        assert torch.equal(gy, up)
        del ww, y, l, gy
    assert not metrics["clip_ratio"] and not metrics["dppo_ratio_capped_frac"]
    assert torch.isfinite(dh).all() and torch.isfinite(gw).all()
    rows = w.index_select(0, ids)
    # Use resolvable perturbations in BF16 and measure the actual displacement.
    # The hidden-state VJP comes straight from the live full model backward.
    dx = dh.float().sign() * up.abs()[:, None] / dh.float().abs().sum(-1, keepdim=True).clamp_min(1e-18)
    dw = gw.float().sign() / x.float().abs().sum(-1).median()
    out = dict(n=len(t), targets=len(ids), center_mismatch=ne, tests=[])
    for kind, z, d, g in (("hidden", x, dx, dh), ("weight", rows, dw, gw)):
        if kind == "weight":
            tmp = w.detach().clone()

        def forward(side):
            if kind == "hidden":
                return evaluate(side, w)
            tmp.index_copy_(0, ids, side)
            return evaluate(x, tmp)

        for h in (0.125, 0.1875, 0.25):
            p = (z.float() + h * d).to(z.dtype)
            m = (z.float() - h * d).to(z.dtype)
            yp = forward(p)
            ym = forward(m)
            ad = float((g.double() * (p.double() - m.double())).sum() / (2 * h))
            fd = float(((yp.double() - ym.double()) * up.double()).sum() / (2 * h))
            lp, mp = loss(yp)
            lm, mm = loss(ym)
            boundary = any(bool(v[k]) for v in (mp, mm) for k in ("clip_ratio", "dppo_ratio_capped_frac"))
            out["tests"].append(dict(kind=kind, h=h, ad=ad, fd=fd, dppo=float((lp - lm) / (2 * h)), boundary=boundary))
    return out


def summarize(probes):
    results = []
    n = sum(p["n"] for p in probes)
    mismatches = sum(p["center_mismatch"] for p in probes)
    for k in range(6):
        r = [p["tests"][k] for p in probes]
        if not r:
            continue
        ad, fd, loss = [sum(t[field] for t in r) for field in ["ad", "fd", "dppo"]]
        boundary = sum(int(t["boundary"]) for t in r)
        results.append(
            dict(
                kind=r[0]["kind"],
                h=r[0]["h"],
                ad=ad,
                fd=fd,
                loss_fd=loss,
                rel=abs(fd - ad) / max(abs(ad), 1e-15),
                loss_rel=abs(loss - ad) / max(abs(ad), 1e-15),
                boundary_ranks=boundary,
            )
        )
    # BF16 logits are discontinuous. Require positive, resolved agreement at all
    # scales and two fixed-mask DPPO comparisons per variable.
    good = (
        n >= 512
        and mismatches == 0
        and len(results) == 6
        and all(math.isfinite(v["ad"]) and v["ad"] > 0 and v["rel"] < 0.10 for v in results)
    )
    for kind in ("hidden", "weight"):
        inside = [v for v in results if v["kind"] == kind and not v["boundary_ranks"]]
        good = good and len(inside) >= 2 and all(v["loss_rel"] < 0.10 for v in inside)
    return dict(probe_tokens=n, center_mismatches=mismatches, aggregate=results, head_ok=good)
