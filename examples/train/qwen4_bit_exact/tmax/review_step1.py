"""Review gradient and replay diagnostics without changing the trainer or its control files."""

import os
from pathlib import Path
import hashlib, json, math

n = Path(os.environ["RUN_DIR"])


def data(p):
    return json.loads(p.read_bytes())


def verify():
    if not __debug__:
        raise RuntimeError("Gradient review requires assertions")
    tag = (n / "gradient_tag").read_text().strip()
    assert (n / "current_job").read_text().strip() == tag.removeprefix("full") == "wide01c"
    prev = n / "history" / "wide01b"
    fp = n / "scores_00001"
    counts = data(fp / "counts.json")
    assert len(counts) == 256 and min(counts) > 0
    raw = (fp / "vllm.f32").read_bytes()
    assert len(raw) == sum(counts) * 4
    frozen = (prev / "scores_00001").is_dir() or os.getenv("TMAX_FIRST_FROZEN") == "1"
    if frozen:
        assert (
            len(raw) == 1372106 * 4
            and hashlib.sha256(raw).hexdigest() == "e4746eeb0cbf9b0e1bb7f0e948a2a5c6d54681819f96668862154df83a1fc3ad"
        )
        for f in ["counts.json", "vllm.f32", "megatron.f32"]:
            assert (fp / f).read_bytes() == (prev / "scores_00001" / f).read_bytes()
    assert (fp / "megatron.f32").read_bytes() == raw
    allrows = [json.loads(x) for x in (n / "progress.jsonl").read_text().splitlines()]
    checks = [x for x in allrows if x.get("step") == 1 and x["event"] == "parity"]
    assert checks and checks[-1]["tokens"] == sum(counts)
    if frozen:
        assert len(checks) == 2
    assert all(e["mismatches"] == e["independent"] == e["max_abs"] == 0 for e in checks)
    if frozen:
        assert all(e["tokens"] == sum(counts) for e in checks) and any(
            e["event"] == "replay_matched" and e["tokens"] == sum(counts) for e in allrows
        )
    r = data(n / f"gradient_{tag}.json")
    assert r["gradient_ok"] and r["head_ok"] and r["center_mismatches"] == 0 and r["probe_tokens"] >= 512
    assert sorted(z["rank"] for z in r["ranks"]) == list(range(8))
    norms = [z["norm"] for z in r["ranks"]]
    assert all(math.isfinite(t) and t > 0 for t in norms)
    assert all(
        not z["found_inf"]
        and z["groups"]
        and all(g["finite"] and math.isfinite(g["max_abs"]) and g["max_abs"] > 0 for g in z["groups"])
        for z in r["ranks"]
    )
    for kind in ["hidden", "weight"]:
        samples = [v for v in r["aggregate"] if v["kind"] == kind]
        assert len(samples) == 3 and all(0 <= v["rel"] < 0.10 and v["ad"] > 0 and v["fd"] > 0 for v in samples)
        stable = [v for v in samples if not v["boundary_ranks"]]
        assert len(stable) >= 2 and all(0 <= v["loss_rel"] < 0.10 for v in stable)
    print("norms", min(norms), max(norms), "probes", r["probe_tokens"], "mismatches", r["center_mismatches"])
    for v in r["aggregate"]:
        print(v["kind"], v["h"], round(100 * v["rel"], 4), round(100 * v["loss_rel"], 4), v["boundary_ranks"])
    print("PASS all ranks, derivatives, exact logprobs")
    return tag


if __name__ == "__main__":
    verify()
