from verify_pool import T, G
from verify_rollouts import Obj, Tok
from unittest.mock import patch
import asyncio, os, json, sys, struct
from pathlib import Path

n = Path(os.environ["RUN_DIR"])


async def check():
    keys = list(json.loads((n / "train_tasks.json").read_text()))
    with (
        patch.dict(sys.modules, {"wideimages": Obj(stage=None)}),
        patch.dict(os.environ, {"RUN_DIR": str(n), "TMAX_FIRST_FROZEN": "1", "TASK_FILE": str(n / "train_tasks.json")}),
    ):
        gen = G(Tok(), None, lambda *args, **kw: None)
        tids = [T(k, j) for k in keys[:8] for j in range(32)]
        data = await gen.generate(
            dict(
                trajectory_ids=tids,
                env_extras=[dict(task=t.instance_id) for t in tids],
                batch_metadata=Obj(global_step=1),
            )
        )
        print("loaded", len(data["rewards"]), sum(data["rewards"]))
        buf = bytearray()
        counts = []
        for mm, ll in zip(data["loss_masks"], data["rollout_logprobs"], strict=True):
            count = sum(mm)
            counts.append(count)
            buf.extend(struct.pack(f"<{count}f", *(v for v, m in zip(ll, mm) if m)))
        p = n / "history/wide01b/scores_00001"
        original = json.loads((p / "counts.json").read_text())
        print("counts", counts[:6], original[:6])
        assert counts == original
        assert buf == (p / "vllm.f32").read_bytes() == (p / "megatron.f32").read_bytes()
        print("PASS bitwise replay", len(buf) // 4)


if __name__ == "__main__":
    asyncio.run(check())
