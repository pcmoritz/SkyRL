import asyncio, os, tempfile
from unittest.mock import patch
from verify_rollouts import Tok, Obj, build, d

Box, G = build(d / "tmax_box.py", d / "rollouts_wide.py")


async def check(mode):
    count = 0

    class C:
        async def generate(self, b):
            nonlocal count
            count += 1
            n = b["sampling_params"]["max_tokens"]
            limit = {"one": 4, "repeated": 8, "notice": 0}[mode]
            if count <= limit:
                assert n == 4096
                return {"response_ids": [[1] * n], "response_logprobs": [[-0.1] * n], "stop_reasons": ["length"]}
            assert mode != "repeated"
            v = 1 if mode == "notice" and count <= 60 else 2
            return {"response_ids": [[v, 0]], "response_logprobs": [[-0.15, -0.25]], "stop_reasons": ["stop"]}

    ran = []

    def execute(self, cmd, **kw):
        ran.append(cmd)
        return 0, "ok"

    with (
        tempfile.TemporaryDirectory() as td,
        patch.dict(os.environ, {"RUN_DIR": td}),
        patch.object(Box, "execute", execute),
    ):
        t = Tok()
        g = G(t, C(), lambda *a, **kw: None)
        g.turns = g.total = g.finished = 0
        row = await g.attempt(
            dict(task="probe", index=0, prompt=[4]), Obj(repetition_id=0, to_string=lambda: "probe"), 1
        )
        assert len(row["ids"]) == len(row["lp"]) == len(row["mask"])
        if mode == "notice":
            assert row["notices"] == 2 and len(ran) == 61 and row["reward"] == 1
        else:
            assert row["length_retries"] == 1 and "No command ran" in t.obs[0]
            if mode == "one":
                assert len(ran) == 1 and "SUBMIT" in ran[0] and row["reward"] == 1 and row["events"] == [None, 0]
            else:
                assert not ran and row["stop"] == "length" and row["reward"] == 0
        print("PASS", mode, row["stop"], count, len(ran), row["notices"], sum(row["mask"]))


for mode in ["one", "repeated", "notice"]:
    asyncio.run(check(mode))
