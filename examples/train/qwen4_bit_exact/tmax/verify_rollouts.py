"""CPU regression of the isolated harness. No task commands, unshare, GPU calls or Ray clients."""

import ast, asyncio, gzip, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

d = Path(__file__).resolve().parent
realrun = subprocess.run


def build(sandbox, rollouts):
    tree = ast.parse(sandbox.read_text())
    node = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "Box")
    node.body = [x for x in node.body if isinstance(x, ast.FunctionDef) and x.name in ["call", "execute"]]
    space = {"ROOT": Path("/dummy"), "subprocess": subprocess, "tempfile": tempfile}
    exec(compile(ast.Module([node], type_ignores=[]), str(sandbox), "exec"), space)

    class Box(space["Box"]):
        def __init__(self, index):
            self.root = self.cwd = "/"
            self.env = {"PATH": "/usr/bin:/bin"}

        def grade(self):
            return 1, {"rc": 0}

        def close(self):
            pass

    gvars = {}
    with patch.dict(sys.modules, {"tmax_box": Obj(Box=Box, tasks=[{"task_id": "probe"}])}):
        exec(compile(rollouts.read_text(), str(rollouts), "exec"), gvars)
    return Box, gvars["Generator"]


class Tok:
    eos_token_id = 0

    def __init__(self):
        self.obs = []

    def tokenize_segment(self, txt, allow_special):
        if not allow_special:
            self.obs.append(txt)
        return [8]

    def decode(self, ids, **kw):
        action = "probe" if ids[0] == 1 else "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
        return "<tool_call><function=bash><parameter=command>" + action + "</parameter></function></tool_call>"


class Client:
    def __init__(self):
        self.n = 0

    async def generate(self, batch):
        self.n += 1
        assert self.n <= 2
        return {"response_ids": [[self.n, 0]], "response_logprobs": [[-0.1, -0.2]], "stop_reasons": ["stop"]}


async def run(impl, sample):
    Box, Gen = impl

    def controlled(args, **kw):
        assert args[0] == "/usr/bin/unshare"
        if args[-1] == "probe" or sample == "twice":
            cmd = {
                "normal": "exit 0",
                "ordinary": "exit 124",
                "inner": "timeout 0.02s sleep 0.1",
                "deadline": "sleep 0.5",
                "twice": "sleep 0.5",
            }[sample]
            if sample == "inner" and not shutil.which("timeout", path=kw["env"]["PATH"]):
                # On hosts without GNU timeout, enforce the inner deadline in a child process.
                child = (
                    "import subprocess, sys\n"
                    "try: subprocess.run(['sleep', '0.1'], timeout=0.02, check=True)\n"
                    "except subprocess.TimeoutExpired: sys.exit(124)"
                )
                return realrun([sys.executable, "-c", child], **kw)
            if sample in ("deadline", "twice"):
                kw["timeout"] = 0.02
        else:
            assert args[-1] == "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
            cmd = "exit 0"
        return realrun(["/bin/bash", "-c", cmd], **kw)

    with (
        tempfile.TemporaryDirectory() as base,
        patch.dict(os.environ, {"RUN_DIR": base, "TMAX_RESTORE": ""}),
        patch.object(subprocess, "run", controlled),
    ):
        tok, cli = Tok(), Client()
        gen = Gen(tok, cli, lambda *a, **kw: None)
        gen.turns = gen.total = gen.finished = 0
        result = await gen.attempt(
            dict(task="probe", index=0, prompt=[4]), Obj(repetition_id=0, to_string=lambda: "probe"), 75
        )
        assert len(result["ids"]) == len(result["lp"]) == len(result["mask"])
        assert result == json.load(gzip.open(Path(base) / "episodes/00075/probe_0.json.gz"))
        saved = (result["stop"], result["reward"], result["events"], result.get("timeout_cause"))
        print("rollout", sample, saved)
        if sample != "twice":
            assert cli.n == 2 and result["stop"] == "submit" and result["reward"] == 1
            if sample == "deadline":
                assert result["command_timeouts"] == 1 and result["events"] == [124, 0]
            if sample != "normal":
                assert "exit_code=124" in tok.obs[0]
        else:
            assert result["stop"] == "timeout" and result["reward"] == 0 and cli.n == 2
            assert result["timeout_cause"] == "command"
        if sample == "deadline":
            assert Box(0).execute("probe") == (124, "Time limit exceeded")
        return {k: v for k, v in result.items() if k != "seconds"}


async def main():
    proto = build(d / "tmax_box.py", d / "rollouts_wide.py")
    for sample in ("normal", "ordinary", "inner", "deadline"):
        await run(proto, sample)
    double = await run(proto, "twice")
    assert double["command_timeouts"] == 2 and double["events"] == [124, 124]
    print("PASS command exit, enforced timeout and normal token trace")


if __name__ == "__main__":
    asyncio.run(main())
