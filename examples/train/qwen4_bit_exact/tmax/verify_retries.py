"""Test the real sampler with deterministic CPU-only attempts and two queues."""

import ast
import asyncio
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import patch

from verify_rollouts import Tok, build, d


@dataclass
class ID:
    instance_id: str
    repetition_id: int

    def to_string(self):
        return self.instance_id + "_" + str(self.repetition_id)


async def check(base):
    keys = [f"task_{i:06}_abcdef01" for i in range(25)]
    Path(base / "original.json").write_text(json.dumps(keys))
    (base / "progress.jsonl").touch()
    (base / "quarantine").mkdir()
    (base / "quarantine" / (keys[-1] + ".json")).touch()
    (base / "verified").mkdir()
    (base / "tasks.json").write_text(json.dumps({k: dict(prompt=[1], index=i) for i, k in enumerate(keys)}))
    plan = dict(after=16, groups=[dict(step=16, task=k) for k in reversed(keys[19:])])
    (base / "retry.json").write_text(json.dumps(plan))
    calls = []
    results = []

    def event(label, **kw):
        with (base / "progress.jsonl").open("a") as f:
            print(json.dumps(dict(event=label, **kw)), file=f)
        if label == "retry_result":
            results.append(kw["tasks"])

    async def attempt(self, row, tid, step):
        diagnostic = self.work != base
        assert diagnostic == tid.to_string().startswith("diagnostic-")
        assert (step == 16) == diagnostic
        calls.append((diagnostic, row["task"], tid.to_string()))
        return dict(
            task=row["task"],
            command_timeouts=0,
            notices=0,
            shortened_outputs=0,
            length_retries=0,
            mask=[1],
            ids=[17],
            lp=[-0.2],
            prompt=[1],
            reward=int(diagnostic),
            stop="submit",
            invalid_grade=False,
            seed=4000000 * step + tid.repetition_id,
        )

    env = dict(
        RUN_DIR=str(base),
        TASK_FILE=str(base / "tasks.json"),
        TMAX_FIRST_FROZEN="0",
        TMAX_RETRY_PLAN=str(base / "retry.json"),
    )
    with (
        patch.dict(os.environ, env),
        patch.dict(sys.modules, {"wideimages": Obj(stage=lambda _: Obj(cleanup=lambda: None))}),
    ):
        _, Gen = build(d / "tmax_box.py", d / "rollouts_wide.py")
        Gen.attempt = attempt
        for step, count in [(17, 2), (18, 2), (19, 1), (20, 0)]:
            calls.clear()
            gen = Gen(Tok(), None, event)
            ids = [ID(k, i) for k in keys[:8] for i in range(32)]
            out = await gen.generate(
                dict(
                    trajectory_ids=ids,
                    env_extras=[dict(task=t.instance_id) for t in ids],
                    batch_metadata=Obj(global_step=step),
                )
            )
            assert len(out["rewards"]) == 256 and sum(out["rewards"]) == 0
            assert len(out["trajectory_ids"]) == 256 and len({x.to_string() for x in out["trajectory_ids"]}) == 256
            assert len(calls) == 256 + 32 * count
            assert len(set(k for flag, k, _ in calls if not flag)) == 8
            assert all(k != keys[-1] for _, k, _ in calls)
            if count:
                assert all(r["diagnostic_passes"] == 32 and r["trained_passes"] == 0 for r in results[-1].values())
    assert [len(x) for x in results] == [2, 2, 1]
    assert len(set.union(*(set(x) for x in results))) == 5
    print("PASS 4 independent sampler starts, 1024 training attempts, 160 diagnostic-only, exclusion and no repeats")


def check_worker_imports(base):
    # Exercise the real guard without importing Ray or any GPU packages.
    tree = ast.parse((d / "wide_train.py").read_text())
    names = {"sandbox_options", "verify_sandbox"}
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    scope = dict(os=os, json=json, Path=Path)
    exec(compile(tree, "wide_train.py", "exec"), scope)
    verify = scope["verify_sandbox"]
    modules = {
        name: Obj(__file__=str(d / f"{name}.py"))
        for name in ("rollouts_wide", "tmax_box", "task_retries", "sandbox_policy", "private_session", "public_web")
    }
    checked = []
    modules["sandbox_policy"].checked = checked.append
    env = dict(TMAX_TRAIN_SANDBOX="public-v1", TMAX_TRAIN_BUNDLE=str(base), TMAX_RETRY_PLAN=str(base / "retry.json"))
    with patch.dict(os.environ, env), patch.dict(sys.modules, modules):
        assert verify(d, env)["retry_groups"] == 6
        assert checked == ["session-jail"]
        for name in ("rollouts_wide", "tmax_box"):
            with patch.object(modules[name], "__file__", str(base / f"{name}.py")):
                with TestCase().assertRaisesRegex(RuntimeError, "Unexpected Tmax module"):
                    verify(d, env)
        with patch.dict(os.environ, {"TMAX_RETRY_PLAN": ""}):
            with TestCase().assertRaisesRegex(RuntimeError, "Sandbox options differ"):
                verify(d, env)
    print("PASS worker imports, shadowed rollout and sandbox rejection, lost retry settings")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        asyncio.run(check(Path(td)))
        check_worker_imports(Path(td))
