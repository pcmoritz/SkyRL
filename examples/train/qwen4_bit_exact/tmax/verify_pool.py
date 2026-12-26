import asyncio, os, tempfile, sys, json
from pathlib import Path
from unittest.mock import patch
from verify_rollouts import Tok, Obj, build, d
from dataclasses import dataclass
from collections import Counter


@dataclass
class T:
    instance_id: str
    repetition_id: int

    def to_string(self):
        return self.instance_id + "_" + str(self.repetition_id)


_, G = build(d / "tmax_box.py", d / "rollouts_wide.py")
tests = 0


async def main(td):
    base = Path(td)
    (base / "verified").mkdir()
    (base / "quarantine").mkdir()
    (base / "progress.jsonl").touch()
    keys = [f"task_{i:04}" for i in range(25)]
    (base / "train_tasks.json").write_text(json.dumps({k: dict(index=i, prompt=[4]) for i, k in enumerate(keys)}))
    new = keys[1:]
    candidates = set(keys)
    (base / "original.json").write_text(json.dumps([x for x in candidates if x not in new]))
    for x in new:
        (base / "verified" / (x + ".json")).touch()
    batches = []
    missing = None

    def event(label, **kw):
        if label == "sampling_start":
            batches.append(set(kw["tasks"]))
        with (base / "progress.jsonl").open("a") as f:
            print(json.dumps(dict(event=label, **kw)), file=f)

    async def attempt(row, tid, step):
        nonlocal missing
        task = row["task"]
        assert tid.instance_id == task and task in candidates
        if not missing:
            missing = task
        return dict(
            task=task,
            command_timeouts=0,
            notices=1,
            shortened_outputs=0,
            length_retries=0,
            invalid_grade=task == missing and tid.repetition_id == 5,
            mask=[1],
            ids=[27],
            lp=[-0.1],
            prompt=row["prompt"],
            stop="submit",
            reward=tid.repetition_id % 2,
        )

    with (
        patch.dict(sys.modules, {"wideimages": Obj(stage=lambda groups: Obj(cleanup=lambda: None))}),
        patch.dict(os.environ, {"RUN_DIR": td, "TASK_FILE": str(base / "train_tasks.json"), "TMAX_FIRST_FROZEN": "0"}),
    ):
        g = G(Tok(), None, event)
        for step in range(1, 5):
            if step == 3:
                g = G(Tok(), None, event)
            g.attempt = attempt
            tids = [T(k, i) for k in keys[:8] for i in range(32)]
            out = await g.generate(
                dict(
                    trajectory_ids=tids,
                    env_extras=[dict(task=t.instance_id) for t in tids],
                    batch_metadata=Obj(global_step=step),
                )
            )
            assert len(set(t.to_string() for t in out["trajectory_ids"])) == 256
            assert set(Counter(t.instance_id for t in out["trajectory_ids"]).values()) == {32}
            assert sum(out["rewards"]) == (112 if step == 1 else 128)
            assert sum(map(sum, out["loss_masks"])) == 256
            assert (base / "quarantine" / (missing + ".json")).exists()
            assert step == 1 or missing not in batches[-1]
        assert len(set.union(*batches[:3])) == 24
    print("PASS 4 batches of 8x32, no early repeats, state reload, quarantine and raw token accounting")


def check_guest_users():
    from sandbox_audit import inspect_task

    def holds(grader):
        return inspect_task("fixture", "Describe runuser -u user", "", grader, True)["hold"]

    for grader in (
        'subprocess.run(["runuser", "-u", "user", "--", "id"])',
        "timeout 20s runuser -u user -- bash job.sh",
        'runner = shutil.which("runuser")',
        "os.setgroups([])",
        "os.setuid(account.pw_uid)",
        'args = ["su", "-", "user", "-c", script]',
        "su -s /bin/bash user -c 'id'",
    ):
        assert holds(grader) == ["requires_guest_user_switch"]
    for grader in ("", 'allowed = {"su", "create", "compress"}', "id user", "user = os.getuid()"):
        assert not holds(grader)
    print("PASS grader user switching and ordinary user references")


if __name__ == "__main__":
    check_guest_users()
    with tempfile.TemporaryDirectory() as td:
        asyncio.run(main(td))
