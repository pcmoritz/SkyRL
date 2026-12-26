"""Reconcile the last committed step before launching SkyRL in from_path mode."""

import re
import json, shutil, sys, time
from storage16 import C, E, R, backup, best, index, local_ok, marker, read, stepkey, write
from durable16 import restore

tag = sys.argv[1]
assert re.fullmatch("restore10_[0-9]{8}_[0-9]{6}", tag)


def record(kind, **meta):
    with (R / "progress.jsonl").open("a") as f:
        print(json.dumps(dict(event=kind, utc=time.time(), **meta)), file=f)


import storage_guard16 as sg

published = read(index, [dict(step=0)])[0]["step"]
for base in (C,):
    last = base / "latest_ckpt_global_step.txt"
    local = int(last.read_text().strip()) if last.exists() else 0
    if local > published and (base / stepkey(local)).is_dir():
        folder = base / stepkey(local)
        sg.destination(folder, "checkpoints10", local)
        local_ok(folder)
        backup(folder, local, record)
        published = local
target = restore()
n = int(target.name.split("_")[-1])
assert 0 < n < 500, "The final checkpoint requires evaluation only"
events = [json.loads(x) for x in (R / "progress.jsonl").read_text().splitlines(keepends=True) if x.endswith("\n")]
assert any(e["event"] == "optimizer" and e["step"] == n for e in events)
assert any(e["event"] == "parity" and e["step"] == n and e["independent"] == e["mismatches"] == 0 for e in events)
archive = R / "history" / tag
archive.mkdir(parents=True)
shutil.copyfile(R / "progress.jsonl", archive / "progress.jsonl")
for parent in (R / "episodes", R / "eval" / "tblite"):
    for item in list(parent.glob("[0-9]*")):
        if item.name.isdigit() and int(item.name) > n:
            item.rename(archive / (parent.name + "_" + item.name))
for item in list(R.glob("scores_[0-9]*")):
    if int(item.name.split("_")[1]) > n:
        item.rename(archive / item.name)
if read(best, {}).get("step", 0) > n:
    choice = read(R / "eval" / "tblite" / f"{n//25*25:05}" / "selection.json")
    assert choice is not None and choice["step"] <= n
    shutil.copyfile(best, archive / "best.json")
    marker("BEST.json", choice)
    write(best, choice)
for directory in E.glob("global_step_*"):
    if directory.name.split("_")[-1].isdigit() and int(directory.name.split("_")[-1]) > n:
        directory.rename(E / (tag + "_" + directory.name))
tmp = R / "progress.next"
with tmp.open("w") as f:
    for e in events:
        if e.get("step", 0) <= n:
            print(json.dumps(e), file=f)
tmp.replace(R / "progress.jsonl")
record("resume", step=n, previous=tag)
print(target)
