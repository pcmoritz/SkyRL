"""Tmax staged recovery. Native checkpoints on the cluster mount, exports on worker disk."""

import json, os, shutil, time
from pathlib import Path

G = 1 << 30
W = Path(os.environ["W"])
R = Path(os.environ["RUN_DIR"])
MOUNT = Path("/mnt/cluster_storage")
from run_paths import validate_paths

validate_paths(R, W, os.environ["TMAX_ARTIFACTS"])
DISK_RESERVE = 512 * G
SHARED_RESERVE = 512 * G
BUDGET = {"checkpoints10": 480 * G, "exports_wide01": 104 * G}


def root(kind):
    return {"checkpoints10": R, "exports_wide01": W}[kind]


def mounts():
    if (
        R.resolve() != R
        or not MOUNT.is_mount()
        or R.stat().st_dev != MOUNT.stat().st_dev
        or R.stat().st_dev == W.stat().st_dev
        or W.resolve() != W
    ):
        raise RuntimeError("Unexpected checkpoint mount or run root")


def stats():
    mounts()
    d = shutil.disk_usage(W)
    s = shutil.disk_usage(R)
    return dict(
        disk=d.free,
        capacity=d.total,
        disk_floor=max(DISK_RESERVE, int(d.total * 0.15) + 192 * G),
        shared=s.free,
        shared_capacity=s.total,
        shared_floor=SHARED_RESERVE,
    )


def medium(kind, info, required=0):
    n = max(BUDGET[kind], required)
    if info["disk"] < info["disk_floor"] + (n if kind == "exports_wide01" else 0):
        return None
    if info["shared"] < info["shared_floor"] + (n if kind == "checkpoints10" else 0):
        return None
    return root(kind)


def check_launch(info, resume):
    """Model the space after loading an already staged, verified checkpoint."""
    # Check both live reserves and the worker export budget before projecting any space.
    if not medium("exports_wide01", info):
        raise RuntimeError("Insufficient storage for export or disk reserves")
    if medium("checkpoints10", info):
        return
    if resume:
        from storage16 import S, aws, local_ok

        folder = Path(resume)
        entries = json.loads(aws("s3", "cp", S + "/RECOVERY.json", "-", "--only-show-errors"))
        item = next((e for e in entries if folder.name == f"global_step_{e['step']}"), None)
        if not item or item["path"] != f"checkpoints/{folder.name}":
            raise RuntimeError("No recovery record for staged checkpoint")
        destination(folder, "checkpoints10", item["step"])
        if any(f.is_symlink() for f in folder.rglob("*")) or local_ok(folder) != item["sizes"]:
            raise RuntimeError("Unverified checkpoint inventory")
        remote(item)
        # release() removes this copy before sampling. Count allocated blocks of single-link files.
        staged = 0
        for name, size in item["sizes"].items():
            stat = (folder / name).stat()
            if stat.st_nlink == 1:
                staged += min(size, stat.st_blocks * 512)
        if medium("checkpoints10", dict(info, shared=info["shared"] + staged)):
            return
    raise RuntimeError("Insufficient storage for the next full checkpoint")


def log(phase, **extra):
    row = dict(utc=time.time(), phase=phase, **stats(), **extra)
    with (R / "storage16.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
    return row


def plan(kind, step, required=0):
    if type(step) != int or not 1 <= step <= 500:
        raise RuntimeError("Unexpected step")
    for attempt in range(61):
        m = medium(kind, stats(), required)
        if m is not None:
            base = m / kind
            base.mkdir(mode=0o700, exist_ok=True)
            if base.resolve() != base or base.stat().st_dev != m.stat().st_dev:
                raise RuntimeError("Unexpected storage mount or symlink")
            log("plan", step=step, root=str(base), budget=max(BUDGET[kind], required))
            return base
        if attempt % 4 == 0:
            log("waiting", step=step, kind=kind)
        if attempt < 60:
            time.sleep(30)
    raise RuntimeError("Worker or cluster disk reserve too low for safe staging")


def destination(folder, kind, step):
    mounts()
    parent = root(kind)
    if type(step) != int or not 1 <= step <= 500:
        raise RuntimeError("Unexpected step")
    if (
        folder != parent / kind / f"global_step_{step}"
        or folder.resolve() != folder
        or folder.stat().st_dev != parent.stat().st_dev
    ):
        raise RuntimeError("Unexpected staging path")


def remote(item):
    from storage16 import S, aws
    from urllib.parse import urlparse

    uri = S + "/" + item["path"] + "/"
    prefix = urlparse(uri).path.lstrip("/")
    out = {}
    for line in aws("s3", "ls", uri, "--recursive").decode().splitlines():
        d, t, size, key = line.split(maxsplit=3)
        if not key.startswith(prefix):
            raise RuntimeError("Unexpected remote key")
        out[key[len(prefix) :]] = int(size)
    if out != item["sizes"]:
        raise RuntimeError("Remote inventory changed")


def release(folder, step, kind="checkpoints10", item=None, marker="RECOVERY.json"):
    from storage16 import S, aws, local_ok, sizes

    destination(folder, kind, step)
    if marker not in ("RECOVERY.json", "BEST.json", "FINAL.json"):
        raise RuntimeError("Unrecognized marker")
    manifest = json.loads(aws("s3", "cp", S + "/" + marker, "-", "--only-show-errors"))
    if kind == "checkpoints10":
        item = next(x for x in manifest if x["step"] == step)
        if item["path"] != f"checkpoints/global_step_{step}" or item["sizes"] != local_ok(folder):
            raise RuntimeError("Recovery copy not confirmed")
    elif kind == "exports_wide01":
        if (
            not item
            or item != manifest
            or item["step"] != step
            or not item["path"].endswith(f"/global_step_{step}/policy")
        ):
            raise RuntimeError("Weight marker not confirmed")
        if item["sizes"] != sizes(folder / "policy") or set(p.name for p in folder.iterdir()) - {"policy", "hf"}:
            raise RuntimeError("Unexpected export contents")
    else:
        raise RuntimeError("Unknown copy")
    remote(item)
    # Match the exact file inventory once more before retiring a run-owned working copy.
    data = folder if kind == "checkpoints10" else folder / "policy"
    if any(p.is_symlink() for p in data.rglob("*")) or sizes(data) != item["sizes"]:
        raise RuntimeError("Local inventory changed")
    size = sum(item["sizes"].values())
    log("before_release", step=step, root=str(folder), size=size)
    shutil.rmtree(folder)
    log("released", step=step, root=str(folder), size=size)


def watch(pid):
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        log("sample")
        time.sleep(20)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        watch(int(sys.argv[1]))
    else:
        print(stats())
