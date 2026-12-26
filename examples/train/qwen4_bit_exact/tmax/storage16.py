"""Tmax recovery. Publish the resume pointer only after verifying every object."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import datetime, json, os, shutil, subprocess, sys, time
from urllib.parse import urlparse

R = Path(os.environ["RUN_DIR"])
W = Path(os.environ["W"])
BASE = Path("/mnt/cluster_storage/models/Qwen4-35B-A3B")
C = R / "checkpoints10"
E = W / "exports_wide01"
S = os.environ["TMAX_ARTIFACTS"].rstrip("/")
from run_paths import validate_paths

validate_paths(R, W, S)
pool = ThreadPoolExecutor(max_workers=1)
pending = None
index = R / "recovery.json"
best = R / "best.json"


def read(p, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def write(p, item):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(item, sort_keys=True, indent=2) + "\n")
    tmp.replace(p)


def aws(*args, stdin=None):
    for i in range(4):
        proc = subprocess.run(
            ["aws", *map(str, args)],
            capture_output=True,
            input=stdin,
            env=dict(os.environ, AWS_RETRY_MODE="standard", AWS_MAX_ATTEMPTS="10", AWS_PAGER=""),
        )
        if not proc.returncode:
            return proc.stdout
        if i == 3:
            raise RuntimeError(
                f"Storage {args[1]} failed, code {proc.returncode}: " + proc.stderr.decode(errors="replace")[-350:]
            )
        time.sleep(10 * (i + 1))


def sizes(folder):
    return {str(f.relative_to(folder)): f.stat().st_size for f in folder.rglob("*") if f.is_file()}


def publish(folder, name):
    assert folder.is_dir()
    meta = sizes(folder)
    assert meta and all(not f.is_symlink() for f in folder.rglob("*"))
    uri = S + "/" + name + "/"
    aws("s3", "cp", folder, uri, "--recursive", "--no-progress", "--only-show-errors", "--no-follow-symlinks")
    out = aws("s3", "ls", uri, "--recursive")
    prefix = urlparse(uri).path.lstrip("/")
    remote = {}
    for line in out.decode().splitlines():
        d, t, size, key = line.split(maxsplit=3)
        assert key.startswith(prefix)
        remote[key[len(prefix) :]] = int(size)
    if remote != meta:
        raise RuntimeError("Object list or size mismatch for " + name)
    return meta


def marker(name, meta):
    b = json.dumps(meta, sort_keys=True).encode()
    aws("s3", "cp", "-", S + "/" + name, "--only-show-errors", stdin=b)
    assert json.loads(aws("s3", "cp", S + "/" + name, "-", "--only-show-errors")) == meta


def materialize(folder, name, meta):
    if not folder.exists() or sizes(folder) != meta:
        folder.mkdir(exist_ok=True, parents=True)
        aws("s3", "cp", S + "/" + name + "/", folder, "--recursive", "--no-progress", "--only-show-errors")
    assert sizes(folder) == meta


def stepkey(n):
    assert type(n) == int and 1 <= n <= 500
    return f"global_step_{n}"


def local_ok(folder):
    files = sizes(folder)
    assert all(files.get(x, 0) > 0 for x in ("trainer_state.pt", "data.pt", "policy/.metadata", "policy/metadata.json"))
    # This run uses a fixed 8-rank, full Adam state. Refuse partial local saves.
    ranks = {f"policy/__{i}_0.distcp" for i in range(8)}
    assert {k for k in files if k.endswith(".distcp")} == ranks
    assert all(files[k] > 60_000_000_000 for k in ranks)
    assert files["policy/.metadata"] > 1_000_000 and sum(files.values()) > 480_000_000_000
    return files


def prune(old):
    # Only temporary recovery shards recorded by this job, outside the two retained snapshots.
    n = old["step"]
    assert n not in [r["step"] for r in read(index)]
    name = "checkpoints/" + stepkey(n)
    assert old["path"] == name and n < read(index)[0]["step"]
    uri = urlparse(S + "/" + name + "/")
    assert uri.scheme == "s3" and uri.path.endswith("/wide-01/" + name + "/")
    keys = []
    for f in old["sizes"]:
        assert ".." not in Path(f).parts and not f.startswith("/")
        keys.append({"Key": uri.path.lstrip("/") + f})
    for i in range(0, len(keys), 500):
        payload = {"Objects": keys[i : i + 500], "Quiet": True}
        ans = aws("s3api", "delete-objects", "--bucket", uri.netloc, "--delete", json.dumps(payload))
        if ans and json.loads(ans).get("Errors"):
            raise RuntimeError("Snapshot expiry failed")


def backup(folder, step, event):
    name = "checkpoints/" + stepkey(step)
    meta = publish(folder, name)
    entry = dict(step=step, path=name, sizes=meta)
    prior = read(index, [])
    snapshots = [entry] + [old for old in prior if old["step"] < step]
    marker("RECOVERY.json", snapshots[:2])
    write(index, snapshots[:2])
    event("checkpoint_durable", step=step, files=len(meta), size=sum(meta.values()))
    for old in snapshots[2:]:
        try:
            prune(old)
        except Exception as exc:
            event("retention_warning", step=old["step"], reason=type(exc).__name__)


def wait():
    global pending
    if pending is not None:
        pending.result()
        pending = None


def before_save(step):
    import storage_guard16 as sg

    wait()
    dest = sg.plan("checkpoints10", step)
    if (dest / stepkey(step)).exists():
        raise FileExistsError(dest / stepkey(step))
    return dest


def backup_then_release(folder, step, event):
    import storage_guard16 as sg

    backup(folder, step, event)
    sg.release(folder, step)
    event("recovery_cache_released", step=step)


def queue_save(folder, step, event):
    global pending
    import storage_guard16 as sg

    sg.destination(folder, "checkpoints10", step)
    files = local_ok(folder)
    event("checkpoint_staged", step=step, files=len(files), size=sum(files.values()), stage=str(folder.parent))
    pending = pool.submit(backup_then_release, folder, step, event)
